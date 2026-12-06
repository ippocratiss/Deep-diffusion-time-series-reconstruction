from __future__ import annotations

# -----------------------------------------------------------------------------
# Imports
# -----------------------------------------------------------------------------

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# -----------------------------------------------------------------------------
# Diffusion time embedding and schedule
# -----------------------------------------------------------------------------

class TimeEmbedding(nn.Module):
    """Sinusoidal time embedding."""

    def __init__(self, dim: int, max_time: float = 999.0):
        super().__init__()
        self.dim = int(dim)
        self.max_time = float(max_time)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        if t.dim() > 1:
            t = t.view(t.size(0))
        t = t.to(dtype=torch.float32)
        t_scaled = t / max(self.max_time, 1.0)

        half = self.dim // 2
        if half > 0:
            freqs = torch.exp(
                torch.arange(half, dtype=torch.float32, device=t.device)
                * -(math.log(10000.0) / max(half - 1, 1))
            )
            x = t_scaled[:, None] * freqs[None, :]
            emb = torch.cat([x.sin(), x.cos()], dim=1)
        else:
            emb = torch.zeros(t.shape[0], 0, device=t.device, dtype=torch.float32)

        if self.dim % 2 == 1:
            pad = torch.zeros(t.size(0), 1, device=t.device, dtype=torch.float32)
            emb = torch.cat([emb, pad], dim=1)
        return emb


def cosine_beta_schedule(T: int, s: float = 0.008) -> torch.Tensor:
    """Cosine beta schedule."""
    steps = int(T) + 1
    t = torch.linspace(0, int(T), steps, dtype=torch.float32)
    alpha_bar = torch.cos(((t / int(T)) + float(s)) / (1.0 + float(s)) * (math.pi / 2.0)) ** 2
    alpha_bar = alpha_bar / alpha_bar[0]
    betas = 1.0 - (alpha_bar[1:] / alpha_bar[:-1])
    return betas.clamp(min=0.0, max=0.999)


# -----------------------------------------------------------------------------
# Diffusion process
# -----------------------------------------------------------------------------

class CustomDiffusion:
    """DDPM buffers."""

    def __init__(self, T: int = 1000, device: str = "cpu"):
        self.device = torch.device(device)
        self.T = int(T)

        betas = cosine_beta_schedule(self.T).to(self.device)
        alphas = (1.0 - betas).to(self.device)
        alpha_bar = torch.cumprod(alphas, dim=0)

        eps = 1e-6
        self.betas = betas
        self.alphas = alphas
        self.alpha_bar = alpha_bar
        self.sqrt_alpha_bar = torch.sqrt(alpha_bar.clamp_min(eps))
        self.sqrt_one_minus_alpha_bar = torch.sqrt((1.0 - alpha_bar).clamp_min(eps))
        self.inv_sqrt_alpha_bar = 1.0 / self.sqrt_alpha_bar.clamp_min(eps)

    def _index(self, buf: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        t_idx = t.long().clamp(0, self.T - 1)
        return buf[t_idx].view(-1, 1, 1)

    @torch.no_grad()
    def q_sample(
        self,
        x0: torch.Tensor,
        t: torch.Tensor,
        eps: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Sample q(x_t | x0)."""
        if eps is None:
            eps = torch.randn_like(x0)
        a = self._index(self.sqrt_alpha_bar, t)
        m = self._index(self.sqrt_one_minus_alpha_bar, t)
        xt = a * x0 + m * eps
        return xt, eps

    @torch.no_grad()
    def xt_from_x0(
        self,
        x0: torch.Tensor,
        t: torch.Tensor,
        eps: torch.Tensor,
    ) -> torch.Tensor:
        """Build x_t from x0 and eps."""
        a = self._index(self.sqrt_alpha_bar, t)
        m = self._index(self.sqrt_one_minus_alpha_bar, t)
        return a * x0 + m * eps

    @torch.no_grad()
    def eps_from_x0(
        self,
        xt: torch.Tensor,
        t: torch.Tensor,
        x0: torch.Tensor,
    ) -> torch.Tensor:
        """Recover eps from x_t and x0."""
        a = self._index(self.sqrt_alpha_bar, t)
        m = self._index(self.sqrt_one_minus_alpha_bar, t)
        return (xt - a * x0) / m

    @torch.no_grad()
    def x0_from_eps(
        self,
        xt: torch.Tensor,
        t: torch.Tensor,
        eps: torch.Tensor,
    ) -> torch.Tensor:
        """Recover x0 from x_t and eps."""
        a = self._index(self.sqrt_alpha_bar, t)
        m = self._index(self.sqrt_one_minus_alpha_bar, t)
        return (xt - m * eps) / a.clamp_min(1e-6)


# -----------------------------------------------------------------------------
# Conditional U-Net
# -----------------------------------------------------------------------------

class UNet1D(nn.Module):
    """1D UNet with FiLM and conditioning."""

    def __init__(
        self,
        in_ch: int = 1,
        base_ch: int = 64,
        time_dim: int = 128,
        depth: int = 3,
        kernel: int = 3,
        t_embed_max_time: float = 999.0,
        cond_in_ch: Optional[int] = None,
        use_selfcond: Optional[bool] = None,
        sanity_checks: bool = True,
        use_meta: bool = False,
        meta_dim: int = 0,
        freq_feat_ch: int = 0,
        freq_to_time: bool = True,
    ):
        super().__init__()

        if use_selfcond is None:
            use_selfcond = in_ch >= 3
        self.use_selfcond = bool(use_selfcond)

        if cond_in_ch is None:
            cond_in_ch = max(in_ch - 1 - (1 if self.use_selfcond else 0), 0)
        self.cond_in_ch = int(cond_in_ch)

        self.in_ch = int(in_ch)
        self.in_ch_total = int(in_ch)
        self.sanity_checks = bool(sanity_checks)

        self.time_mlp = nn.Sequential(
            TimeEmbedding(time_dim, max_time=t_embed_max_time),
            nn.Linear(time_dim, base_ch),
            nn.SiLU(),
        )

        self.use_meta = bool(use_meta)
        self.meta_dim = int(meta_dim)
        if self.use_meta:
            if self.meta_dim <= 0:
                raise ValueError("use_meta is True but meta_dim is 0")
            self.meta_mlp = nn.Sequential(
                nn.Linear(self.meta_dim, base_ch),
                nn.SiLU(),
                nn.Linear(base_ch, base_ch),
            )
        else:
            self.meta_mlp = None

        self.freq_feat_ch = int(max(0, freq_feat_ch))
        self.freq_to_time = bool(freq_to_time)
        if self.freq_feat_ch > 0 and self.freq_to_time:
            self.freq_proj = nn.Sequential(
                nn.Linear(self.freq_feat_ch, base_ch),
                nn.SiLU(),
            )
        else:
            self.freq_proj = None

        chs = [base_ch * (2 ** i) for i in range(depth)]

        self.encoders = nn.ModuleList()
        in_c = in_ch
        for out_c in chs:
            self.encoders.append(self._conv_block(in_c, out_c, kernel))
            in_c = out_c

        self.mid = self._conv_block(in_c, in_c, kernel)

        self.ups = nn.ModuleList()
        self.decoders = nn.ModuleList()
        prev_ch = chs[-1]
        for skip_ch in reversed(chs):
            self.ups.append(nn.Upsample(scale_factor=2, mode="nearest"))
            self.decoders.append(self._conv_block(prev_ch + skip_ch, skip_ch, kernel))
            prev_ch = skip_ch

        self.final = nn.Conv1d(prev_ch + 1, 1, kernel, padding=kernel // 2)
        nn.init.zeros_(self.final.weight)
        nn.init.zeros_(self.final.bias)

        def make_tproj(ch: int) -> nn.Sequential:
            return nn.Sequential(nn.SiLU(), nn.Linear(base_ch, 2 * ch))

        self.tproj_enc = nn.ModuleList([make_tproj(ch) for ch in chs])
        self.tproj_mid = make_tproj(chs[-1])
        self.tproj_dec = nn.ModuleList([make_tproj(ch) for ch in reversed(chs)])

        if self.cond_in_ch > 0:
            self.cond_enc = nn.ModuleList([nn.Conv1d(self.cond_in_ch, ch, kernel_size=1) for ch in chs])
            self.cond_mid = nn.Conv1d(self.cond_in_ch, chs[-1], kernel_size=1)
            self.cond_dec = nn.ModuleList([nn.Conv1d(self.cond_in_ch, ch, kernel_size=1) for ch in reversed(chs)])
        else:
            self.cond_enc = nn.ModuleList([nn.Identity() for _ in chs])
            self.cond_mid = nn.Identity()
            self.cond_dec = nn.ModuleList([nn.Identity() for _ in chs])

    @staticmethod
    def _group_norm_block(out_ch: int) -> nn.GroupNorm:
        g = max(1, math.gcd(8, int(out_ch)))
        return nn.GroupNorm(g, out_ch)

    @staticmethod
    def _conv_block(in_ch: int, out_ch: int, k: int) -> nn.Sequential:
        pad = int(k) // 2
        return nn.Sequential(
            nn.Conv1d(in_ch, out_ch, k, padding=pad),
            UNet1D._group_norm_block(out_ch),
            nn.SiLU(inplace=True),
        )

    @staticmethod
    def _apply_film(h: torch.Tensor, t_vec: torch.Tensor) -> torch.Tensor:
        gamma, beta = t_vec.chunk(2, dim=1)
        return h * (1.0 + gamma[:, :, None]) + beta[:, :, None]

    def _split_inputs(
        self,
        x: torch.Tensor,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        x_t = x[:, :1, :]
        p = 1
        cond = x[:, p:p + self.cond_in_ch, :] if self.cond_in_ch > 0 else None
        p += self.cond_in_ch
        sc = x[:, p:p + 1, :] if self.use_selfcond else None
        return x_t, cond, sc

    def _cond_bias(self, cond: Optional[torch.Tensor], length: int, layer: nn.Module) -> torch.Tensor | float:
        if cond is None or isinstance(layer, nn.Identity):
            return 0.0
        cond_l = F.interpolate(cond, size=length, mode="linear", align_corners=False)
        return layer(cond_l)

    def _sanity(self, x: torch.Tensor, t: torch.Tensor, meta: Optional[torch.Tensor]) -> None:
        if not self.sanity_checks:
            return

        assert x.dim() == 3, f"expected x [B,C,L], got {list(x.shape)}"
        assert t.dim() in (1, 2), f"expected t [B] or [B,1], got {list(t.shape)}"
        if t.dim() == 2:
            assert t.size(1) == 1, "t must be [B] or [B,1]"
        assert x.size(1) == self.in_ch_total, f"in_ch_total={self.in_ch_total}, got {x.size(1)}"
        assert torch.isfinite(x).all(), "NaN or Inf in input x"
        assert torch.isfinite(t).all(), "NaN or Inf in t"

        if self.use_meta:
            assert meta is None or meta.dim() == 2, (
                "meta must be [B,F] or None, got %s" % (None if meta is None else list(meta.shape))
            )
            if meta is not None:
                assert meta.size(1) == self.meta_dim, f"meta_dim={self.meta_dim}, got {meta.size(1)}"

        if self.freq_feat_ch > 0:
            assert self.cond_in_ch >= self.freq_feat_ch, (
                f"freq_feat_ch={self.freq_feat_ch} but cond_in_ch={self.cond_in_ch}"
            )

    def forward(self, x: torch.Tensor, t: torch.Tensor, meta: Optional[torch.Tensor] = None) -> torch.Tensor:
        self._sanity(x, t, meta)

        batch_size = x.shape[0]
        t_ctx = self.time_mlp(t)
        x_t, cond, _ = self._split_inputs(x)

        if self.use_meta and self.meta_mlp is not None:
            if meta is None:
                meta = x.new_zeros(batch_size, self.meta_dim)
            t_ctx = t_ctx + self.meta_mlp(meta)

        if self.freq_proj is not None and cond is not None and cond.size(1) >= self.freq_feat_ch:
            freq = cond[:, -self.freq_feat_ch:, :]
            freq_vec = freq.mean(dim=-1)
            t_ctx = t_ctx + self.freq_proj(freq_vec)

        skips = []
        h = x
        for i, enc in enumerate(self.encoders):
            h = enc(h)
            h = h + self._cond_bias(cond, h.size(-1), self.cond_enc[i])
            h = self._apply_film(h, self.tproj_enc[i](t_ctx))
            skips.append(h)
            h = F.avg_pool1d(h, 2, 2)

        h = self.mid(h)
        h = h + self._cond_bias(cond, h.size(-1), self.cond_mid)
        h = self._apply_film(h, self.tproj_mid(t_ctx))

        for i, (up, dec, skip) in enumerate(zip(self.ups, self.decoders, reversed(skips))):
            h = up(h)
            if h.size(-1) != skip.size(-1):
                diff = skip.size(-1) - h.size(-1)
                h = F.pad(h, (0, diff)) if diff > 0 else h[..., :skip.size(-1)]
            h = torch.cat([h, skip], dim=1)
            h = dec(h)
            h = h + self._cond_bias(cond, h.size(-1), self.cond_dec[i])
            h = self._apply_film(h, self.tproj_dec[i](t_ctx))

        if h.size(-1) != x.size(-1):
            diff = x.size(-1) - h.size(-1)
            h = F.pad(h, (0, diff)) if diff > 0 else h[..., :x.size(-1)]

        return self.final(torch.cat([h, x_t], dim=1))


# -----------------------------------------------------------------------------
# Model construction
# -----------------------------------------------------------------------------

def build_fft_unet(
    meta_dim: int,
    base_ch: int = 64,
    time_dim: int = 128,
    depth: int = 3,
    kernel: int = 3,
    T: int = 1000,
    t_embed_max_time: Optional[float] = None,
    device: Optional[str] = None,
    sanity_checks: bool = True,
) -> Tuple[UNet1D, CustomDiffusion, Dict]:
    """Build the f_median conditioned UNet."""
    if meta_dim <= 0:
        raise ValueError(f"meta_dim must be positive, got {meta_dim}")

    cond_in_ch = 1 + int(meta_dim)
    in_ch = 1 + cond_in_ch + 1

    if t_embed_max_time is None:
        t_embed_max_time = float(T - 1)

    if device is None:
        device_t = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device_t = torch.device(device)

    model = UNet1D(
        in_ch=in_ch,
        base_ch=base_ch,
        time_dim=time_dim,
        depth=depth,
        kernel=kernel,
        t_embed_max_time=t_embed_max_time,
        cond_in_ch=cond_in_ch,
        use_selfcond=True,
        sanity_checks=sanity_checks,
        use_meta=True,
        meta_dim=meta_dim,
        freq_feat_ch=meta_dim,
        freq_to_time=True,
    ).to(device_t)

    diffusion = CustomDiffusion(T=T, device=str(device_t))

    model_cfg: Dict = {
        "in_ch": int(in_ch),
        "cond_in_ch": int(cond_in_ch),
        "meta_dim": int(meta_dim),
        "freq_feat_ch": int(meta_dim),
        "use_meta": True,
        "use_selfcond": True,
        "T": int(T),
        "base_ch": int(base_ch),
        "time_dim": int(time_dim),
        "depth": int(depth),
        "kernel": int(kernel),
        "t_embed_max_time": float(t_embed_max_time),
    }

    return model, diffusion, model_cfg


# -----------------------------------------------------------------------------
# Conditioning dropout
# -----------------------------------------------------------------------------

def apply_all_or_nothing_dropout(
    cond: torch.Tensor,
    meta: Optional[torch.Tensor],
    p_uncond: float,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Drop cond and meta together."""
    if p_uncond <= 0.0:
        return cond, meta

    if not (0.0 <= p_uncond <= 1.0):
        raise ValueError(f"p_uncond must be in [0, 1], got {p_uncond}")

    batch_size = cond.size(0)
    drop = (torch.rand(batch_size, 1, 1, device=cond.device) < float(p_uncond)).float()
    cond_out = cond * (1.0 - drop)

    if meta is None:
        meta_out = None
    else:
        meta_out = meta * (1.0 - drop.view(batch_size, 1))

    return cond_out, meta_out

