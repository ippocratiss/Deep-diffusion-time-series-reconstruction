from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Tuple

import h5py
import numpy as np
import pandas as pd
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon, Rectangle

try:
    from tqdm import tqdm
except Exception:
    tqdm = None

try:
    from statsmodels.nonparametric.smoothers_lowess import lowess as statsmodels_lowess
    _HAS_STATSMODELS_LOWESS = True
except Exception:
    statsmodels_lowess = None
    _HAS_STATSMODELS_LOWESS = False

try:
    from torch.amp import autocast as amp_autocast
    _NEW_AMP = True
except Exception:
    from torch.cuda.amp import autocast as amp_autocast
    _NEW_AMP = False


# -----------------------------------------------------------------------------
# Project imports
# -----------------------------------------------------------------------------
# Add src and src/core so the script can be run directly from this directory.
_THIS_FILE = Path(__file__).resolve()
_THIS_DIR = _THIS_FILE.parent
_SRC_DIR = _THIS_DIR.parent
_CORE_DIR = _SRC_DIR / "core"
for _p in [str(_SRC_DIR), str(_CORE_DIR)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from core.model import UNet1D, CustomDiffusion
except Exception:
    from model import UNet1D, CustomDiffusion


# -----------------------------------------------------------------------------
# General utilities
# -----------------------------------------------------------------------------
def set_seed(seed: int = 1234):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _ensure_dir(path: str):
    if path:
        Path(path).mkdir(parents=True, exist_ok=True)


def _resolve_path(path: Optional[str]) -> Optional[str]:
    if path is None:
        return None
    return str(Path(path).expanduser().resolve())


def _log(args, msg: str, verbose_only: bool = False) -> None:
    if getattr(args, "quiet", False):
        return
    if verbose_only and not getattr(args, "verbose", False):
        return
    print(msg)


def _iter_progress(items, total=None, desc=None, args=None):
    if tqdm is None:
        return items
    if args is not None and (getattr(args, "quiet", False) or getattr(args, "no_tqdm", False)):
        return items
    return tqdm(items, total=total, desc=desc, dynamic_ncols=True)


def _to_numpy(x):
    return np.asarray(x, dtype=np.float64)


def _parse_idx_list(s: Optional[str]):
    if s is None:
        return None
    s = str(s).strip()
    if s == "":
        return None
    out = []
    for part in s.replace("\n", ",").split(","):
        part = part.strip()
        if part:
            out.append(int(part))
    return out


def _safe_item(x, default=np.nan):
    try:
        return float(np.array(x).item())
    except Exception:
        return float(default)


def _mad_std(x: np.ndarray) -> float:
    x64 = np.asarray(x, dtype=np.float64)
    return 1.4826 * np.median(np.abs(x64 - np.median(x64))) + 1e-24


def _rfftfreq(n: int, fs: float):
    return np.fft.rfftfreq(int(n), d=1.0 / float(fs))


def _interp_psd_to_length(P, L_tgt: int, fs: float):
    P = _to_numpy(P).reshape(-1)
    K_tgt = int(L_tgt) // 2 + 1
    if P.shape[-1] == K_tgt:
        return P
    K_src = P.shape[-1]
    L_src = (K_src - 1) * 2
    f_src = _rfftfreq(L_src, fs)
    f_tgt = _rfftfreq(L_tgt, fs)
    return np.interp(f_tgt, f_src, P, left=P[0], right=P[-1])


def _load_mask_or_lengths(f: h5py.File, idx: int, L: int, pad_side: str = "left"):
    for key in ("mask", "waveform_mask"):
        if key in f:
            try:
                m = np.asarray(f[key][idx], dtype=np.float32).reshape(-1)
                if m.size == L:
                    return np.clip(np.nan_to_num(m), 0.0, 1.0)
            except Exception:
                pass

    if "lengths" in f:
        try:
            ln = int(np.array(f["lengths"][idx]).item())
            ln = max(0, min(int(L), ln))
            m = np.zeros(int(L), dtype=np.float32)
            if ln > 0:
                if pad_side == "left":
                    m[int(L) - ln:] = 1.0
                else:
                    m[:ln] = 1.0
            return m
        except Exception:
            pass

    return np.ones(int(L), dtype=np.float32)


def _mask_to_slice(mask: np.ndarray):
    mask = np.asarray(mask, dtype=np.float32).reshape(-1)
    idxs = np.where(mask > 0.5)[0]
    if idxs.size == 0:
        return slice(0, mask.size)
    return slice(int(idxs[0]), int(idxs[-1]) + 1)


def _mass_ratio_q(m1, m2):
    try:
        a = float(m1)
        b = float(m2)
    except Exception:
        return float("nan")
    if not (np.isfinite(a) and np.isfinite(b)):
        return float("nan")
    den = max(abs(a), abs(b))
    if den <= 0.0:
        return float("nan")
    return float(min(abs(a), abs(b)) / den)


def _chirp_mass_from_component_masses(m1, m2):
    m1 = float(m1)
    m2 = float(m2)
    if (not np.isfinite(m1)) or (not np.isfinite(m2)) or m1 <= 0.0 or m2 <= 0.0:
        return float("nan")
    M = m1 + m2
    eta = (m1 * m2) / (M * M)
    return float((eta ** (3.0 / 5.0)) * M)


def _mae(a, b):
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    L = min(a.size, b.size)
    if L < 1:
        return float("nan")
    return float(np.mean(np.abs(a[:L] - b[:L])))


def _resolve_model_domain(label: str, ckpt_path: str, override: str = "auto") -> str:
    """Infer low/high model domain."""
    override = str(override).lower().strip()
    if override in ("low", "high"):
        return override

    text = (str(label) + " " + str(ckpt_path)).lower()

    low_tokens = ["low", "low_mass", "low-mass", "d2_low", "d2-low", "d2_"]
    high_tokens = ["high", "high_mass", "high-mass", "d3_high", "d3-high", "d3_"]

    has_low = any(tok in text for tok in low_tokens)
    has_high = any(tok in text for tok in high_tokens)

    if has_low and not has_high:
        return "low"
    if has_high and not has_low:
        return "high"
    return "unknown"


def _model_style(model_domain: str):
    """Style by model domain."""
    d = str(model_domain).lower().strip()
    if d == "high":
        return {
            "color": "tab:red",
            "band_alpha": 0.13,
            "line_alpha": 0.95,
            "lw": 1.45,
            "label": "High-mass model",
            "unc_label": "High-mass uncertainty",
            "zorder": 4,
        }
    if d == "low":
        return {
            "color": "tab:cyan",
            "band_alpha": 0.13,
            "line_alpha": 0.88,
            "lw": 2.10,
            "label": "Low-mass model",
            "unc_label": "Low-mass uncertainty",
            "zorder": 3,
        }
    return {
        "color": "tab:orange",
        "band_alpha": 0.14,
        "line_alpha": 0.90,
        "lw": 1.60,
        "label": "Domain model",
        "unc_label": "Domain uncertainty",
        "zorder": 3,
    }


def _match_text(value: float) -> str:
    try:
        v = float(value)
    except Exception:
        return "NA"
    if not np.isfinite(v):
        return "NA"
    return "%.3f" % v


# -----------------------------------------------------------------------------
# Whitening and inverse whitening
# -----------------------------------------------------------------------------
def whiten_with_psd_safe(y, P, fs: float, f_low: float, scale: str = "none"):
    y = _to_numpy(y).reshape(-1)
    L = int(y.shape[0])
    P = _to_numpy(P).reshape(-1)
    if P.shape[-1] != (L // 2 + 1):
        raise ValueError("PSD length mismatch in whiten")

    freqs = _rfftfreq(L, fs)
    df = float(fs) / float(L)

    bad = (~np.isfinite(P)) | (P <= 0.0)
    low = freqs < float(f_low)
    kill = bad | low
    ok = ~kill

    Y = np.fft.rfft(y)
    Yw = np.zeros_like(Y)
    if np.any(ok):
        Yw[ok] = Y[ok] / np.sqrt(P[ok])
        if scale == "sqrt_4df":
            Yw[ok] *= np.sqrt(4.0 * df)
        elif scale != "none":
            raise ValueError("Unknown whiten scale '%s'" % scale)

    return np.fft.irfft(Yw, n=L)


def unwhiten_with_psd_safe(y_w, P, fs: float, f_low: float, scale: str = "none"):
    y_w = _to_numpy(y_w).reshape(-1)
    L = int(y_w.shape[0])
    P = _to_numpy(P).reshape(-1)
    if P.shape[-1] != (L // 2 + 1):
        raise ValueError("PSD length mismatch in unwhiten")

    freqs = _rfftfreq(L, fs)
    df = float(fs) / float(L)

    bad = (~np.isfinite(P)) | (P <= 0.0)
    low = freqs < float(f_low)
    kill = bad | low
    ok = ~kill

    Yw = np.fft.rfft(y_w)
    Y = np.zeros_like(Yw)
    if np.any(ok):
        Y[ok] = Yw[ok] * np.sqrt(P[ok])
        if scale == "sqrt_4df":
            Y[ok] /= (np.sqrt(4.0 * df) + 1e-30)
        elif scale != "none":
            raise ValueError("Unknown whiten scale '%s'" % scale)

    return np.fft.irfft(Y, n=L)


def _kill_mask_from_psd(P, L: int, fs: float, f_low: float):
    P = np.asarray(P, dtype=np.float64).reshape(-1)
    freqs = _rfftfreq(L, fs)
    bad = (~np.isfinite(P)) | (P <= 0.0)
    low = freqs < float(f_low)
    kill = bad | low
    return freqs, bad, low, kill


def _blend_recon_with_noisy_on_killed_bins(recon_td, noisy_td, P, fs: float, f_low: float):
    recon_td = np.asarray(recon_td, dtype=np.float64).reshape(-1)
    noisy_td = np.asarray(noisy_td, dtype=np.float64).reshape(-1)
    L = min(recon_td.size, noisy_td.size)
    if L < 8:
        return recon_td[:L]

    recon_td = recon_td[:L]
    noisy_td = noisy_td[:L]
    P = np.asarray(P, dtype=np.float64).reshape(-1)
    if P.size != (L // 2 + 1):
        P = _interp_psd_to_length(P, L, fs)

    _, _, _, kill = _kill_mask_from_psd(P, L, fs, f_low)
    Yr = np.fft.rfft(recon_td)
    Yn = np.fft.rfft(noisy_td)
    Y = np.array(Yr, copy=True)
    Y[kill] = Yn[kill]
    return np.fft.irfft(Y, n=L)


# -----------------------------------------------------------------------------
# Ensemble uncertainty
# -----------------------------------------------------------------------------
def _resolve_uncertainty_mode(mode: str, n: int) -> str:
    mode = str(mode).lower().strip()
    if n < 2:
        return "none"
    if mode == "auto":
        if n < 8:
            return "envelope"
        return "quantile"
    if mode not in ("none", "std", "quantile", "envelope"):
        return "none"
    if mode == "std" and n < 2:
        return "none"
    return mode


def _compute_band_from_stack(stack: np.ndarray, mode: str, unc_scale: float, q_lo: float, q_hi: float):
    if stack is None or stack.ndim != 2:
        return None, None
    N = int(stack.shape[0])
    if N < 2:
        return None, None

    mode = str(mode).lower().strip()
    if mode == "std":
        mu = stack.mean(axis=0)
        s = stack.std(axis=0, ddof=1)
        return (mu - float(unc_scale) * s).astype(np.float64), (mu + float(unc_scale) * s).astype(np.float64)
    if mode == "quantile":
        qlo = float(np.clip(q_lo, 0.0, 1.0))
        qhi = float(np.clip(q_hi, 0.0, 1.0))
        if qhi < qlo:
            qlo, qhi = qhi, qlo
        return np.quantile(stack, qlo, axis=0).astype(np.float64), np.quantile(stack, qhi, axis=0).astype(np.float64)
    if mode == "envelope":
        return stack.min(axis=0).astype(np.float64), stack.max(axis=0).astype(np.float64)
    return None, None


# -----------------------------------------------------------------------------
# Model loading and metadata
# -----------------------------------------------------------------------------
def build_model_from_ckpt(ckpt, device):
    args_in = ckpt.get("args", {}) or {}
    in_ch = int(args_in.get("in_ch", 4))
    cond_in_ch = int(args_in.get("cond_in_ch", max(in_ch - 2, 1)))
    time_dim = int(args_in.get("time_dim", 128))
    base_ch = int(args_in.get("base_ch", 64))
    depth = int(args_in.get("depth", 3))
    kernel = int(args_in.get("kernel", 3))
    T = int(args_in.get("T", 1000))

    preproc = ckpt.get("preproc_contract", {}) or {}
    meta_dim = int(args_in.get("meta_dim", preproc.get("meta_dim", 0)))
    freq_feat_ch = int(args_in.get("freq_feat_ch", preproc.get("freq_feat_ch", 0)))
    use_meta = bool(meta_dim > 0)

    model = UNet1D(
        in_ch=in_ch,
        base_ch=base_ch,
        time_dim=time_dim,
        depth=depth,
        kernel=kernel,
        t_embed_max_time=max(0, T - 1),
        cond_in_ch=cond_in_ch,
        use_selfcond=True,
        use_meta=use_meta,
        meta_dim=meta_dim,
        freq_feat_ch=freq_feat_ch,
        freq_to_time=(freq_feat_ch > 0),
    ).to(device)

    state = ckpt.get("model_ema_state", ckpt.get("model_state", None))
    if state is None:
        raise RuntimeError("Checkpoint missing model state dict.")
    model.load_state_dict(state, strict=True)
    model.eval()
    return model, args_in, meta_dim


def _find_meta_stats_path(ckpt_path: str, override: Optional[str] = None):
    if override:
        return override if os.path.exists(override) else None
    model_dir = os.path.dirname(os.path.dirname(os.path.abspath(ckpt_path)))
    cand1 = os.path.join(model_dir, "meta_stats.npz")
    cand2 = os.path.join(os.path.dirname(os.path.abspath(ckpt_path)), "meta_stats.npz")
    if os.path.exists(cand1):
        return cand1
    if os.path.exists(cand2):
        return cand2
    return None


_FMEDIAN_ALIASES = {
    "f_median": "f_median",
    "f_50": "f_median",
    "f50": "f_median",
    "median": "f_median",
}


def _lower_map_keys(h5: h5py.File):
    names = list(h5.keys())
    return {n.lower(): n for n in names}


def _resolve_one_key(h5: h5py.File, key: str) -> str:
    if key in h5:
        return key
    ali = _FMEDIAN_ALIASES.get(key, None)
    if ali and ali in h5:
        return ali
    lw = _lower_map_keys(h5)
    cand = lw.get(str(key).lower())
    if cand and cand in h5:
        return cand
    raise KeyError("Missing meta dataset '%s' after alias and case resolution." % key)


def _read_f_median_scalar(h5: h5py.File, idx: int, preferred_keys):
    candidates = []
    if preferred_keys:
        candidates += [str(k) for k in preferred_keys]
    candidates += ["f_median", "f_50", "f50", "median"]

    for k in candidates:
        try:
            k_res = _resolve_one_key(h5, k)
            v = np.asarray(h5[k_res][idx], dtype=np.float32).reshape(-1)
            if v.size >= 1:
                return float(v[0]), k_res
        except Exception:
            pass
    return 0.0, None


@dataclass
class RuntimeBundle:
    label: str
    model_domain: str
    ckpt_path: str
    meta_stats_path: Optional[str]
    model: object
    args_in: dict
    diffusion: object
    preproc: dict
    sca_keys: list
    meta_mean: Optional[np.ndarray]
    meta_std: Optional[np.ndarray]


def load_runtime(
    ckpt_path: str,
    device,
    meta_stats_override: Optional[str] = None,
    label: str = "model",
    model_domain: str = "auto",
):
    resolved_domain = _resolve_model_domain(label, ckpt_path, override=model_domain)
    ckpt = torch.load(ckpt_path, map_location=device)
    model, args_in, meta_dim_ckpt = build_model_from_ckpt(ckpt, device)
    T = int(args_in.get("T", ckpt.get("preproc_contract", {}).get("T", 1000)))
    diffusion = CustomDiffusion(T=T, device=str(device))
    preproc = ckpt.get("preproc_contract", {}) or {}

    meta_dim_train = int(preproc.get("meta_dim", args_in.get("meta_dim", meta_dim_ckpt)))
    if meta_dim_train > 0 and meta_dim_train != 1:
        raise RuntimeError("This script expects f_median-only checkpoints. Found meta_dim=%d for %s." % (meta_dim_train, label))

    sca_keys = list(preproc.get("meta_scalar_keys", []))
    meta_mean = None
    meta_std = None
    stats_path = _find_meta_stats_path(ckpt_path, meta_stats_override)
    if meta_dim_train > 0 and stats_path and os.path.exists(stats_path):
        st = np.load(stats_path, allow_pickle=True)
        meta_mean = np.asarray(st["mean"], dtype=np.float32).reshape(-1)
        meta_std = np.asarray(st["std"], dtype=np.float32).reshape(-1)
        if meta_mean.size != meta_dim_train or meta_std.size != meta_dim_train:
            meta_mean = None
            meta_std = None

    return RuntimeBundle(
        label=str(label),
        model_domain=str(resolved_domain),
        ckpt_path=str(Path(ckpt_path).resolve()),
        meta_stats_path=str(Path(stats_path).resolve()) if stats_path else None,
        model=model,
        args_in=args_in,
        diffusion=diffusion,
        preproc=preproc,
        sca_keys=sca_keys,
        meta_mean=meta_mean,
        meta_std=meta_std,
    )


# -----------------------------------------------------------------------------
# Reconstruction match utilities
# -----------------------------------------------------------------------------
def _pycbc_available():
    try:
        import pycbc  # noqa: F401
        return True
    except Exception:
        return False


def _make_psd_pycbc(P_onesided: np.ndarray, L: int, fs: float, f_low: float, mode: str):
    from pycbc.types import FrequencySeries

    df = float(fs) / float(L)
    mode = str(mode).lower().strip()
    if mode == "aligo":
        from pycbc.psd import aLIGOZeroDetHighPower
        return aLIGOZeroDetHighPower(L // 2 + 1, df, float(f_low))

    P_use = _interp_psd_to_length(P_onesided, L, fs)
    P_use = np.maximum(np.asarray(P_use, dtype=np.float64).reshape(-1), 1e-30)
    return FrequencySeries(P_use, delta_f=df)


def _pycbc_match(clean_td: np.ndarray, other_td: np.ndarray, P: np.ndarray, fs: float, f_low: float, psd_mode: str) -> float:
    from pycbc.filter import match
    from pycbc.types import TimeSeries

    L = min(len(clean_td), len(other_td))
    if L < 8:
        return float("nan")
    dt = 1.0 / float(fs)
    h_clean = TimeSeries(np.asarray(clean_td[:L], dtype=np.float64), delta_t=dt)
    h_other = TimeSeries(np.asarray(other_td[:L], dtype=np.float64), delta_t=dt)
    psd = _make_psd_pycbc(P, L, fs, f_low, mode=psd_mode)
    m, _ = match(h_other, h_clean, psd=psd, low_frequency_cutoff=float(f_low))
    return float(m)


def _corr_match(a, b):
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    L = min(a.size, b.size)
    if L < 8:
        return float("nan")
    a = a[:L]
    b = b[:L]
    na = float(np.dot(a, a))
    nb = float(np.dot(b, b))
    if na <= 0 or nb <= 0:
        return float("nan")
    return float(np.dot(a, b) / (np.sqrt(na * nb) + 1e-300))


# -----------------------------------------------------------------------------
# DDIM sampling
# -----------------------------------------------------------------------------
@torch.no_grad()
def ddim_run_nocfg(
    model,
    diffusion,
    cond,
    meta,
    steps,
    t0,
    device,
    init_mode="noise",
    schedule="cosine",
    eta_lowt=0.0,
    eta_tcut=100,
    selfcond_ema=0.95,
    amp_enabled=False,
):
    T = int(diffusion.T)
    t0 = int(np.clip(t0, 0, T - 1))
    L = cond.shape[-1]
    a_bar = diffusion.alpha_bar.to(device)
    a_bar_sqrt = torch.sqrt(a_bar)
    one_minus_a_bar_sqrt = torch.sqrt(1.0 - a_bar)

    if schedule == "cosine":
        s = np.linspace(0.0, 1.0, int(steps), dtype=np.float64)
        u = 0.5 * (1.0 - np.cos(np.pi * s))
        ts = (t0 * (1.0 - u)).astype(np.int64)
    else:
        ts = np.linspace(t0, 0, int(steps), dtype=np.int64)
    ts = np.unique(ts)[::-1]

    if init_mode == "y2t":
        y0 = cond[:, :1, :]
        z = torch.randn_like(y0)
        x_t = a_bar_sqrt[t0].view(1, 1, 1) * y0 + one_minus_a_bar_sqrt[t0].view(1, 1, 1) * z
    else:
        z = torch.randn(1, 1, L, device=device)
        x_t = one_minus_a_bar_sqrt[t0].view(1, 1, 1) * z

    x0_sc = torch.zeros_like(x_t)
    if _NEW_AMP:
        ctx = amp_autocast(device_type="cuda", enabled=amp_enabled)
    else:
        ctx = amp_autocast(enabled=amp_enabled)

    for i, t in enumerate(ts):
        t = int(t)
        t_tensor = torch.tensor([t], device=device, dtype=torch.long)
        with ctx:
            eps_hat = model(torch.cat([x_t, cond, x0_sc], dim=1), t_tensor, meta=meta)

        denom = a_bar_sqrt[t].clamp_min(1e-6).view(1, 1, 1)
        x0_hat = (x_t - one_minus_a_bar_sqrt[t].view(1, 1, 1) * eps_hat) / denom

        if i == len(ts) - 1:
            x_t = x0_hat
            break

        t_prev = int(ts[i + 1])
        x_t = a_bar_sqrt[t_prev].view(1, 1, 1) * x0_hat + one_minus_a_bar_sqrt[t_prev].view(1, 1, 1) * eps_hat
        if (eta_lowt is not None) and (float(eta_lowt) > 0.0) and (t <= int(eta_tcut)):
            x_t = x_t + float(eta_lowt) * torch.randn_like(x_t)
        x0_sc = float(selfcond_ema) * x0_sc + (1.0 - float(selfcond_ema)) * x0_hat.detach()

    return x_t.view(-1).detach().cpu().numpy()


# -----------------------------------------------------------------------------
# Data loading and model inference
# -----------------------------------------------------------------------------
def _first_h5_key(h5: h5py.File, candidates) -> Optional[str]:
    keys = set(h5.keys())
    low = {k.lower(): k for k in keys}
    for cand in candidates:
        if cand in keys:
            return cand
        got = low.get(str(cand).lower())
        if got is not None:
            return got
    return None


def _load_common_sample(h5: h5py.File, idx: int, preproc: dict, args):
    noisy_key = _first_h5_key(h5, ["noisy", "noisy_signal", "measurement"])
    clean_key = _first_h5_key(h5, ["signal", "clean", "waveform"])
    noise_key = _first_h5_key(h5, ["noise"])
    times_key = _first_h5_key(h5, ["times", "time", "time_rel"])

    if noisy_key is None:
        raise KeyError("H5 missing noisy dataset")

    noisy = np.asarray(h5[noisy_key][idx], dtype=np.float64).reshape(-1)
    clean = np.asarray(h5[clean_key][idx], dtype=np.float64).reshape(-1) if clean_key is not None else None
    noise_raw = np.asarray(h5[noise_key][idx], dtype=np.float64).reshape(-1) if noise_key is not None else None
    times = np.asarray(h5[times_key][idx], dtype=np.float64).reshape(-1) if times_key is not None else None

    fs_attr = float(h5.attrs.get("sampling_rate", 4096.0))
    f_low_attr = float(h5.attrs.get("f_lower", 20.0))
    fs = float(h5.attrs.get("sampling_rate", fs_attr))
    f_low = _safe_item(h5["psd_f_lower"][idx], default=f_low_attr) if "psd_f_lower" in h5 else f_low_attr

    m1 = _safe_item(h5["mass1"][idx]) if "mass1" in h5 else float("nan")
    m2 = _safe_item(h5["mass2"][idx]) if "mass2" in h5 else float("nan")
    inj_snr = _safe_item(h5["snr"][idx]) if "snr" in h5 else float("nan")
    q = _safe_item(h5["q"][idx]) if "q" in h5 else _mass_ratio_q(m1, m2)
    chirp_mass = _safe_item(h5["chirp_mass"][idx]) if "chirp_mass" in h5 else _chirp_mass_from_component_masses(m1, m2)

    psd_key = _first_h5_key(h5, ["psd_model", "psd", "full_psd", "psd_onesided"])
    if psd_key is not None:
        P = np.asarray(h5[psd_key][idx], dtype=np.float64).reshape(-1)
    else:
        whiten_mode = str(preproc.get("whiten_mode", "")).lower()
        if ("aligo" in whiten_mode) and _pycbc_available():
            from pycbc.psd import aLIGOZeroDetHighPower
            df = float(fs) / float(noisy.size)
            psd = aLIGOZeroDetHighPower(noisy.size // 2 + 1, df, float(f_low))
            P = np.asarray(psd, dtype=np.float64).reshape(-1)
        else:
            P = np.ones(noisy.size // 2 + 1, dtype=np.float64)
    P = _interp_psd_to_length(P, noisy.size, fs)

    pad_side = str(preproc.get("pad_side", "left"))
    mask = _load_mask_or_lengths(h5, idx, noisy.size, pad_side=pad_side)
    sl = _mask_to_slice(mask)

    noisy_sl = noisy[sl]
    clean_sl = clean[sl] if clean is not None else None
    noise_sl = noise_raw[sl] if noise_raw is not None else None
    if times is not None and times.size == noisy.size:
        times_sl = times[sl]
    else:
        times_sl = np.arange(noisy_sl.size, dtype=np.float64) / fs
    P_sl = _interp_psd_to_length(P, noisy_sl.size, fs)

    return {
        "idx": int(idx),
        "noisy_sl": noisy_sl,
        "clean_sl": clean_sl,
        "noise_sl": noise_sl,
        "times_sl": times_sl,
        "P_sl": P_sl,
        "fs": float(fs),
        "f_low": float(f_low),
        "m1": float(m1),
        "m2": float(m2),
        "q": float(q),
        "chirp_mass": float(chirp_mass),
        "inj_snr": float(inj_snr),
    }


def run_model_on_sample(sample: dict, h5: h5py.File, idx: int, runtime: RuntimeBundle, device, amp_enabled, args):
    preproc = runtime.preproc
    args_in = runtime.args_in
    fs = sample["fs"]
    f_low = sample["f_low"]
    P_sl = sample["P_sl"]
    noisy_sl = sample["noisy_sl"]
    clean_sl = sample["clean_sl"]
    noise_sl = sample["noise_sl"]

    whiten_scale = str(preproc.get("whiten_scale", "none"))
    if whiten_scale not in ("none", "sqrt_4df"):
        whiten_scale = "none"

    noisy_w = whiten_with_psd_safe(noisy_sl, P_sl, fs=fs, f_low=f_low, scale=whiten_scale)
    clean_w = whiten_with_psd_safe(clean_sl, P_sl, fs=fs, f_low=f_low, scale=whiten_scale) if clean_sl is not None else None
    noise_w = whiten_with_psd_safe(noise_sl, P_sl, fs=fs, f_low=f_low, scale=whiten_scale) if noise_sl is not None else None

    if args.sigma_mode == "std":
        base = noise_w if noise_w is not None else noisy_w
        sigma = float(np.std(np.asarray(base, dtype=np.float64)))
    elif args.sigma_mode == "mad":
        base = noise_w if noise_w is not None else noisy_w
        sigma = float(_mad_std(base))
    else:
        sigma = float(args.sigma_fixed)
    if not np.isfinite(sigma) or sigma <= 0:
        sigma = 1.0

    clamp_val = float(args.clamp_inputs) if (args.clamp_inputs is not None) else float(args_in.get("clamp_inputs", 6.0))
    noisy_norm = np.clip(noisy_w / sigma, -clamp_val, clamp_val)

    meta_enabled = int(preproc.get("meta_dim", args_in.get("meta_dim", 0))) > 0
    L = noisy_norm.shape[0]
    y_t = torch.from_numpy(noisy_norm[None, None, :]).to(device).float()

    if meta_enabled:
        f_median_raw, _ = _read_f_median_scalar(h5, idx, preferred_keys=runtime.sca_keys)
        meta_asmb = np.asarray([f_median_raw], dtype=np.float32)
        meta_asmb = np.nan_to_num(meta_asmb, nan=0.0, posinf=0.0, neginf=0.0)
        if runtime.meta_mean is not None and runtime.meta_std is not None:
            meta_vec = (meta_asmb - runtime.meta_mean) / (runtime.meta_std + 1e-8)
        else:
            meta_vec = meta_asmb
        meta_t = torch.from_numpy(meta_vec[None]).to(device).float()
        fft_channels = meta_t.view(1, 1, 1).expand(-1, -1, L)
        cond = torch.cat([y_t, fft_channels], dim=1)
    else:
        meta_t = None
        cond = y_t

    in_ch_ckpt = int(args_in.get("in_ch", 4))
    cond_in_ch_ckpt = int(args_in.get("cond_in_ch", max(in_ch_ckpt - 2, 1)))
    if int(cond.shape[1]) != cond_in_ch_ckpt:
        raise RuntimeError("%s cond channels mismatch: cond has %d, ckpt expects %d" % (runtime.label, int(cond.shape[1]), cond_in_ch_ckpt))

    outs = []
    Navg = max(1, int(args.n_avg))
    for k in range(Navg):
        torch.manual_seed(int(args.seed) + int(idx) + k)
        np.random.seed(int(args.seed) + int(idx) + k)
        out = ddim_run_nocfg(
            model=runtime.model,
            diffusion=runtime.diffusion,
            cond=cond,
            meta=meta_t,
            steps=int(args.steps),
            t0=int(args.t0),
            device=device,
            init_mode=str(args.init),
            schedule=str(args.schedule),
            eta_lowt=float(args.eta_lowt),
            eta_tcut=int(args.eta_tcut),
            selfcond_ema=float(args.selfcond_ema),
            amp_enabled=amp_enabled,
        )
        outs.append(out.astype(np.float64))

    stack_norm = np.stack(outs, axis=0).astype(np.float64)
    recon_norm = stack_norm.mean(axis=0).astype(np.float64)
    stack_w = stack_norm * sigma
    recon_w = recon_norm * sigma

    clean_td_filt = None
    if clean_sl is not None:
        clean_w_dbg = whiten_with_psd_safe(clean_sl, P_sl, fs=fs, f_low=f_low, scale=whiten_scale)
        clean_td_filt = unwhiten_with_psd_safe(clean_w_dbg, P_sl, fs=fs, f_low=f_low, scale=whiten_scale)
    noisy_td_filt = unwhiten_with_psd_safe(noisy_w, P_sl, fs=fs, f_low=f_low, scale=whiten_scale)
    recon_td = unwhiten_with_psd_safe(recon_w, P_sl, fs=fs, f_low=f_low, scale=whiten_scale)
    recon_td_blend = _blend_recon_with_noisy_on_killed_bins(recon_td, noisy_sl, P_sl, fs, f_low)

    td_mode = str(args.plot_clean_td).lower().strip()
    if td_mode == "raw":
        td_clean_ref = clean_sl
        td_recon_ref = recon_td_blend
    else:
        td_clean_ref = clean_td_filt if clean_td_filt is not None else clean_sl
        td_recon_ref = recon_td

    unc_mode = _resolve_uncertainty_mode(args.uncertainty, int(stack_norm.shape[0]))
    td_lo = None
    td_hi = None
    if unc_mode != "none" and int(stack_norm.shape[0]) >= 2:
        td_list = []
        for kk in range(int(stack_w.shape[0])):
            td_k = unwhiten_with_psd_safe(stack_w[kk], P_sl, fs=fs, f_low=f_low, scale=whiten_scale)
            if td_mode == "raw":
                td_k = _blend_recon_with_noisy_on_killed_bins(td_k, noisy_sl, P_sl, fs, f_low)
            td_list.append(np.asarray(td_k, dtype=np.float64))
        stack_td = np.stack(td_list, axis=0)
        td_lo, td_hi = _compute_band_from_stack(stack_td, unc_mode, float(args.unc_scale), float(args.unc_q_lo), float(args.unc_q_hi))

    match_val = float("nan")
    mae_val = float("nan")
    if td_clean_ref is not None:
        if _pycbc_available():
            try:
                match_val = _pycbc_match(td_clean_ref, td_recon_ref, P_sl, fs, f_low, psd_mode=args.match_psd)
            except Exception:
                match_val = float("nan")
        else:
            match_val = _corr_match(td_clean_ref, td_recon_ref)
        mae_val = _mae(td_clean_ref, td_recon_ref)

    return {
        "label": runtime.label,
        "model_domain": str(runtime.model_domain),
        "recon_td": np.asarray(td_recon_ref, dtype=np.float64),
        "lo": td_lo,
        "hi": td_hi,
        "match": float(match_val),
        "mae": float(mae_val),
        "unc_mode": str(unc_mode),
    }


# -----------------------------------------------------------------------------
# Reconstruction comparison plots and CSV output
# -----------------------------------------------------------------------------
def _plot_compare(outpath: str, sample: dict, home: dict, adapted: dict, args):
    x = np.asarray(sample["times_sl"], dtype=np.float64)
    clean = sample["clean_sl"]

    fig, ax = plt.subplots(figsize=(10, 4))

    results = [home, adapted]
    by_domain = {str(r.get("model_domain", "unknown")).lower(): r for r in results}

    # Draw uncertainty bands behind the reconstruction traces.
    for r in results:
        style = _model_style(r.get("model_domain", "unknown"))
        lo = r.get("lo", None)
        hi = r.get("hi", None)
        if lo is not None and hi is not None:
            ax.fill_between(
                x,
                lo,
                hi,
                color=style["color"],
                alpha=style["band_alpha"],
                label=style["unc_label"],
                zorder=1,
            )

    # Draw the two model reconstructions above their uncertainty bands.
    plot_roles = [
        (home, "home", float(args.home_lw), 3),
        (adapted, "adapted", float(args.adapted_lw), 4),
    ]
    for r, role, lw, zorder in plot_roles:
        style = _model_style(r.get("model_domain", "unknown"))
        label = style["label"]
        if str(r.get("model_domain", "unknown")).lower().strip() == "unknown":
            label = str(r.get("label", label))
        ax.plot(
            x,
            r["recon_td"],
            color=style["color"],
            lw=lw,
            ls="-",
            alpha=style["line_alpha"],
            label=label,
            zorder=zorder,
        )

    if clean is not None:
        ax.plot(
            x,
            clean,
            color="tab:purple",
            lw=1.10,
            alpha=0.85,
            label="Clean waveform",
            zorder=5,
        )

    total_mass = float(sample["m1"] + sample["m2"])
    q = _mass_ratio_q(sample["m1"], sample["m2"])
    high_match = by_domain.get("high", {}).get("match", float("nan"))
    low_match = by_domain.get("low", {}).get("match", float("nan"))

    title = (
        "total mass=%.1f $M_{\\odot}$, mass ratio=%.2f, "
        "high-mass model match=%s, low-mass model match=%s"
        % (total_mass, q, _match_text(high_match), _match_text(low_match))
    )
    ax.set_title(title)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Strain")

    if args.xlim_min is not None or args.xlim_max is not None:
        ax.set_xlim(left=args.xlim_min, right=args.xlim_max)

    ax.grid(True, ls=":", alpha=0.45)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(outpath, dpi=int(args.dpi), bbox_inches="tight")
    plt.close(fig)


def _parse_text_list(text, expected=None, default=None):
    if text is None or str(text).strip() == "":
        vals = list(default or [])
    else:
        vals = [part.strip() for part in str(text).split(",") if part.strip()]
    if expected is not None and len(vals) != int(expected):
        raise ValueError("Expected %d comma-separated values, got %d." % (int(expected), len(vals)))
    return vals


def _resolve_grid_defaults(args):
    """Resolve publication-style 2x3 defaults while preserving explicit CLI overrides."""
    defaults = {
        "grid_title": "Mass-Domain Shift Reconstructions",
        "grid_outname": "mass_domain_shift_reconstructions_2x3.png",
        "grid_width": 17.0,
        "grid_height": 6.9,
        "grid_left": 0.075,
        "grid_right": 0.992,
        "grid_top": 0.875,
        "grid_bottom": 0.145,
        "grid_wspace": 0.08,
        "grid_hspace": 0.40,
        "grid_title_y": 0.975,
        "grid_legend_bbox_y": 0.010,
        "grid_panel_title_band_ratio": 0.22,
        "grid_panel_title_text_y": 0.52,
        "grid_title_fontsize": 24.0,
        "grid_panel_title_fontsize": 14.0,
        "grid_axis_label_fontsize": 14.0,
        "grid_legend_fontsize": 13.0,
        "grid_panel_label_fontsize": 12.0,
        "grid_row_label_fontsize": 13.0,
        "grid_row_label_x": 0.016,
    }
    for name, value in defaults.items():
        if getattr(args, name, None) is None:
            setattr(args, name, value)

    if args.grid_panel_labels is None:
        args.grid_panel_labels = "i),ii),iii),iv),v),vi)"
    if args.grid_row_labels is None:
        args.grid_row_labels = "High-mass test domain,Low-mass test domain"

    # The standardised plot flag records publication-layout intent without changing
    # the existing inference defaults used for these figures. The geometry above
    # is therefore also applied when the flag is omitted.
    return args


def _plot_grid2x3(outpath: str, records, args):
    """Render six paired low/high-domain reconstructions on one publication canvas."""
    if len(records) != 6:
        raise ValueError("grid2x3 requires exactly 6 completed records; got %d." % len(records))

    panel_labels = _parse_text_list(
        args.grid_panel_labels, expected=6, default=["i)", "ii)", "iii)", "iv)", "v)", "vi)"]
    )
    row_labels = _parse_text_list(
        args.grid_row_labels, expected=2, default=["High-mass test domain", "Low-mass test domain"]
    )

    fig = plt.figure(figsize=(float(args.grid_width), float(args.grid_height)))
    outer = fig.add_gridspec(
        2, 3,
        left=float(args.grid_left),
        right=float(args.grid_right),
        bottom=float(args.grid_bottom),
        top=float(args.grid_top),
        wspace=float(args.grid_wspace),
        hspace=float(args.grid_hspace),
    )

    axes = [[None for _ in range(3)] for _ in range(2)]
    title_axes = [[None for _ in range(3)] for _ in range(2)]

    band_ratio = max(0.02, float(args.grid_panel_title_band_ratio))
    for k, rec in enumerate(records):
        row = k // 3
        col = k % 3
        inner = outer[row, col].subgridspec(
            2, 1, height_ratios=[band_ratio, 1.0], hspace=0.0
        )
        tax = fig.add_subplot(inner[0])
        tax.axis("off")
        share_ref = axes[0][col] if bool(args.grid_share_x) and row > 0 else None
        ax = fig.add_subplot(inner[1], sharex=share_ref)
        axes[row][col] = ax
        title_axes[row][col] = tax

        sample = rec["sample"]
        home = rec["home"]
        adapted = rec["adapted"]
        results = [home, adapted]
        by_domain = {str(r.get("model_domain", "unknown")).lower(): r for r in results}

        x = np.asarray(sample["times_sl"], dtype=np.float64)
        clean = sample.get("clean_sl", None)

        if bool(args.grid_uncertainty_band):
            for result in results:
                lo = result.get("lo", None)
                hi = result.get("hi", None)
                if lo is None or hi is None:
                    continue
                style = _model_style(result.get("model_domain", "unknown"))
                ax.fill_between(
                    x, lo, hi,
                    color=style["color"],
                    alpha=style["band_alpha"],
                    linewidth=0.0,
                    zorder=1,
                )

        # Keep colour tied to model domain rather than home/adapted role so the
        # visual meaning remains fixed when the in-domain model changes by row.
        for domain in ("low", "high"):
            result = by_domain.get(domain, None)
            if result is None:
                continue
            style = _model_style(domain)
            ax.plot(
                x, result["recon_td"],
                color=style["color"],
                lw=style["lw"],
                alpha=style["line_alpha"],
                zorder=style["zorder"],
            )

        # Fall back to the supplied model labels if domain inference is unavailable.
        if "low" not in by_domain and "high" not in by_domain:
            for result in results:
                style = _model_style(result.get("model_domain", "unknown"))
                ax.plot(
                    x, result["recon_td"],
                    color=style["color"],
                    lw=style["lw"],
                    alpha=style["line_alpha"],
                    zorder=style["zorder"],
                )

        if clean is not None:
            ax.plot(
                x, np.asarray(clean, dtype=np.float64),
                color="tab:purple",
                lw=1.10,
                alpha=0.85,
                zorder=6,
            )

        total_mass = float(sample["m1"] + sample["m2"])
        q = _mass_ratio_q(sample["m1"], sample["m2"])
        inj_snr = float(sample.get("inj_snr", float("nan")))
        high_match = by_domain.get("high", {}).get("match", float("nan"))
        low_match = by_domain.get("low", {}).get("match", float("nan"))

        line1 = "High-mass match = %s, Low-mass match = %s" % (
            _match_text(high_match), _match_text(low_match)
        )
        line2 = r"$M_{\rm tot}=%.1f\,M_{\odot}$, $q=%.2f$" % (total_mass, q)
        tax.text(
            0.5, float(args.grid_panel_title_text_y),
            line1 + "\n" + line2,
            ha="center", va="center",
            fontsize=float(args.grid_panel_title_fontsize),
        )

        ax.text(
            0.015, 0.955, panel_labels[k],
            transform=ax.transAxes,
            ha="left", va="top",
            fontsize=float(args.grid_panel_label_fontsize),
            fontweight="bold",
            zorder=10,
        )

        if args.xlim_min is not None or args.xlim_max is not None:
            ax.set_xlim(left=args.xlim_min, right=args.xlim_max)

        ax.grid(True, ls=":", alpha=0.35)
        ax.tick_params(axis="both", labelsize=max(8.0, float(args.grid_axis_label_fontsize) - 3.0))

        if col == 0:
            ax.set_ylabel("Strain", fontsize=float(args.grid_axis_label_fontsize))
        if row == 1:
            ax.set_xlabel("Time from merger (s)", fontsize=float(args.grid_axis_label_fontsize))
        elif bool(args.grid_share_x):
            ax.tick_params(axis="x", labelbottom=False)

    fig.suptitle(
        str(args.grid_title),
        fontsize=float(args.grid_title_fontsize),
        y=float(args.grid_title_y),
    )

    # Place row labels from the final axes positions so they remain centred when
    # the grid geometry is adjusted from the command line.
    for row in range(2):
        pos = axes[row][0].get_position()
        fig.text(
            float(args.grid_row_label_x),
            0.5 * (pos.y0 + pos.y1),
            row_labels[row],
            ha="center", va="center", rotation=90,
            fontsize=float(args.grid_row_label_fontsize),
        )

    legend_handles = [
        Line2D([0], [0], color=_model_style("low")["color"], lw=2.1, label="Low-mass model reconstruction"),
        Line2D([0], [0], color=_model_style("high")["color"], lw=1.6, label="High-mass model reconstruction"),
        Line2D([0], [0], color="tab:purple", lw=1.2, label="Clean waveform"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=3,
        frameon=False,
        fontsize=float(args.grid_legend_fontsize),
        bbox_to_anchor=(0.5, float(args.grid_legend_bbox_y)),
    )

    _ensure_dir(os.path.dirname(os.path.abspath(outpath)))
    fig.savefig(outpath, dpi=int(args.dpi), bbox_inches="tight")
    plt.close(fig)


def _write_csv_row(path: str, row: dict):
    _ensure_dir(os.path.dirname(os.path.abspath(path)))
    exists = os.path.exists(path)
    fields = [
        "idx", "m1", "m2", "total_mass", "mass_ratio", "chirp_mass", "inj_snr",
        "home_label", "home_model_domain", "adapted_label", "adapted_model_domain",
        "home_match", "adapted_match", "high_model_match", "low_model_match",
        "home_mae", "adapted_mae", "high_model_mae", "low_model_mae",
        "uncertainty", "plot_clean_td",
    ]
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if not exists:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in fields})


def _read_done(csv_path: str):
    done = set()
    if not os.path.exists(csv_path):
        return done
    try:
        with open(csv_path, "r", newline="") as f:
            r = csv.DictReader(f)
            for row in r:
                if "idx" in row:
                    done.add(int(row["idx"]))
    except Exception:
        return set()
    return done


# -----------------------------------------------------------------------------
# Trend plotting
# -----------------------------------------------------------------------------

def _read_metrics_rows(csv_path: str):
    rows = []
    if not os.path.exists(csv_path):
        return rows
    try:
        with open(csv_path, "r", newline="") as f:
            r = csv.DictReader(f)
            for row in r:
                if row is not None:
                    rows.append(dict(row))
    except Exception:
        return []
    return rows


def _row_float(row: dict, key: str, default=np.nan) -> float:
    try:
        return float(row.get(key, default))
    except Exception:
        return float(default)


def _trend_axis_label(key: str) -> str:
    labels = {
        "total_mass": "Total mass ($M_{\\odot}$)",
        "mass_ratio": "Mass ratio",
        "chirp_mass": "Chirp mass ($M_{\\odot}$)",
        "inj_snr": "Injected SNR",
        "m1": "Primary mass ($M_{\\odot}$)",
        "m2": "Secondary mass ($M_{\\odot}$)",
    }
    return labels.get(str(key), str(key))


def _trend_metric_label(metric: str) -> str:
    metric = str(metric).lower().strip()
    if metric == "mae":
        return "MAE"
    return "Match score"


def _trend_series_defs(args):
    metric = str(args.trend_metric).lower().strip()
    if metric == "mae":
        suffix = "mae"
    else:
        suffix = "match"

    series_mode = str(args.trend_series).lower().strip()
    if series_mode == "role":
        return [
            ("home_%s" % suffix, "Home model", "tab:orange"),
            ("adapted_%s" % suffix, "Adapted model", "tab:blue"),
        ]

    return [
        ("low_model_%s" % suffix, "Low-mass model", "tab:cyan"),
        ("high_model_%s" % suffix, "High-mass model", "tab:red"),
    ]


def _extract_xy(rows, x_col: str, y_col: str):
    xs = []
    ys = []
    for row in rows:
        x = _row_float(row, x_col)
        y = _row_float(row, y_col)
        if np.isfinite(x) and np.isfinite(y):
            xs.append(float(x))
            ys.append(float(y))
    return np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64)


def _rolling_nanmedian(vals: np.ndarray, window: int) -> np.ndarray:
    vals = np.asarray(vals, dtype=np.float64).reshape(-1)
    window = int(max(1, window))
    if window <= 1 or vals.size == 0:
        return vals
    if window % 2 == 0:
        window += 1
    half = window // 2
    out = np.full(vals.shape, np.nan, dtype=np.float64)
    for i in range(vals.size):
        lo = max(0, i - half)
        hi = min(vals.size, i + half + 1)
        chunk = vals[lo:hi]
        if np.any(np.isfinite(chunk)):
            out[i] = float(np.nanmedian(chunk))
    return out


def _binned_median_stats(x, y, nbins: int, min_count: int, q_lo: float, q_hi: float, rolling_window: int):
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    ok = np.isfinite(x) & np.isfinite(y)
    x = x[ok]
    y = y[ok]
    nbins = int(max(1, nbins))
    min_count = int(max(1, min_count))

    if x.size < 2 or y.size < 2:
        centers = np.full(nbins, np.nan, dtype=np.float64)
        vals = np.full(nbins, np.nan, dtype=np.float64)
        qlos = np.full(nbins, np.nan, dtype=np.float64)
        qhis = np.full(nbins, np.nan, dtype=np.float64)
        counts = np.zeros(nbins, dtype=np.int64)
        return centers, vals, qlos, qhis, counts

    xmin = float(np.nanmin(x))
    xmax = float(np.nanmax(x))
    if not np.isfinite(xmin) or not np.isfinite(xmax):
        xmin, xmax = 0.0, 1.0
    if xmax <= xmin:
        pad = max(abs(xmin) * 0.01, 1.0)
        xmin -= pad
        xmax += pad

    edges = np.linspace(xmin, xmax, nbins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    vals = np.full(nbins, np.nan, dtype=np.float64)
    qlos = np.full(nbins, np.nan, dtype=np.float64)
    qhis = np.full(nbins, np.nan, dtype=np.float64)
    counts = np.zeros(nbins, dtype=np.int64)

    bin_ids = np.digitize(x, edges, right=False) - 1
    bin_ids = np.clip(bin_ids, 0, nbins - 1)

    q_lo = float(np.clip(q_lo, 0.0, 1.0))
    q_hi = float(np.clip(q_hi, 0.0, 1.0))
    if q_hi < q_lo:
        q_lo, q_hi = q_hi, q_lo

    for b in range(nbins):
        yy = y[bin_ids == b]
        yy = yy[np.isfinite(yy)]
        counts[b] = int(yy.size)
        if yy.size >= min_count:
            vals[b] = float(np.nanmedian(yy))
            qlos[b] = float(np.nanquantile(yy, q_lo))
            qhis[b] = float(np.nanquantile(yy, q_hi))

    vals_smooth = _rolling_nanmedian(vals, int(rolling_window))
    return centers, vals_smooth, qlos, qhis, counts


def _plot_lowess_curve(ax, x, y, label: str, color: str, args):
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    ok = np.isfinite(x) & np.isfinite(y)
    x = x[ok]
    y = y[ok]
    if x.size < 3:
        return False

    order = np.argsort(x)
    x = x[order]
    y = y[order]

    if not _HAS_STATSMODELS_LOWESS:
        return False

    frac = float(np.clip(args.lowess_frac, 0.05, 1.0))
    sm = statsmodels_lowess(y, x, frac=frac, return_sorted=True)
    if sm is None or len(sm) == 0:
        return False
    ax.plot(sm[:, 0], sm[:, 1], lw=float(args.trend_linewidth), color=color, label="%s LOWESS" % label, zorder=5)
    return True


def _plot_trend_file(rows, trend_dir: str, args, method: str, nbins=None):
    _ensure_dir(trend_dir)
    method = str(method).lower().strip()
    x_col = str(args.trend_x)
    metric = str(args.trend_metric).lower().strip()
    series_defs = _trend_series_defs(args)

    fig, ax = plt.subplots(figsize=(8.0, 5.2))
    summary_rows = []
    plotted_any = False

    for y_col, label, color in series_defs:
        x, y = _extract_xy(rows, x_col, y_col)
        if x.size == 0:
            summary_rows.append({
                "method": method,
                "bins": "" if nbins is None else int(nbins),
                "series": label,
                "column": y_col,
                "n_points": 0,
                "finite_bins": 0,
                "min_bin_count": 0,
                "max_bin_count": 0,
                "passes_auto": 0,
            })
            continue

        if bool(args.trend_show_scatter):
            ax.scatter(x, y, s=float(args.trend_scatter_size), alpha=float(args.trend_scatter_alpha), color=color, label="%s samples" % label, zorder=2)
            plotted_any = True

        if method == "lowess":
            ok = _plot_lowess_curve(ax, x, y, label, color, args)
            plotted_any = plotted_any or ok
            summary_rows.append({
                "method": method,
                "bins": "",
                "series": label,
                "column": y_col,
                "n_points": int(x.size),
                "finite_bins": "",
                "min_bin_count": "",
                "max_bin_count": "",
                "passes_auto": int(ok),
            })
            continue

        centers, med, qlo, qhi, counts = _binned_median_stats(
            x,
            y,
            nbins=int(nbins),
            min_count=int(args.trend_min_bin_count),
            q_lo=float(args.trend_q_lo),
            q_hi=float(args.trend_q_hi),
            rolling_window=int(args.trend_rolling_window),
        )
        finite = np.isfinite(centers) & np.isfinite(med)
        if np.any(finite):
            ax.plot(
                centers[finite],
                med[finite],
                marker="o",
                lw=float(args.trend_linewidth),
                color=color,
                label="%s binned median" % label,
                zorder=6,
            )
            if bool(args.trend_band):
                band_ok = finite & np.isfinite(qlo) & np.isfinite(qhi)
                if np.any(band_ok):
                    ax.fill_between(centers[band_ok], qlo[band_ok], qhi[band_ok], color=color, alpha=float(args.trend_band_alpha), zorder=1)
            plotted_any = True

        finite_bins = int(np.sum(finite))
        nonzero_counts = counts[counts > 0]
        min_bin_count = int(np.min(nonzero_counts)) if nonzero_counts.size else 0
        max_bin_count = int(np.max(counts)) if counts.size else 0
        needed_bins = int(np.ceil(float(nbins) * float(args.trend_min_nonempty_frac)))
        passes_auto = int(finite_bins >= max(2, needed_bins))
        summary_rows.append({
            "method": method,
            "bins": int(nbins),
            "series": label,
            "column": y_col,
            "n_points": int(x.size),
            "finite_bins": int(finite_bins),
            "min_bin_count": int(min_bin_count),
            "max_bin_count": int(max_bin_count),
            "passes_auto": int(passes_auto),
        })

    if not plotted_any:
        plt.close(fig)
        return None, summary_rows

    ylabel = _trend_metric_label(metric)
    xlabel = _trend_axis_label(x_col)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    title = "%s vs %s" % (ylabel, xlabel)
    if method == "binned_median" and nbins is not None:
        title += ", %d bins" % int(nbins)
        if int(args.trend_rolling_window) > 1:
            title += ", rolling median window=%d" % int(args.trend_rolling_window)
    elif method == "lowess":
        title += ", LOWESS frac=%.2f" % float(args.lowess_frac)
    ax.set_title(title)
    ax.grid(True, ls=":", alpha=0.40)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()

    if method == "lowess":
        fname = "trend_lowess_%s_vs_%s.png" % (metric, x_col)
    else:
        fname = "trend_binned_median_%s_vs_%s_bins_%02d.png" % (metric, x_col, int(nbins))
    outp = os.path.join(trend_dir, fname)
    fig.savefig(outp, dpi=int(args.dpi), bbox_inches="tight")
    plt.close(fig)
    return outp, summary_rows


def _write_trend_summary(path: str, rows) -> None:
    if not rows:
        return
    fields = [
        "method", "bins", "series", "column", "n_points", "finite_bins",
        "min_bin_count", "max_bin_count", "passes_auto", "plot_path",
    ]
    _ensure_dir(os.path.dirname(os.path.abspath(path)))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k, "") for k in fields})


def _make_trend_plots_from_csv(csv_path: str, outdir: str, args):
    if bool(args.no_trend_plots):
        return []
    method = str(args.trend_method).lower().strip()
    if method == "none":
        return []

    rows = _read_metrics_rows(csv_path)
    if len(rows) == 0:
        _log(args, "[trend] no CSV rows available; skipping trend plots")
        return []

    trend_dir = os.path.join(outdir, "trend_plots")
    _ensure_dir(trend_dir)
    saved = []
    summary = []

    if method in ("lowess", "both"):
        outp, rows_summary = _plot_trend_file(rows, trend_dir, args, method="lowess", nbins=None)
        for row in rows_summary:
            row["plot_path"] = "" if outp is None else outp
        summary.extend(rows_summary)
        if outp is not None:
            saved.append(outp)
        elif method == "lowess":
            _log(args, "[trend] LOWESS unavailable or too few points; no LOWESS plot saved")

    if method in ("binned_median", "both"):
        bmin = int(max(1, args.trend_bin_min))
        bmax = int(max(bmin, args.trend_bin_max))
        bin_to_path = {}
        for nb in range(bmin, bmax + 1):
            outp, rows_summary = _plot_trend_file(rows, trend_dir, args, method="binned_median", nbins=nb)
            for row in rows_summary:
                row["plot_path"] = "" if outp is None else outp
            summary.extend(rows_summary)
            if outp is not None:
                saved.append(outp)
                bin_to_path[int(nb)] = outp

        # Select the highest bin count for which every requested series passes the sparse-bin check.
        best_bins = None
        for nb in range(bmin, bmax + 1):
            rows_nb = [r for r in summary if str(r.get("method")) == "binned_median" and str(r.get("bins")) == str(nb)]
            if rows_nb and all(int(r.get("passes_auto", 0)) == 1 for r in rows_nb):
                best_bins = int(nb)
        if best_bins is not None and best_bins in bin_to_path:
            selected_path = os.path.join(
                trend_dir,
                "trend_selected_binned_median_%s_vs_%s_bins_%02d.png" % (str(args.trend_metric), str(args.trend_x), best_bins),
            )
            try:
                shutil.copyfile(bin_to_path[best_bins], selected_path)
                saved.append(selected_path)
                _log(args, "[trend] selected %d bins as the highest non-sparse binned median plot" % best_bins)
            except Exception:
                pass
        else:
            _log(args, "[trend] no bin count passed the automatic sparse-bin check")

    summary_path = os.path.join(trend_dir, "trend_bin_sweep_summary.csv")
    _write_trend_summary(summary_path, summary)
    if summary:
        saved.append(summary_path)

    _log(args, "[trend] saved %d trend outputs in %s" % (len(saved), trend_dir))
    return saved



# -----------------------------------------------------------------------------
# Empirical mass-domain analysis
# -----------------------------------------------------------------------------
_EMPIRICAL_REGION_ORDER = [
    "L-L",
    "T-L",
    "H-L",
    "T-T",
    "H-T",
    "H-H",
]

_EMPIRICAL_REGION_NAMES = {
    "L-L": "Low x Low",
    "T-L": "Transfer x Low",
    "H-L": "High x Low",
    "T-T": "Transfer x Transfer",
    "H-T": "High x Transfer",
    "H-H": "High x High",
}

_EMPIRICAL_PANEL_POSITIONS = {
    "H-L": (0, 0),
    "H-T": (0, 1),
    "H-H": (0, 2),
    "T-L": (1, 0),
    "T-T": (1, 1),
    "L-L": (2, 0),
}


def _parse_numeric_edges(text: str, default_values):
    if text is None or str(text).strip() == "":
        vals = [float(v) for v in default_values]
    else:
        vals = [float(v.strip()) for v in str(text).split(",") if v.strip()]
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size < 2 or not np.all(np.isfinite(arr)) or np.any(np.diff(arr) <= 0.0):
        raise ValueError("Edges must be a strictly increasing comma-separated list.")
    return arr


def _load_empirical_paired_dataframe(csv_path: str):
    """Load one row per physical sample with low/high model match columns."""
    df = pd.read_csv(csv_path)
    df.columns = [str(c).strip() for c in df.columns]

    required_meta = {"idx", "m1", "m2", "inj_snr"}
    missing_meta = sorted(required_meta.difference(df.columns))
    if missing_meta:
        raise ValueError(
            "Empirical domain plots require CSV columns: %s. Missing: %s"
            % (", ".join(sorted(required_meta)), ", ".join(missing_meta))
        )

    if {"low_model_match", "high_model_match"}.issubset(df.columns):
        paired = (
            df[["idx", "m1", "m2", "inj_snr", "low_model_match", "high_model_match"]]
            .drop_duplicates(subset=["idx"], keep="first")
            .copy()
        )
        paired = paired.rename(
            columns={
                "low_model_match": "low_match",
                "high_model_match": "high_match",
            }
        )
    elif {"train_domain", "global_match_recon"}.issubset(df.columns):
        work = df.copy()
        work["train_domain"] = work["train_domain"].astype(str).str.lower().str.strip()
        work = work[work["train_domain"].isin(["low", "high"])].copy()
        if work.empty:
            raise ValueError("No low/high train_domain rows were found in the CSV.")

        meta = (
            work[["idx", "m1", "m2", "inj_snr"]]
            .drop_duplicates(subset=["idx"], keep="first")
            .set_index("idx")
        )
        wide = work.pivot_table(
            index="idx",
            columns="train_domain",
            values="global_match_recon",
            aggfunc="first",
        )
        if "low" not in wide.columns or "high" not in wide.columns:
            raise ValueError("The long-form CSV must contain both low and high train_domain rows per sample.")
        wide = wide.rename(columns={"low": "low_match", "high": "high_match"})
        paired = meta.join(wide[["low_match", "high_match"]], how="inner").reset_index()
    else:
        raise ValueError(
            "Unsupported CSV format. Expected either low_model_match/high_model_match columns "
            "or long-form train_domain/global_match_recon columns."
        )

    numeric_cols = ["idx", "m1", "m2", "inj_snr", "low_match", "high_match"]
    for col in numeric_cols:
        paired[col] = pd.to_numeric(paired[col], errors="coerce")

    paired = paired.dropna(subset=["idx", "m1", "m2", "inj_snr", "low_match", "high_match"]).copy()
    if paired.empty:
        raise ValueError("No complete paired low/high model rows were available after cleaning.")

    # Enforce the primary/secondary mass convention for unordered input CSV rows.
    primary = np.maximum(paired["m1"].to_numpy(dtype=float), paired["m2"].to_numpy(dtype=float))
    secondary = np.minimum(paired["m1"].to_numpy(dtype=float), paired["m2"].to_numpy(dtype=float))
    paired["m1"] = primary
    paired["m2"] = secondary
    paired["match_difference"] = paired["high_match"] - paired["low_match"]
    return paired.sort_values("idx").reset_index(drop=True)


def _component_domain(value: float, mass_min: float, low_max: float, high_min: float, mass_max: float):
    value = float(value)
    if not np.isfinite(value) or value < mass_min or value > mass_max:
        return None
    if value <= low_max:
        return "Low"
    if value < high_min:
        return "Transfer"
    return "High"


def _add_empirical_regions(paired: pd.DataFrame, args):
    out = paired.copy()
    out["m1_domain"] = out["m1"].map(
        lambda v: _component_domain(
            v,
            float(args.empirical_mass_min),
            float(args.empirical_low_max),
            float(args.empirical_high_min),
            float(args.empirical_mass_max),
        )
    )
    out["m2_domain"] = out["m2"].map(
        lambda v: _component_domain(
            v,
            float(args.empirical_mass_min),
            float(args.empirical_low_max),
            float(args.empirical_high_min),
            float(args.empirical_mass_max),
        )
    )
    code_map = {"Low": "L", "Transfer": "T", "High": "H"}
    out["mass_region"] = [
        "%s-%s" % (code_map.get(a, "?"), code_map.get(b, "?"))
        for a, b in zip(out["m1_domain"], out["m2_domain"])
    ]
    out = out[out["mass_region"].isin(_EMPIRICAL_REGION_ORDER)].copy()
    return out


def _mass_edges_from_args(args):
    mass_min = float(args.empirical_mass_min)
    mass_max = float(args.empirical_mass_max)
    width = float(args.empirical_mass_bin_width)
    if width <= 0.0 or mass_max <= mass_min:
        raise ValueError("Empirical mass limits and bin width are invalid.")
    n_steps = int(round((mass_max - mass_min) / width))
    if n_steps < 1 or not np.isclose(mass_min + n_steps * width, mass_max, atol=1e-8):
        raise ValueError("Mass range must be exactly divisible by --empirical-mass-bin-width.")
    return np.linspace(mass_min, mass_max, n_steps + 1, dtype=np.float64)


def _bin_ids(values, edges):
    values = np.asarray(values, dtype=np.float64)
    ids = np.searchsorted(edges, values, side="right") - 1
    ids[np.isclose(values, edges[-1], rtol=0.0, atol=1e-10)] = len(edges) - 2
    valid = (ids >= 0) & (ids < len(edges) - 1)
    return ids, valid


def _empirical_cmap():
    low_color = _model_style("low")["color"]
    high_color = _model_style("high")["color"]
    return LinearSegmentedColormap.from_list(
        "low_to_high_model_advantage",
        [low_color, "white", high_color],
        N=256,
    )


def _draw_halo_line(ax, x_values, y_values, dark="black"):
    ax.plot(x_values, y_values, color="white", lw=5.0, solid_capstyle="butt", zorder=8)
    ax.plot(x_values, y_values, color=dark, lw=1.6, solid_capstyle="butt", zorder=9)


def _draw_domain_brackets(ax, args):
    mass_min = float(args.empirical_mass_min)
    mass_max = float(args.empirical_mass_max)
    low_max = float(args.empirical_low_max)
    high_min = float(args.empirical_high_min)
    span = mass_max - mass_min
    bands = [
        ("Low", mass_min, low_max),
        ("Transfer", low_max, high_min),
        ("High", high_min, mass_max),
    ]

    for label, lo, hi in bands:
        x0 = (lo - mass_min) / span
        x1 = (hi - mass_min) / span
        xc = 0.5 * (x0 + x1)
        y = -0.075
        ax.plot([x0, x1], [y, y], transform=ax.transAxes, color="black", lw=1.0, clip_on=False)
        ax.plot([x0, x0], [y - 0.012, y + 0.012], transform=ax.transAxes, color="black", lw=1.0, clip_on=False)
        ax.plot([x1, x1], [y - 0.012, y + 0.012], transform=ax.transAxes, color="black", lw=1.0, clip_on=False)
        ax.text(xc, y - 0.030, label, transform=ax.transAxes, ha="center", va="top", fontsize=9, clip_on=False)

        y0 = (lo - mass_min) / span
        y1 = (hi - mass_min) / span
        yc = 0.5 * (y0 + y1)
        x = -0.075
        ax.plot([x, x], [y0, y1], transform=ax.transAxes, color="black", lw=1.0, clip_on=False)
        ax.plot([x - 0.012, x + 0.012], [y0, y0], transform=ax.transAxes, color="black", lw=1.0, clip_on=False)
        ax.plot([x - 0.012, x + 0.012], [y1, y1], transform=ax.transAxes, color="black", lw=1.0, clip_on=False)
        ax.text(x - 0.030, yc, label, transform=ax.transAxes, ha="right", va="center", rotation=90, fontsize=9, clip_on=False)


def _make_component_mass_advantage_plot(paired: pd.DataFrame, outdir: str, args):
    edges = _mass_edges_from_args(args)
    n_bins = len(edges) - 1
    min_count = int(max(1, args.empirical_min_cell_count))

    m1_ids, m1_valid = _bin_ids(paired["m1"].to_numpy(dtype=float), edges)
    m2_ids, m2_valid = _bin_ids(paired["m2"].to_numpy(dtype=float), edges)
    work = paired.loc[m1_valid & m2_valid].copy()
    work["m1_bin_id"] = m1_ids[m1_valid & m2_valid]
    work["m2_bin_id"] = m2_ids[m1_valid & m2_valid]

    mean_grid = np.full((n_bins, n_bins), np.nan, dtype=np.float64)
    count_grid = np.zeros((n_bins, n_bins), dtype=np.int64)
    std_grid = np.full((n_bins, n_bins), np.nan, dtype=np.float64)
    median_grid = np.full((n_bins, n_bins), np.nan, dtype=np.float64)
    records = []

    grouped = work.groupby(["m1_bin_id", "m2_bin_id"], sort=True)["match_difference"]
    stats_map = {}
    for (iy, ix), values in grouped:
        arr = values.to_numpy(dtype=float)
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            continue
        stats_map[(int(iy), int(ix))] = {
            "count": int(arr.size),
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr, ddof=1)) if arr.size > 1 else float("nan"),
            "median": float(np.median(arr)),
        }

    for iy in range(n_bins):
        for ix in range(n_bins):
            stats = stats_map.get((iy, ix), None)
            count = 0 if stats is None else int(stats["count"])
            mean = np.nan if stats is None else float(stats["mean"])
            std = np.nan if stats is None else float(stats["std"])
            median = np.nan if stats is None else float(stats["median"])
            physical = bool(edges[iy] >= edges[ix] - 1e-12)
            plotted = bool(physical and count >= min_count and np.isfinite(mean))

            count_grid[iy, ix] = count
            if plotted:
                mean_grid[iy, ix] = mean
                std_grid[iy, ix] = std
                median_grid[iy, ix] = median

            records.append({
                "m1_lower": float(edges[iy]),
                "m1_upper": float(edges[iy + 1]),
                "m2_lower": float(edges[ix]),
                "m2_upper": float(edges[ix + 1]),
                "count": int(count),
                "mean_difference": mean,
                "std_difference": std,
                "median_difference": median,
                "is_physical": int(physical),
                "is_plotted": int(plotted),
            })

    values_path = os.path.join(outdir, "10a_component_mass_advantage_values.csv")
    counts_path = os.path.join(outdir, "10a_component_mass_advantage_counts.csv")
    pd.DataFrame(records).to_csv(values_path, index=False)

    interval_labels = ["%g-%g" % (edges[i], edges[i + 1]) for i in range(n_bins)]
    pd.DataFrame(count_grid, index=interval_labels, columns=interval_labels).to_csv(
        counts_path,
        index_label="m1_bin\\m2_bin",
    )

    finite = mean_grid[np.isfinite(mean_grid)]
    if finite.size == 0:
        raise ValueError("No component-mass cells passed the minimum sample count.")
    if args.empirical_color_limit is None:
        color_limit = float(np.max(np.abs(finite)))
    else:
        color_limit = abs(float(args.empirical_color_limit))
    color_limit = max(color_limit, 1e-6)

    fig, ax = plt.subplots(figsize=(9.4, 8.1))
    ax.set_facecolor("#e9e9e9")
    cmap = _empirical_cmap()
    norm = TwoSlopeNorm(vmin=-color_limit, vcenter=0.0, vmax=color_limit)
    masked = np.ma.masked_invalid(mean_grid)
    mesh = ax.pcolormesh(
        edges,
        edges,
        masked,
        cmap=cmap,
        norm=norm,
        shading="flat",
        edgecolors="white",
        linewidth=0.35,
        zorder=2,
    )

    # Mark physical cells with insufficient samples without assigning a statistic.
    for rec in records:
        if rec["is_physical"] and rec["count"] > 0 and not rec["is_plotted"]:
            ax.add_patch(Rectangle(
                (rec["m2_lower"], rec["m1_lower"]),
                rec["m2_upper"] - rec["m2_lower"],
                rec["m1_upper"] - rec["m1_lower"],
                facecolor="#e0e0e0",
                edgecolor="#888888",
                hatch="xx",
                linewidth=0.45,
                zorder=4,
            ))

    mass_min = float(args.empirical_mass_min)
    mass_max = float(args.empirical_mass_max)
    low_max = float(args.empirical_low_max)
    high_min = float(args.empirical_high_min)

    # Mask the duplicated m2 > m1 half of the component-mass plane.
    ax.add_patch(Polygon(
        [(mass_min, mass_min), (mass_max, mass_min), (mass_max, mass_max)],
        closed=True,
        facecolor="#f7f7f7",
        edgecolor="#d4d4d4",
        hatch="///",
        linewidth=0.0,
        zorder=5,
    ))
    ax.text(
        mass_min + 0.77 * (mass_max - mass_min),
        mass_min + 0.40 * (mass_max - mass_min),
        "$m_2>m_1$\n(excluded)",
        ha="center",
        va="center",
        color="#777777",
        rotation=-45,
        fontsize=9,
        zorder=6,
    )

    # Draw domain boundaries with a white halo for visibility across the colour map.
    _draw_halo_line(ax, [low_max, low_max], [low_max, mass_max])
    _draw_halo_line(ax, [high_min, high_min], [high_min, mass_max])
    _draw_halo_line(ax, [mass_min, low_max], [low_max, low_max])
    _draw_halo_line(ax, [mass_min, high_min], [high_min, high_min])
    ax.plot(
        [mass_min, mass_max],
        [mass_min, mass_max],
        color="black",
        lw=1.1,
        ls="--",
        alpha=0.85,
        zorder=10,
    )

    region_positions = {
        "L-L": (20.0, 32.0),
        "T-L": (25.0, 50.0),
        "H-L": (25.0, 75.0),
        "T-T": (45.0, 55.0),
        "H-T": (50.0, 75.0),
        "H-H": (68.0, 82.0),
    }
    # Rescale region-label positions when non-default mass limits are used.
    if not (np.isclose(mass_min, 10.0) and np.isclose(mass_max, 90.0) and np.isclose(low_max, 40.0) and np.isclose(high_min, 60.0)):
        region_positions = {
            "L-L": (0.33 * mass_min + 0.67 * low_max, 0.15 * mass_min + 0.85 * low_max),
            "T-L": (0.5 * (mass_min + low_max), 0.5 * (low_max + high_min)),
            "H-L": (0.5 * (mass_min + low_max), 0.5 * (high_min + mass_max)),
            "T-T": (0.75 * low_max + 0.25 * high_min, 0.25 * low_max + 0.75 * high_min),
            "H-T": (0.5 * (low_max + high_min), 0.5 * (high_min + mass_max)),
            "H-H": (0.75 * high_min + 0.25 * mass_max, 0.25 * high_min + 0.75 * mass_max),
        }
    for code, (xpos, ypos) in region_positions.items():
        ax.text(
            xpos,
            ypos,
            code,
            ha="center",
            va="center",
            fontsize=9,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="black", alpha=0.86),
            zorder=11,
        )

    _draw_domain_brackets(ax, args)
    ax.set_xlim(mass_min, mass_max)
    ax.set_ylim(mass_min, mass_max)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Secondary component mass, $m_2$ ($M_{\\odot}$)", labelpad=38)
    ax.set_ylabel("Primary component mass, $m_1$ ($M_{\\odot}$)", labelpad=48)
    ax.set_title("Relative Model Performance Across Component-Mass Space")

    cbar = fig.colorbar(mesh, ax=ax, fraction=0.046, pad=0.045)
    cbar.set_label("Mean match advantage: high-mass model minus low-mass model")

    legend_items = [
        Patch(facecolor="#e0e0e0", edgecolor="#888888", hatch="xx", label="Below minimum sample count"),
        Line2D([0], [0], color="black", lw=1.6, label="Domain boundary"),
        Line2D([0], [0], color="black", lw=1.1, ls="--", label="$m_1=m_2$"),
    ]
    ax.legend(handles=legend_items, loc="lower right", frameon=True, fontsize=8.5)
    fig.subplots_adjust(left=0.22, bottom=0.25, right=0.88, top=0.91)

    plot_path = os.path.join(outdir, "10a_component_mass_advantage.png")
    fig.savefig(plot_path, dpi=int(args.dpi), bbox_inches="tight")
    plt.close(fig)
    return [plot_path, values_path, counts_path]


def _assign_snr_bins(values, edges):
    values = np.asarray(values, dtype=np.float64)
    ids = np.searchsorted(edges, values, side="right") - 1
    ids[np.isclose(values, edges[-1], rtol=0.0, atol=1e-10)] = len(edges) - 2
    valid = (ids >= 0) & (ids < len(edges) - 1)
    return ids, valid


def _make_region_snr_plot(paired: pd.DataFrame, outdir: str, args):
    snr_edges = _parse_numeric_edges(args.empirical_snr_bins, [5, 10, 15, 20, 25, 30])
    work = _add_empirical_regions(paired, args)
    snr_ids, valid = _assign_snr_bins(work["inj_snr"].to_numpy(dtype=float), snr_edges)
    work = work.loc[valid].copy()
    work["snr_bin_id"] = snr_ids[valid]

    records = []
    summary_lookup = {}
    for region in _EMPIRICAL_REGION_ORDER:
        for sid in range(len(snr_edges) - 1):
            vals = work.loc[
                (work["mass_region"] == region) & (work["snr_bin_id"] == sid),
                "match_difference",
            ].to_numpy(dtype=float)
            vals = vals[np.isfinite(vals)]
            count = int(vals.size)
            mean = float(np.mean(vals)) if count else float("nan")
            std = float(np.std(vals, ddof=1)) if count > 1 else float("nan")
            median = float(np.median(vals)) if count else float("nan")
            row = {
                "mass_region": region,
                "mass_region_name": _EMPIRICAL_REGION_NAMES[region],
                "snr_lower": float(snr_edges[sid]),
                "snr_upper": float(snr_edges[sid + 1]),
                "count": count,
                "mean_difference": mean,
                "std_difference": std,
                "median_difference": median,
            }
            records.append(row)
            summary_lookup[(region, sid)] = row

    summary_path = os.path.join(outdir, "10b_region_snr_advantage_summary.csv")
    pd.DataFrame(records).to_csv(summary_path, index=False)

    finite_bounds = []
    for row in records:
        mean = row["mean_difference"]
        std = row["std_difference"]
        if np.isfinite(mean):
            finite_bounds.append(mean)
            if np.isfinite(std):
                finite_bounds.extend([mean - float(args.empirical_std_scale) * std, mean + float(args.empirical_std_scale) * std])
    if not finite_bounds:
        raise ValueError("No finite region-by-SNR summaries were available.")
    if args.empirical_snr_ylim is None:
        y_limit = 1.08 * float(np.max(np.abs(finite_bounds)))
    else:
        y_limit = abs(float(args.empirical_snr_ylim))
    y_limit = max(y_limit, 1e-6)

    fig, axes = plt.subplots(3, 3, figsize=(13.2, 10.2), sharex=False, sharey=True)
    for ax in axes.flat:
        ax.axis("off")

    x_positions = np.arange(len(snr_edges) - 1, dtype=float)
    x_labels = ["%g-%g" % (snr_edges[i], snr_edges[i + 1]) for i in range(len(snr_edges) - 1)]
    low_color = _model_style("low")["color"]
    high_color = _model_style("high")["color"]

    for region, (row_idx, col_idx) in _EMPIRICAL_PANEL_POSITIONS.items():
        ax = axes[row_idx, col_idx]
        ax.axis("on")
        means = []
        stds = []
        counts = []
        for sid in range(len(snr_edges) - 1):
            rec = summary_lookup[(region, sid)]
            means.append(rec["mean_difference"])
            stds.append(rec["std_difference"])
            counts.append(rec["count"])
        means = np.asarray(means, dtype=float)
        stds = np.asarray(stds, dtype=float)
        counts = np.asarray(counts, dtype=int)

        for xpos, mean, std, count in zip(x_positions, means, stds, counts):
            if count < int(args.empirical_min_snr_count) or not np.isfinite(mean):
                continue
            yerr = float(args.empirical_std_scale) * std if np.isfinite(std) else 0.0
            ax.errorbar(
                [xpos],
                [mean],
                yerr=[[yerr], [yerr]],
                fmt="none",
                ecolor="black",
                elinewidth=1.25,
                capsize=4.0,
                capthick=1.25,
                zorder=2,
            )
            point_color = high_color if mean >= 0.0 else low_color
            ax.scatter(
                [xpos],
                [mean],
                s=46,
                color=point_color,
                edgecolor="black",
                linewidth=0.65,
                zorder=3,
            )

        region_n = int(np.sum(counts))
        ax.set_title("%s (n=%d)" % (_EMPIRICAL_REGION_NAMES[region], region_n), fontsize=11)
        ax.axhline(0.0, color="black", lw=1.0, ls="--", alpha=0.80, zorder=1)
        ax.set_ylim(-y_limit, y_limit)
        ax.set_xlim(-0.55, len(x_positions) - 0.45)
        ax.set_xticks(x_positions)
        ax.set_xticklabels(x_labels, rotation=35, ha="right", fontsize=8)
        ax.tick_params(axis="x", labelbottom=True)
        ax.grid(axis="y", ls=":", alpha=0.40)

    fig.suptitle("Relative Model Performance by Mass Region and Signal SNR", fontsize=15, y=0.98)
    fig.supxlabel("Injected SNR bin", y=0.035)
    fig.supylabel("Mean match advantage: high-mass model minus low-mass model", x=0.035)

    legend_items = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=low_color, markeredgecolor="black", markersize=7, label="Low-mass model advantage"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=high_color, markeredgecolor="black", markersize=7, label="High-mass model advantage"),
        Line2D([0], [0], color="black", lw=1.25, marker="|", markersize=9, label="$\\pm 1\\sigma$ sample spread"),
    ]
    fig.legend(handles=legend_items, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.005))
    fig.tight_layout(rect=(0.055, 0.07, 1.0, 0.95), h_pad=2.0, w_pad=1.6)

    plot_path = os.path.join(outdir, "10b_region_snr_advantage.png")
    fig.savefig(plot_path, dpi=int(args.dpi), bbox_inches="tight")
    plt.close(fig)
    return [plot_path, summary_path]


def _make_empirical_domain_plots_from_csv(csv_path: str, outdir: str, args):
    if not bool(args.empirical_domain_analysis):
        return []
    _ensure_dir(outdir)
    paired = _load_empirical_paired_dataframe(csv_path)
    outputs = []
    outputs.extend(_make_component_mass_advantage_plot(paired, outdir, args))
    outputs.extend(_make_region_snr_plot(paired, outdir, args))

    paired_path = os.path.join(outdir, "empirical_domain_paired_samples.csv")
    paired.to_csv(paired_path, index=False)
    outputs.append(paired_path)
    _log(args, "[empirical] saved %d outputs in %s" % (len(outputs), outdir))
    return outputs

# -----------------------------------------------------------------------------
# Command-line interface and workflow
# -----------------------------------------------------------------------------
def build_parser():
    p = argparse.ArgumentParser("Compare two diffusion checkpoints on the same samples.")
    p.add_argument("--data", required=False, default=None, type=str, help="Input H5 file")
    p.add_argument("--home_ckpt", required=False, default=None, type=str, help="Home checkpoint")
    p.add_argument("--adapted_ckpt", required=False, default=None, type=str, help="Adapted checkpoint")
    p.add_argument("--outdir", required=False, default=None, type=str, help="Output directory")
    p.add_argument(
        "--plot_from_csv",
        "--plot-from-csv",
        "--metrics_csv",
        "--metrics-csv",
        dest="plot_from_csv",
        type=str,
        default=None,
        help="Read an existing compare_recons_metrics.csv and only make trend plots. No H5 or model loading.",
    )
    p.add_argument("--home_label", type=str, default="Home-domain model")
    p.add_argument("--adapted_label", type=str, default="Adapted model")
    p.add_argument(
        "--home_model_domain",
        type=str,
        default="auto",
        choices=["auto", "low", "high"],
        help="Home model domain for colours.",
    )
    p.add_argument(
        "--adapted_model_domain",
        type=str,
        default="auto",
        choices=["auto", "low", "high"],
        help="Adapted model domain for colours.",
    )
    p.add_argument("--home_meta_stats", type=str, default=None)
    p.add_argument("--adapted_meta_stats", type=str, default=None)

    p.add_argument("--device", type=str, default=None)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--t0", type=int, default=800)
    p.add_argument("--schedule", type=str, default="cosine", choices=["linear", "cosine"])
    p.add_argument("--init", type=str, default="y2t", choices=["noise", "y2t"])
    p.add_argument("--n_avg", type=int, default=16)
    p.add_argument("--selfcond_ema", type=float, default=0.95)
    p.add_argument("--eta_lowt", type=float, default=0.0)
    p.add_argument("--eta_tcut", type=int, default=100)

    p.add_argument("--sigma_mode", type=str, default="std", choices=["std", "mad", "fixed"])
    p.add_argument("--sigma_fixed", type=float, default=1.0)
    p.add_argument("--clamp_inputs", type=float, default=None)
    p.add_argument("--plot_clean_td", type=str, default="raw", choices=["raw", "filt", "both"])
    p.add_argument("--match_psd", type=str, default="aligo", choices=["dataset", "aligo"])

    p.add_argument("--uncertainty", type=str, default="envelope", choices=["none", "auto", "std", "quantile", "envelope"])
    p.add_argument(
        "--no_uncertainty_band",
        action="store_true",
        help="Alias for --uncertainty none.",
    )
    p.add_argument("--unc_scale", type=float, default=1.0)
    p.add_argument("--unc_q_lo", type=float, default=0.05)
    p.add_argument("--unc_q_hi", type=float, default=0.95)

    p.add_argument("--idx", type=int, default=None)
    p.add_argument("--idx_list", type=str, default=None, help="Comma-separated indices, or 'all'.")
    p.add_argument("--all", action="store_true", help="Process all indices in the H5 file.")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--max_samples", "--max-samples", dest="max_samples", type=int, default=None, help="Stop after this many new samples in this run.")
    p.add_argument("--max_runtime_hours", "--max-runtime-hours", "--max_hours", "--max-hours", dest="max_runtime_hours", type=float, default=None, help="Stop after this many wall-clock hours.")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--dpi", type=int, default=160)
    p.add_argument("--home_lw", type=float, default=2.45, help="Home line width")
    p.add_argument("--adapted_lw", type=float, default=1.35, help="Adapted line width")
    p.add_argument("--xlim_min", type=float, default=None, help="Plot x min")
    p.add_argument("--xlim_max", type=float, default=None, help="Plot x max")

    # The 2x3 comparison grid preserves existing single-sample and empirical
    # analysis behaviour. The first three indices use --grid_top_data and the
    # last three use --grid_bottom_data, preserving the exact --idx_list order.
    p.add_argument("--figure_mode", "--figure-mode", dest="figure_mode", type=str, default="single", choices=["single", "grid2x3"])
    p.add_argument("--standardised_plot", "--standardised-plot", dest="standardised_plot", action="store_true", help="Use/document the standard publication layout for the 2x3 grid.")
    p.add_argument("--grid_top_data", "--grid-top-data", dest="grid_top_data", type=str, default=None, help="H5 dataset for grid top row (first three indices).")
    p.add_argument("--grid_bottom_data", "--grid-bottom-data", dest="grid_bottom_data", type=str, default=None, help="H5 dataset for grid bottom row (last three indices).")
    p.add_argument("--grid_title", "--grid-title", dest="grid_title", type=str, default=None)
    p.add_argument("--grid_outname", "--grid-outname", dest="grid_outname", type=str, default=None)
    p.add_argument("--grid_panel_labels", "--grid-panel-labels", dest="grid_panel_labels", type=str, default=None)
    p.add_argument("--grid_row_labels", "--grid-row-labels", dest="grid_row_labels", type=str, default=None)
    p.add_argument("--grid_width", "--grid-width", dest="grid_width", type=float, default=None)
    p.add_argument("--grid_height", "--grid-height", dest="grid_height", type=float, default=None)
    p.add_argument("--grid_left", "--grid-left", dest="grid_left", type=float, default=None)
    p.add_argument("--grid_right", "--grid-right", dest="grid_right", type=float, default=None)
    p.add_argument("--grid_top", "--grid-top", dest="grid_top", type=float, default=None)
    p.add_argument("--grid_bottom", "--grid-bottom", dest="grid_bottom", type=float, default=None)
    p.add_argument("--grid_wspace", "--grid-wspace", dest="grid_wspace", type=float, default=None)
    p.add_argument("--grid_hspace", "--grid-hspace", dest="grid_hspace", type=float, default=None)
    p.add_argument("--grid_title_y", "--grid-title-y", dest="grid_title_y", type=float, default=None)
    p.add_argument("--grid_legend_bbox_y", "--grid-legend-bbox-y", dest="grid_legend_bbox_y", type=float, default=None)
    p.add_argument("--grid_panel_title_band_ratio", "--grid-panel-title-band-ratio", dest="grid_panel_title_band_ratio", type=float, default=None)
    p.add_argument("--grid_panel_title_text_y", "--grid-panel-title-text-y", dest="grid_panel_title_text_y", type=float, default=None)
    p.add_argument("--grid_title_fontsize", "--grid-title-fontsize", dest="grid_title_fontsize", type=float, default=None)
    p.add_argument("--grid_panel_title_fontsize", "--grid-panel-title-fontsize", dest="grid_panel_title_fontsize", type=float, default=None)
    p.add_argument("--grid_axis_label_fontsize", "--grid-axis-label-fontsize", dest="grid_axis_label_fontsize", type=float, default=None)
    p.add_argument("--grid_legend_fontsize", "--grid-legend-fontsize", dest="grid_legend_fontsize", type=float, default=None)
    p.add_argument("--grid_panel_label_fontsize", "--grid-panel-label-fontsize", dest="grid_panel_label_fontsize", type=float, default=None)
    p.add_argument("--grid_row_label_fontsize", "--grid-row-label-fontsize", dest="grid_row_label_fontsize", type=float, default=None)
    p.add_argument("--grid_row_label_x", "--grid-row-label-x", dest="grid_row_label_x", type=float, default=None)
    p.add_argument("--grid_share_x", "--grid-share-x", dest="grid_share_x", action="store_true", help="Share x axis by column in the 2x3 grid.")
    p.add_argument("--no_grid_share_x", "--no-grid-share-x", dest="grid_share_x", action="store_false", help="Keep numerical x ticks on both rows.")
    p.set_defaults(grid_share_x=False)
    p.add_argument("--grid_uncertainty_band", "--grid-uncertainty-band", dest="grid_uncertainty_band", action="store_true", help="Show both model uncertainty bands in the 2x3 grid.")
    p.add_argument("--no_grid_uncertainty_band", "--no-grid-uncertainty-band", dest="grid_uncertainty_band", action="store_false", help="Hide model uncertainty bands in the 2x3 grid.")
    p.set_defaults(grid_uncertainty_band=True)

    p.add_argument("--quiet", action="store_true", help="Only show errors")
    p.add_argument("--verbose", action="store_true", help="Show extra logs")
    p.add_argument("--no_tqdm", "--no-tqdm", dest="no_tqdm", action="store_true", help="Disable tqdm")

    p.add_argument("--no_trend_plots", "--no-trend-plots", dest="no_trend_plots", action="store_true", help="Skip trend plots from the metrics CSV.")
    p.add_argument("--trend_method", "--trend-method", dest="trend_method", type=str, default="binned_median", choices=["none", "binned_median", "lowess", "both"], help="Trend plotting method.")
    p.add_argument("--trend_x", "--trend-x", dest="trend_x", type=str, default="total_mass", choices=["total_mass", "mass_ratio", "chirp_mass", "inj_snr", "m1", "m2"], help="CSV column for the trend x-axis.")
    p.add_argument("--trend_metric", "--trend-metric", dest="trend_metric", type=str, default="match", choices=["match", "mae"], help="Metric to plot on the trend y-axis.")
    p.add_argument("--trend_series", "--trend-series", dest="trend_series", type=str, default="domain", choices=["domain", "role"], help="Plot low/high model columns or home/adapted columns.")
    p.add_argument("--trend_bin_min", "--trend-bin-min", "--bin_min", "--bin-min", dest="trend_bin_min", type=int, default=2, help="Minimum number of bins for binned median sweep.")
    p.add_argument("--trend_bin_max", "--trend-bin-max", "--bin_max", "--bin-max", dest="trend_bin_max", type=int, default=20, help="Maximum number of bins for binned median sweep.")
    p.add_argument("--trend_bins", "--trend-bins", dest="trend_bins", type=int, default=None, help="Make one binned median trend plot with this number of bins instead of sweeping.")
    p.add_argument("--trend_min_bin_count", "--trend-min-bin-count", dest="trend_min_bin_count", type=int, default=4, help="Minimum points required in a bin before plotting its median.")
    p.add_argument("--trend_min_nonempty_frac", "--trend-min-nonempty-frac", dest="trend_min_nonempty_frac", type=float, default=0.75, help="Fraction of bins that must survive for automatic bin selection.")
    p.add_argument("--trend_rolling_window", "--trend-rolling-window", dest="trend_rolling_window", type=int, default=1, help="Rolling median window applied over binned medians. Use 1 for no extra smoothing.")
    p.add_argument("--trend_q_lo", "--trend-q-lo", dest="trend_q_lo", type=float, default=0.25, help="Lower quantile for binned trend band.")
    p.add_argument("--trend_q_hi", "--trend-q-hi", dest="trend_q_hi", type=float, default=0.75, help="Upper quantile for binned trend band.")
    p.add_argument("--trend_band", "--trend-band", dest="trend_band", action="store_true", help="Draw quantile bands around binned medians.")
    p.add_argument("--trend_band_alpha", "--trend-band-alpha", dest="trend_band_alpha", type=float, default=0.12)
    p.add_argument("--no_trend_scatter", "--no-trend-scatter", dest="trend_show_scatter", action="store_false", help="Hide raw scatter points on trend plots.")
    p.set_defaults(trend_show_scatter=True)
    p.add_argument("--trend_scatter_size", "--trend-scatter-size", dest="trend_scatter_size", type=float, default=12.0)
    p.add_argument("--trend_scatter_alpha", "--trend-scatter-alpha", dest="trend_scatter_alpha", type=float, default=0.35)
    p.add_argument("--trend_linewidth", "--trend-linewidth", dest="trend_linewidth", type=float, default=2.0)
    p.add_argument("--lowess_frac", "--lowess-frac", dest="lowess_frac", type=float, default=0.35, help="LOWESS smoothing fraction when LOWESS is requested.")

    p.add_argument(
        "--empirical_domain_analysis",
        "--empirical-domain-analysis",
        dest="empirical_domain_analysis",
        action="store_true",
        help="Generate Figure 10(a) and 10(b) empirical domain plots from the metrics CSV.",
    )
    p.add_argument("--empirical_mass_min", "--empirical-mass-min", dest="empirical_mass_min", type=float, default=10.0)
    p.add_argument("--empirical_mass_max", "--empirical-mass-max", dest="empirical_mass_max", type=float, default=90.0)
    p.add_argument("--empirical_mass_bin_width", "--empirical-mass-bin-width", dest="empirical_mass_bin_width", type=float, default=5.0)
    p.add_argument("--empirical_low_max", "--empirical-low-max", dest="empirical_low_max", type=float, default=40.0)
    p.add_argument("--empirical_high_min", "--empirical-high-min", dest="empirical_high_min", type=float, default=60.0)
    p.add_argument("--empirical_min_cell_count", "--empirical-min-cell-count", dest="empirical_min_cell_count", type=int, default=10)
    p.add_argument(
        "--empirical_snr_bins",
        "--empirical-snr-bins",
        dest="empirical_snr_bins",
        type=str,
        default="5,10,15,20,25,30",
        help="Comma-separated injected-SNR bin edges for Figure 10(b).",
    )
    p.add_argument("--empirical_min_snr_count", "--empirical-min-snr-count", dest="empirical_min_snr_count", type=int, default=2)
    p.add_argument("--empirical_std_scale", "--empirical-std-scale", dest="empirical_std_scale", type=float, default=1.0)
    p.add_argument(
        "--empirical_color_limit",
        "--empirical-color-limit",
        dest="empirical_color_limit",
        type=float,
        default=None,
        help="Symmetric absolute colour limit for Figure 10(a). Default uses the largest plotted cell mean.",
    )
    p.add_argument(
        "--empirical_snr_ylim",
        "--empirical-snr-ylim",
        dest="empirical_snr_ylim",
        type=float,
        default=None,
        help="Symmetric absolute y-axis limit for Figure 10(b). Default uses all means plus/minus one standard deviation.",
    )
    return p


def main():
    args = build_parser().parse_args()

    for name in [
        "data",
        "home_ckpt",
        "adapted_ckpt",
        "outdir",
        "home_meta_stats",
        "adapted_meta_stats",
        "plot_from_csv",
        "grid_top_data",
        "grid_bottom_data",
    ]:
        value = getattr(args, name, None)
        if value is not None:
            setattr(args, name, _resolve_path(value))

    if bool(args.no_uncertainty_band):
        args.uncertainty = "none"

    args = _resolve_grid_defaults(args)

    if args.trend_bins is not None:
        args.trend_bin_min = int(args.trend_bins)
        args.trend_bin_max = int(args.trend_bins)

    if args.plot_from_csv is not None:
        csv_path = str(Path(args.plot_from_csv).resolve())
        if args.outdir is None:
            outdir = str(Path(csv_path).parent.resolve())
        else:
            outdir = str(Path(args.outdir).resolve())
        _ensure_dir(outdir)

        run_status_path = os.path.join(outdir, "compare_recons_csv_plot_status.json")
        trend_outputs = _make_trend_plots_from_csv(csv_path, outdir, args)
        empirical_outputs = _make_empirical_domain_plots_from_csv(csv_path, outdir, args)
        status = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "mode": "plot_from_csv",
            "csv_path": csv_path,
            "outdir": outdir,
            "trend_method": str(args.trend_method),
            "trend_x": str(args.trend_x),
            "trend_metric": str(args.trend_metric),
            "trend_series": str(args.trend_series),
            "trend_bin_min": int(args.trend_bin_min),
            "trend_bin_max": int(args.trend_bin_max),
            "trend_rolling_window": int(args.trend_rolling_window),
            "trend_outputs": trend_outputs,
            "empirical_domain_analysis": bool(args.empirical_domain_analysis),
            "empirical_outputs": empirical_outputs,
        }
        with open(run_status_path, "w") as f:
            json.dump(status, f, indent=2)
        _log(args, "[done] CSV-only plotting mode")
        _log(args, "[out] trend outputs: %s" % os.path.join(outdir, "trend_plots"))
        if empirical_outputs:
            _log(args, "[out] empirical outputs: %s" % outdir)
        _log(args, "[out] run_status: %s" % run_status_path)
        return

    required_names = ["home_ckpt", "adapted_ckpt", "outdir"]
    if str(args.figure_mode).lower().strip() == "grid2x3":
        required_names += ["grid_top_data", "grid_bottom_data"]
    else:
        required_names += ["data"]
    missing_required = [name for name in required_names if getattr(args, name, None) is None]
    if missing_required:
        raise ValueError(
            "Missing required arguments for inference mode: %s. "
            "Use --plot_from_csv to make trend plots from an existing CSV without H5/model args."
            % ", ".join(missing_required)
        )

    # Keep --data as the default source. In grid2x3 mode, the first row uses
    # --grid_top_data so downstream configuration bookkeeping remains unchanged.
    if str(args.figure_mode).lower().strip() == "grid2x3":
        args.data = str(args.grid_top_data)

    outdir = str(Path(args.outdir).resolve())
    plots_dir = os.path.join(outdir, "plots")
    _ensure_dir(outdir)
    _ensure_dir(plots_dir)
    csv_path = os.path.join(outdir, "compare_recons_metrics.csv")
    run_cfg_path = os.path.join(outdir, "compare_recons_run_config.json")
    run_status_path = os.path.join(outdir, "compare_recons_run_status.json")

    run_start_wall = time.time()
    max_samples = None if args.max_samples is None else max(0, int(args.max_samples))
    max_runtime_sec = None
    if args.max_runtime_hours is not None:
        max_runtime_sec = max(0.0, float(args.max_runtime_hours)) * 3600.0

    idx_list_text = "" if args.idx_list is None else str(args.idx_list).strip()
    requested_all = bool(args.all) or idx_list_text.lower() == "all"
    if requested_all:
        with h5py.File(args.data, "r") as h5_tmp:
            n_total_tmp = int(h5_tmp["noisy"].shape[0])
        idxs = list(range(n_total_tmp))
    elif idx_list_text != "":
        idxs = _parse_idx_list(args.idx_list)
    else:
        if args.idx is None:
            raise ValueError("Pass --idx, --idx_list, --idx_list all, or --all")
        idxs = [int(args.idx)]

    if str(args.figure_mode).lower().strip() == "grid2x3":
        if requested_all:
            raise ValueError("grid2x3 requires an explicit six-index --idx_list; --all is not supported.")
        if len(idxs) != 6:
            raise ValueError("grid2x3 requires exactly 6 indices in row-major order; got %d." % len(idxs))
        if bool(args.resume):
            raise ValueError("Do not use --resume with grid2x3; all six records are required to build the grid.")

    requested_count = int(len(idxs))
    done = _read_done(csv_path) if args.resume else set()
    idxs = [int(i) for i in idxs if int(i) not in done]
    skipped_resume = int(requested_count - len(idxs))

    set_seed(int(args.seed))
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    amp_enabled = bool(args.amp and device.type == "cuda")

    _log(args, "[model] loading home")
    home_rt = load_runtime(
        args.home_ckpt,
        device,
        meta_stats_override=args.home_meta_stats,
        label=args.home_label,
        model_domain=args.home_model_domain,
    )
    _log(args, "[model] home domain: %s" % home_rt.model_domain, verbose_only=True)
    _log(args, "[model] loading adapted")
    adapted_rt = load_runtime(
        args.adapted_ckpt,
        device,
        meta_stats_override=args.adapted_meta_stats,
        label=args.adapted_label,
        model_domain=args.adapted_model_domain,
    )
    _log(args, "[model] adapted domain: %s" % adapted_rt.model_domain, verbose_only=True)

    run_cfg = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "data": str(Path(args.data).resolve()),
        "home_ckpt": str(Path(args.home_ckpt).resolve()),
        "adapted_ckpt": str(Path(args.adapted_ckpt).resolve()),
        "home_label": str(args.home_label),
        "home_model_domain": str(home_rt.model_domain),
        "adapted_label": str(args.adapted_label),
        "adapted_model_domain": str(adapted_rt.model_domain),
        "idxs": [int(i) for i in idxs],
        "outdir": outdir,
        "steps": int(args.steps),
        "t0": int(args.t0),
        "schedule": str(args.schedule),
        "init": str(args.init),
        "n_avg": int(args.n_avg),
        "uncertainty": str(args.uncertainty),
        "no_uncertainty_band": bool(args.no_uncertainty_band),
        "plot_clean_td": str(args.plot_clean_td),
        "match_psd": str(args.match_psd),
        "amp": bool(amp_enabled),
        "seed": int(args.seed),
        "home_lw": float(args.home_lw),
        "adapted_lw": float(args.adapted_lw),
        "xlim_min": None if args.xlim_min is None else float(args.xlim_min),
        "xlim_max": None if args.xlim_max is None else float(args.xlim_max),
        "figure_mode": str(args.figure_mode),
        "standardised_plot": bool(args.standardised_plot),
        "grid_top_data": None if args.grid_top_data is None else str(Path(args.grid_top_data).resolve()),
        "grid_bottom_data": None if args.grid_bottom_data is None else str(Path(args.grid_bottom_data).resolve()),
        "grid_title": str(args.grid_title),
        "grid_outname": str(args.grid_outname),
        "grid_panel_labels": str(args.grid_panel_labels),
        "grid_row_labels": str(args.grid_row_labels),
        "grid_share_x": bool(args.grid_share_x),
        "grid_uncertainty_band": bool(args.grid_uncertainty_band),
        "grid_width": float(args.grid_width),
        "grid_height": float(args.grid_height),
        "grid_top": float(args.grid_top),
        "grid_bottom": float(args.grid_bottom),
        "grid_left": float(args.grid_left),
        "grid_right": float(args.grid_right),
        "grid_wspace": float(args.grid_wspace),
        "grid_hspace": float(args.grid_hspace),
        "grid_title_y": float(args.grid_title_y),
        "grid_legend_bbox_y": float(args.grid_legend_bbox_y),
        "grid_panel_title_band_ratio": float(args.grid_panel_title_band_ratio),
        "grid_panel_title_text_y": float(args.grid_panel_title_text_y),
        "requested_count": int(requested_count),
        "skipped_resume": int(skipped_resume),
        "max_samples": None if max_samples is None else int(max_samples),
        "max_runtime_hours": None if args.max_runtime_hours is None else float(args.max_runtime_hours),
        "trend_method": str(args.trend_method),
        "trend_x": str(args.trend_x),
        "trend_metric": str(args.trend_metric),
        "trend_series": str(args.trend_series),
        "trend_bin_min": int(args.trend_bin_min),
        "trend_bin_max": int(args.trend_bin_max),
        "trend_rolling_window": int(args.trend_rolling_window),
    }
    with open(run_cfg_path, "w") as f:
        json.dump(run_cfg, f, indent=2)

    if len(idxs) == 0:
        _log(args, "[done] nothing to do")
        trend_outputs = _make_trend_plots_from_csv(csv_path, outdir, args)
        empirical_outputs = _make_empirical_domain_plots_from_csv(csv_path, outdir, args)
        status = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "stop_reason": "nothing_to_do",
            "requested_count": int(requested_count),
            "skipped_resume": int(skipped_resume),
            "pending_after_resume": 0,
            "processed_this_run": 0,
            "elapsed_sec": float(time.time() - run_start_wall),
            "csv_path": csv_path,
            "trend_outputs": trend_outputs,
            "empirical_outputs": empirical_outputs,
        }
        with open(run_status_path, "w") as f:
            json.dump(status, f, indent=2)
        _log(args, "[out] %s" % plots_dir)
        _log(args, "[out] run_status: %s" % run_status_path)
        return

    have_pycbc = _pycbc_available()
    if not have_pycbc:
        _log(args, "[warn] PyCBC unavailable; using correlation match")

    processed_this_run = 0
    stop_reason = "completed"
    grid_records = []

    if str(args.figure_mode).lower().strip() == "grid2x3":
        source_plan = [str(args.grid_top_data)] * 3 + [str(args.grid_bottom_data)] * 3
    else:
        source_plan = [str(args.data)] * len(idxs)

    planned = list(zip([int(i) for i in idxs], source_plan))
    _log(args, "[data] opening H5 source(s)")
    iterator = _iter_progress(planned, total=len(planned), desc="compare_recons", args=args)

    for position, (idx, data_path) in enumerate(iterator):
        with h5py.File(data_path, "r") as h5:
            n_total = int(h5["noisy"].shape[0])
            if not (0 <= int(idx) < n_total):
                raise IndexError("idx %d is out of range for %s (n=%d)" % (int(idx), data_path, n_total))
            elapsed = time.time() - run_start_wall
            if max_samples is not None and processed_this_run >= int(max_samples):
                stop_reason = "max_samples"
                break
            if max_runtime_sec is not None and elapsed >= float(max_runtime_sec):
                stop_reason = "max_runtime_hours"
                break

            t0_wall = time.time()
            sample = _load_common_sample(h5, idx, home_rt.preproc, args)

            home = run_model_on_sample(sample, h5, idx, home_rt, device, amp_enabled, args)
            adapted = run_model_on_sample(sample, h5, idx, adapted_rt, device, amp_enabled, args)

            outp = os.path.join(plots_dir, "idx_%d_compare.png" % int(idx))
            _plot_compare(outp, sample, home, adapted, args)

            if str(args.figure_mode).lower().strip() == "grid2x3":
                grid_records.append({
                    "idx": int(idx),
                    "data_path": str(data_path),
                    "sample": sample,
                    "home": home,
                    "adapted": adapted,
                })

            results_by_domain = {
                str(home.get("model_domain", "unknown")).lower(): home,
                str(adapted.get("model_domain", "unknown")).lower(): adapted,
            }
            high_r = results_by_domain.get("high", {})
            low_r = results_by_domain.get("low", {})

            row = {
                "idx": int(idx),
                "m1": float(sample["m1"]),
                "m2": float(sample["m2"]),
                "total_mass": float(sample["m1"] + sample["m2"]),
                "mass_ratio": float(_mass_ratio_q(sample["m1"], sample["m2"])),
                "chirp_mass": float(sample["chirp_mass"]),
                "inj_snr": float(sample["inj_snr"]),
                "home_label": str(args.home_label),
                "home_model_domain": str(home.get("model_domain", "unknown")),
                "adapted_label": str(args.adapted_label),
                "adapted_model_domain": str(adapted.get("model_domain", "unknown")),
                "home_match": float(home["match"]),
                "adapted_match": float(adapted["match"]),
                "high_model_match": float(high_r.get("match", float("nan"))),
                "low_model_match": float(low_r.get("match", float("nan"))),
                "home_mae": float(home["mae"]),
                "adapted_mae": float(adapted["mae"]),
                "high_model_mae": float(high_r.get("mae", float("nan"))),
                "low_model_mae": float(low_r.get("mae", float("nan"))),
                "uncertainty": str(home["unc_mode"]),
                "plot_clean_td": str(args.plot_clean_td),
            }
            _write_csv_row(csv_path, row)

            msg = (
                "[progress] idx=%d done in %.2fs | high_match=%s low_match=%s -> %s"
                % (
                    int(idx),
                    time.time() - t0_wall,
                    _match_text(high_r.get("match", float("nan"))),
                    _match_text(low_r.get("match", float("nan"))),
                    outp,
                )
            )
            _log(args, msg, verbose_only=True)

            processed_this_run += 1
            elapsed = time.time() - run_start_wall
            if max_samples is not None and processed_this_run >= int(max_samples):
                stop_reason = "max_samples"
                break
            if max_runtime_sec is not None and elapsed >= float(max_runtime_sec):
                stop_reason = "max_runtime_hours"
                break

    grid_output = None
    if str(args.figure_mode).lower().strip() == "grid2x3":
        if len(grid_records) != 6:
            raise RuntimeError("grid2x3 completed with %d/6 records; cannot render final grid." % len(grid_records))
        grid_output = os.path.join(plots_dir, str(args.grid_outname))
        _plot_grid2x3(grid_output, grid_records, args)
        _log(args, "[grid] saved %s" % grid_output)

    trend_outputs = _make_trend_plots_from_csv(csv_path, outdir, args)
    empirical_outputs = _make_empirical_domain_plots_from_csv(csv_path, outdir, args)
    status = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "stop_reason": str(stop_reason),
        "requested_count": int(requested_count),
        "skipped_resume": int(skipped_resume),
        "pending_after_resume": int(len(idxs)),
        "processed_this_run": int(processed_this_run),
        "remaining_after_this_run": int(max(0, len(idxs) - processed_this_run)),
        "elapsed_sec": float(time.time() - run_start_wall),
        "max_samples": None if max_samples is None else int(max_samples),
        "max_runtime_hours": None if args.max_runtime_hours is None else float(args.max_runtime_hours),
        "csv_path": csv_path,
        "plots_dir": plots_dir,
        "grid_output": grid_output,
        "trend_outputs": trend_outputs,
        "empirical_outputs": empirical_outputs,
    }
    with open(run_status_path, "w") as f:
        json.dump(status, f, indent=2)

    _log(args, "[done] plots: %s" % plots_dir)
    if grid_output is not None:
        _log(args, "[out] grid: %s" % grid_output)
    _log(args, "[out] metrics_csv: %s" % csv_path)
    _log(args, "[out] run_config: %s" % run_cfg_path)
    _log(args, "[out] run_status: %s" % run_status_path)


if __name__ == "__main__":
    main()



