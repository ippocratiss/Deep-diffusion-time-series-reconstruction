#!/usr/bin/env python3
from __future__ import annotations

# -----------------------------------------------------------------------------
# PyCBC Inference and diffusion benchmarking
# -----------------------------------------------------------------------------
# Compare diffusion reconstruction with PyCBC Inference parameter estimation.
# PyCBC Inference provides the matched-filter-based parameter-estimation route.
# Posterior parameter estimates and uncertainties are converted back into
# waveforms for direct plotting and reconstruction metrics.
# The default visual benchmark plots the clean waveform against the waveform
# reconstructed from the PyCBC Inference posterior.
# Diffusion inference is optional and can be enabled for direct comparisons.
# By default the script runs the PyCBC Inference benchmark without diffusion.
# Per-case outputs include waveform arrays, PyCBC configuration and frame files,
# posterior summaries, subprocess logs, and the matched-filter comparison figure.

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from typing import List, Optional, Sequence, Tuple

import h5py
import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from tqdm import tqdm
except Exception:
    tqdm = None

try:
    from torch.amp import autocast as amp_autocast
    _NEW_AMP = True
except Exception:
    from torch.cuda.amp import autocast as amp_autocast
    _NEW_AMP = False

try:
    from pycbc.detector import Detector
    from pycbc.filter import match
    from pycbc.psd import aLIGOZeroDetHighPower
    from pycbc.types import FrequencySeries, TimeSeries
    from pycbc.waveform import get_td_waveform
    PYCBC_AVAILABLE = True
except Exception:
    PYCBC_AVAILABLE = False


PROJECT_ROOT = "/mnt/c/Users/charl/PycharmProjects/Diffusion_Models_for_Gravitational_Waveform_Reconstruction"
DEFAULT_OUTDIR = os.path.join(PROJECT_ROOT, "figures", "benchmarking")
DEFAULT_MODEL_DIR = os.path.join(PROJECT_ROOT, "src", "core")


# -----------------------------------------------------------------------------
# General utilities
# -----------------------------------------------------------------------------
def ensure_dir(path: str) -> None:
    if path:
        os.makedirs(path, exist_ok=True)


def save_json(obj: dict, path: str) -> None:
    ensure_dir(os.path.dirname(os.path.abspath(path)))
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def append_csv_row(path: str, fieldnames: Sequence[str], row: dict) -> None:
    ensure_dir(os.path.dirname(os.path.abspath(path)))
    exists = os.path.exists(path)
    clean = {k: row.get(k, "") for k in fieldnames}
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        if not exists:
            w.writeheader()
        w.writerow(clean)


def parse_idx_list(s: Optional[str]) -> Optional[List[int]]:
    if s is None:
        return None
    s = str(s).strip()
    if s == "":
        return None
    out = []
    for part in s.split(","):
        part = part.strip()
        if part:
            out.append(int(part))
    return out


def parse_list(s: Optional[str]) -> List[str]:
    if s is None:
        return []
    return [p.strip() for p in str(s).split(",") if p.strip()]


def safe_item(x, default=np.nan) -> float:
    try:
        return float(np.asarray(x).item())
    except Exception:
        return float(default)


def rfftfreq(n: int, fs: float) -> np.ndarray:
    return np.fft.rfftfreq(int(n), d=1.0 / float(fs))


def interp_psd_to_length(P: np.ndarray, L_tgt: int, fs: float) -> np.ndarray:
    P = np.asarray(P, dtype=np.float64).reshape(-1)
    K_tgt = int(L_tgt) // 2 + 1
    if P.size == K_tgt:
        return P
    L_src = (P.size - 1) * 2
    f_src = rfftfreq(L_src, fs)
    f_tgt = rfftfreq(L_tgt, fs)
    return np.interp(f_tgt, f_src, P, left=P[0], right=P[-1]).astype(np.float64)


def chirp_mass_from_masses(m1: float, m2: float) -> float:
    if not (np.isfinite(m1) and np.isfinite(m2)):
        return float("nan")
    mt = float(m1 + m2)
    if mt <= 0.0:
        return float("nan")
    return float((m1 * m2) ** (3.0 / 5.0) / (mt ** (1.0 / 5.0)))


def q_from_masses(m1: float, m2: float) -> float:
    if not (np.isfinite(m1) and np.isfinite(m2)) or min(m1, m2) <= 0.0:
        return float("nan")
    return float(min(m1, m2) / max(m1, m2))


def fit_scale(pred: np.ndarray, target: np.ndarray) -> float:
    pred = np.asarray(pred, dtype=np.float64).reshape(-1)
    target = np.asarray(target, dtype=np.float64).reshape(-1)
    L = min(pred.size, target.size)
    if L < 8:
        return float("nan")
    p = pred[:L]
    t = target[:L]
    den = float(np.dot(p, p))
    if den <= 0.0 or not np.isfinite(den):
        return float("nan")
    return float(np.dot(t, p) / den)


def maybe_iter(iterable, total=None, desc=None, disable=False):
    if tqdm is not None and not disable:
        return tqdm(iterable, total=total, desc=desc, dynamic_ncols=True)
    return iterable


def set_seed(seed: int = 1234) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def require_pycbc() -> None:
    if not PYCBC_AVAILABLE:
        raise RuntimeError("PyCBC is required. Run this script in WSL where pycbc is installed.")


def get_modes(args) -> List[str]:
    modes = parse_list(getattr(args, "modes", ""))
    if not modes:
        modes = ["visual_plot"]
    return [str(m).lower().strip() for m in modes if str(m).strip()]


def mode_enabled(args, name: str) -> bool:
    modes = get_modes(args)
    return str(name).lower().strip() in modes or "all" in modes


# -----------------------------------------------------------------------------
# HDF5 data access
# -----------------------------------------------------------------------------
def first_existing_key(h5: h5py.File, candidates: Sequence[str]) -> Optional[str]:
    keys = set(list(h5.keys()))
    lower = {k.lower(): k for k in keys}
    for c in candidates:
        if c in keys:
            return c
        lc = str(c).lower()
        if lc in lower:
            return lower[lc]
    return None


def read_1d(h5: h5py.File, key: str, idx: int, dtype=np.float64) -> Optional[np.ndarray]:
    if key not in h5:
        return None
    try:
        return np.asarray(h5[key][idx], dtype=dtype).reshape(-1)
    except Exception:
        return None


def read_scalar(h5: h5py.File, idx: int, keys: Sequence[str], default=np.nan) -> float:
    for key in keys:
        if key in h5:
            try:
                return safe_item(h5[key][idx], default=default)
            except Exception:
                pass
    return float(default)


def load_mask_or_lengths(h5: h5py.File, idx: int, L: int, pad_side: str = "left") -> np.ndarray:
    if "mask" in h5:
        try:
            m = np.asarray(h5["mask"][idx], dtype=np.float32).reshape(-1)
            if m.size == L:
                return m
        except Exception:
            pass

    if "lengths" in h5:
        try:
            ln = int(np.asarray(h5["lengths"][idx]).item())
            ln = max(0, min(L, ln))
            m = np.zeros(L, dtype=np.float32)
            if ln > 0:
                if pad_side == "left":
                    m[L - ln:] = 1.0
                else:
                    m[:ln] = 1.0
            return m
        except Exception:
            pass

    return np.ones(L, dtype=np.float32)


def mask_to_slice(mask: np.ndarray) -> slice:
    mask = np.asarray(mask, dtype=np.float32).reshape(-1)
    idxs = np.where(mask > 0.5)[0]
    if idxs.size == 0:
        return slice(0, mask.size)
    return slice(int(idxs[0]), int(idxs[-1]) + 1)


def build_aligo_psd_np(L: int, fs: float, f_low: float) -> np.ndarray:
    require_pycbc()
    df = float(fs) / float(L)
    psd = aLIGOZeroDetHighPower(int(L) // 2 + 1, df, float(f_low))
    P = np.asarray(psd, dtype=np.float64).reshape(-1)
    bad = (~np.isfinite(P)) | (P <= 0.0)
    if np.any(bad):
        good = ~bad
        fill = float(np.nanmax(P[good])) if np.any(good) else 1.0
        P[bad] = fill
    return np.maximum(P, 1e-30)


def read_psd(h5: h5py.File, idx: int, L: int, fs: float, f_low: float, mode: str) -> np.ndarray:
    mode = str(mode).lower().strip()
    if mode == "aligo":
        return build_aligo_psd_np(L, fs, f_low)

    key = first_existing_key(h5, ["psd_model", "psd", "full_psd", "psd_onesided", "psd_one_sided"])
    if key is not None:
        try:
            arr = np.asarray(h5[key][idx], dtype=np.float64).reshape(-1)
            return interp_psd_to_length(arr, L, fs)
        except Exception:
            pass

    return build_aligo_psd_np(L, fs, f_low)


def read_raw_sample(h5: h5py.File, idx: int, args) -> dict:
    noisy_key = first_existing_key(h5, ["noisy", "noisy_signal", "measurement"])
    clean_key = first_existing_key(h5, ["signal", "clean", "waveform"])
    noise_key = first_existing_key(h5, ["noise"])
    times_key = first_existing_key(h5, ["times", "time", "time_rel"])

    if noisy_key is None:
        raise KeyError("H5 is missing a noisy/measurement dataset")
    if clean_key is None:
        raise KeyError("H5 is missing a signal/clean dataset")

    noisy = read_1d(h5, noisy_key, idx)
    clean = read_1d(h5, clean_key, idx)
    noise = read_1d(h5, noise_key, idx) if noise_key else None
    times = read_1d(h5, times_key, idx) if times_key else None

    if noisy is None or clean is None:
        raise RuntimeError("Failed reading sample idx %d" % int(idx))

    L = min(noisy.size, clean.size)
    noisy = noisy[:L]
    clean = clean[:L]
    if noise is not None:
        noise = noise[:L]

    fs = float(args.sampling_rate) if args.sampling_rate is not None else float(h5.attrs.get("sampling_rate", 4096.0))
    f_low_attr = float(h5.attrs.get("f_lower", 20.0))
    if args.f_low is not None:
        f_low = float(args.f_low)
    elif "psd_f_lower" in h5:
        f_low = safe_item(h5["psd_f_lower"][idx], default=f_low_attr)
    else:
        f_low = f_low_attr

    if times is None or times.size != L:
        times = (np.arange(L, dtype=np.float64) - L // 2) / fs
    else:
        times = times[:L]

    mask = load_mask_or_lengths(h5, idx, L, pad_side="left")
    sl = mask_to_slice(mask)

    noisy_sl = noisy[sl]
    clean_sl = clean[sl]
    noise_sl = noise[sl] if noise is not None else None
    times_sl = times[sl]

    P = read_psd(h5, idx, L, fs, f_low, args.psd_mode)
    P_sl = interp_psd_to_length(P, noisy_sl.size, fs)

    m1 = read_scalar(h5, idx, ["mass1", "m1", "label_m1"], default=np.nan)
    m2 = read_scalar(h5, idx, ["mass2", "m2", "label_m2"], default=np.nan)
    if np.isfinite(m1) and np.isfinite(m2):
        hi = max(m1, m2)
        lo = min(m1, m2)
        m1 = hi
        m2 = lo

    q = read_scalar(h5, idx, ["q"], default=q_from_masses(m1, m2))
    chirp_mass = read_scalar(h5, idx, ["chirp_mass", "mchirp"], default=chirp_mass_from_masses(m1, m2))
    inj_snr = read_scalar(h5, idx, ["snr", "inj_snr", "target_snr"], default=np.nan)

    return {
        "idx": int(idx),
        "slice": sl,
        "clean_td": np.asarray(clean_sl, dtype=np.float64),
        "noisy_td": np.asarray(noisy_sl, dtype=np.float64),
        "noise_td": None if noise_sl is None else np.asarray(noise_sl, dtype=np.float64),
        "times_sl": np.asarray(times_sl, dtype=np.float64),
        "P_sl": np.asarray(P_sl, dtype=np.float64),
        "fs": float(fs),
        "f_low": float(f_low),
        "m1": float(m1),
        "m2": float(m2),
        "q": float(q),
        "chirp_mass": float(chirp_mass),
        "inj_snr": float(inj_snr),
    }


# -----------------------------------------------------------------------------
# Whitening and inverse whitening
# -----------------------------------------------------------------------------
def whiten_with_psd_safe(y, P, fs: float, f_low: float, scale: str = "none"):
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    L = int(y.shape[0])
    P = np.asarray(P, dtype=np.float64).reshape(-1)
    if P.shape[-1] != (L // 2 + 1):
        raise ValueError("PSD length mismatch in whiten")

    freqs = rfftfreq(L, fs)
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

    return np.fft.irfft(Yw, n=L), dict(
        df=float(df),
        psd_min=float(np.nanmin(P)),
        psd_max=float(np.nanmax(P)),
        frac_psd_bad=float(np.mean(bad)),
        frac_bins_killed=float(np.mean(kill)),
    )


def unwhiten_with_psd_safe(y_w, P, fs: float, f_low: float, scale: str = "none"):
    y_w = np.asarray(y_w, dtype=np.float64).reshape(-1)
    L = int(y_w.shape[0])
    P = np.asarray(P, dtype=np.float64).reshape(-1)
    if P.shape[-1] != (L // 2 + 1):
        raise ValueError("PSD length mismatch in unwhiten")

    freqs = rfftfreq(L, fs)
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


def kill_mask_from_psd(P, L, fs, f_low):
    P = np.asarray(P, dtype=np.float64).reshape(-1)
    freqs = rfftfreq(L, fs)
    bad = (~np.isfinite(P)) | (P <= 0.0)
    low = freqs < float(f_low)
    kill = bad | low
    return freqs, bad, low, kill


def blend_recon_with_noisy_on_killed_bins(recon_td, noisy_td, P, fs, f_low):
    recon_td = np.asarray(recon_td, dtype=np.float64).reshape(-1)
    noisy_td = np.asarray(noisy_td, dtype=np.float64).reshape(-1)
    L = min(recon_td.size, noisy_td.size)
    if L < 8:
        return recon_td[:L]

    recon_td = recon_td[:L]
    noisy_td = noisy_td[:L]
    P = np.asarray(P, dtype=np.float64).reshape(-1)
    if P.size != (L // 2 + 1):
        P = interp_psd_to_length(P, L, fs)

    _, _, _, kill = kill_mask_from_psd(P, L, fs, f_low)

    Yr = np.fft.rfft(recon_td)
    Yn = np.fft.rfft(noisy_td)
    Y = np.array(Yr, copy=True)
    Y[kill] = Yn[kill]
    return np.fft.irfft(Y, n=L)


def mad_std(x: np.ndarray) -> float:
    x64 = np.asarray(x, dtype=np.float64)
    return 1.4826 * np.median(np.abs(x64 - np.median(x64))) + 1e-24


# -----------------------------------------------------------------------------
# Diffusion model loading and inference
# -----------------------------------------------------------------------------
def add_model_path(model_dir: Optional[str]) -> None:
    candidates = []
    if model_dir:
        candidates.append(model_dir)
    candidates.append(DEFAULT_MODEL_DIR)
    candidates.append(os.path.join(os.getcwd(), "src", "core"))
    candidates.append(os.getcwd())

    for cand in candidates:
        if cand and os.path.isdir(cand) and cand not in sys.path:
            sys.path.insert(0, cand)


def build_model_from_ckpt(ckpt, device):
    from model import UNet1D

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


def find_meta_stats_path(ckpt_path: str, override: Optional[str] = None) -> Optional[str]:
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


def lower_map_keys(h5: h5py.File):
    names = list(h5.keys())
    return {n.lower(): n for n in names}


def resolve_one_key(h5: h5py.File, key: str) -> str:
    if key in h5:
        return key
    ali = _FMEDIAN_ALIASES.get(key, None)
    if ali and ali in h5:
        return ali
    lw = lower_map_keys(h5)
    cand = lw.get(str(key).lower())
    if cand and cand in h5:
        return cand
    raise KeyError("Missing meta dataset '%s' after alias/case-ins resolution." % key)


def read_f_median_scalar(h5: h5py.File, idx: int, preferred_keys):
    candidates = []
    if preferred_keys:
        candidates += [str(k) for k in preferred_keys]
    candidates += ["f_median", "f_50", "f50", "median"]

    for k in candidates:
        try:
            k_res = resolve_one_key(h5, k)
            v = np.asarray(h5[k_res][idx], dtype=np.float32).reshape(-1)
            if v.size >= 1:
                return float(v[0]), k_res
        except Exception:
            pass

    return 0.0, None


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
        x_t = (
            a_bar_sqrt[t_prev].view(1, 1, 1) * x0_hat
            + one_minus_a_bar_sqrt[t_prev].view(1, 1, 1) * eps_hat
        )

        if (eta_lowt is not None) and (float(eta_lowt) > 0.0) and (t <= int(eta_tcut)):
            x_t = x_t + float(eta_lowt) * torch.randn_like(x_t)

        x0_sc = float(selfcond_ema) * x0_sc + (1.0 - float(selfcond_ema)) * x0_hat.detach()

    return x_t.view(-1).detach().cpu().numpy()


def prepare_diffusion(args):
    if bool(args.no_diffusion):
        return None
    if args.ckpt is None:
        raise ValueError("--ckpt is required unless --no_diffusion is used")

    add_model_path(args.model_dir)
    from model import CustomDiffusion

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    amp_enabled = bool(args.amp and device.type == "cuda")
    ckpt = torch.load(args.ckpt, map_location=device)
    model, args_in, meta_dim_ckpt = build_model_from_ckpt(ckpt, device)
    T = int(args_in.get("T", ckpt.get("preproc_contract", {}).get("T", 1000)))
    diffusion = CustomDiffusion(T=T, device=str(device))
    preproc = ckpt.get("preproc_contract", {}) or {}

    meta_mean = None
    meta_std = None
    stats_path = find_meta_stats_path(args.ckpt, args.meta_stats)
    meta_dim_train = int(preproc.get("meta_dim", meta_dim_ckpt))
    if meta_dim_train > 0 and stats_path and os.path.exists(stats_path):
        st = np.load(stats_path, allow_pickle=True)
        meta_mean = np.asarray(st["mean"], dtype=np.float32).reshape(-1)
        meta_std = np.asarray(st["std"], dtype=np.float32).reshape(-1)
        if meta_mean.size != meta_dim_train or meta_std.size != meta_dim_train:
            meta_mean = None
            meta_std = None

    return {
        "device": device,
        "amp_enabled": amp_enabled,
        "ckpt": ckpt,
        "model": model,
        "diffusion": diffusion,
        "args_in": args_in,
        "preproc": preproc,
        "meta_dim_train": meta_dim_train,
        "meta_mean": meta_mean,
        "meta_std": meta_std,
        "scalar_keys": list(preproc.get("meta_scalar_keys", [])),
    }


def evaluate_diffusion_one(h5: h5py.File, idx: int, ctx: Optional[dict], args) -> Optional[dict]:
    if ctx is None:
        return None

    t0_wall = time.perf_counter()
    set_seed(int(args.seed) + int(idx))

    raw = read_raw_sample(h5, idx, args)
    noisy_sl = raw["noisy_td"]
    clean_sl = raw["clean_td"]
    noise_sl = raw["noise_td"]
    times_sl = raw["times_sl"]
    P_sl = raw["P_sl"]
    fs = raw["fs"]
    f_low = raw["f_low"]

    preproc = ctx["preproc"]
    args_in = ctx["args_in"]
    model = ctx["model"]
    diffusion = ctx["diffusion"]
    device = ctx["device"]
    amp_enabled = ctx["amp_enabled"]

    whiten_scale = str(preproc.get("whiten_scale", "none"))
    if whiten_scale not in ("none", "sqrt_4df"):
        whiten_scale = "none"

    noisy_w, _ = whiten_with_psd_safe(noisy_sl, P_sl, fs=fs, f_low=f_low, scale=whiten_scale)
    clean_w, _ = whiten_with_psd_safe(clean_sl, P_sl, fs=fs, f_low=f_low, scale=whiten_scale)
    noise_w = None
    if noise_sl is not None:
        noise_w, _ = whiten_with_psd_safe(noise_sl, P_sl, fs=fs, f_low=f_low, scale=whiten_scale)

    if args.sigma_mode == "std":
        base = noise_w if noise_w is not None else noisy_w
        sigma = float(np.std(np.asarray(base, dtype=np.float64)))
    elif args.sigma_mode == "mad":
        base = noise_w if noise_w is not None else noisy_w
        sigma = float(mad_std(base))
    else:
        sigma = float(args.sigma_fixed)
    if not np.isfinite(sigma) or sigma <= 0.0:
        sigma = 1.0

    clamp_val = float(args.clamp_inputs) if (args.clamp_inputs is not None) else float(args_in.get("clamp_inputs", 6.0))
    noisy_norm = np.clip(noisy_w / sigma, -clamp_val, clamp_val)

    meta_enabled = int(preproc.get("meta_dim", args_in.get("meta_dim", 0))) > 0
    L = noisy_norm.shape[0]
    y_t = torch.from_numpy(noisy_norm[None, None, :]).to(device).float()

    if meta_enabled:
        f_median_raw, f_median_key = read_f_median_scalar(h5, idx, preferred_keys=ctx["scalar_keys"])
        meta_asmb = np.asarray([f_median_raw], dtype=np.float32)
        meta_asmb = np.nan_to_num(meta_asmb, nan=0.0, posinf=0.0, neginf=0.0)
        if ctx["meta_mean"] is not None and ctx["meta_std"] is not None:
            meta_vec = (meta_asmb - ctx["meta_mean"]) / (ctx["meta_std"] + 1e-8)
        else:
            meta_vec = meta_asmb
        meta_t = torch.from_numpy(meta_vec[None]).to(device).float()
        fft_channels = meta_t.view(1, 1, 1).expand(-1, -1, L)
        cond = torch.cat([y_t, fft_channels], dim=1)
    else:
        f_median_raw = 0.0
        f_median_key = None
        meta_t = None
        cond = y_t

    outs = []
    Navg = max(1, int(args.n_avg))
    for k in range(Navg):
        torch.manual_seed(int(args.seed) + int(idx) + k)
        np.random.seed(int(args.seed) + int(idx) + k)
        out = ddim_run_nocfg(
            model=model,
            diffusion=diffusion,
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
    recon_w = recon_norm * sigma
    recon_td = unwhiten_with_psd_safe(recon_w, P_sl, fs=fs, f_low=f_low, scale=whiten_scale)
    recon_td_blend = blend_recon_with_noisy_on_killed_bins(recon_td, noisy_sl, P_sl, fs, f_low)

    noisy_td_filt = unwhiten_with_psd_safe(noisy_w, P_sl, fs=fs, f_low=f_low, scale=whiten_scale)
    clean_td_filt = unwhiten_with_psd_safe(clean_w, P_sl, fs=fs, f_low=f_low, scale=whiten_scale)

    td_mode = str(args.plot_clean_td).lower().strip()
    stack_td_refs = []
    for member_norm in stack_norm:
        member_w = member_norm * sigma
        member_td = unwhiten_with_psd_safe(member_w, P_sl, fs=fs, f_low=f_low, scale=whiten_scale)
        if td_mode == "raw":
            member_ref = blend_recon_with_noisy_on_killed_bins(member_td, noisy_sl, P_sl, fs, f_low)
        else:
            member_ref = member_td
        stack_td_refs.append(np.asarray(member_ref, dtype=np.float64))
    recon_stack_td = np.stack(stack_td_refs, axis=0).astype(np.float64)
    recon_band_low = np.min(recon_stack_td, axis=0).astype(np.float64)
    recon_band_high = np.max(recon_stack_td, axis=0).astype(np.float64)

    if td_mode == "raw":
        td_clean_ref = clean_sl
        td_noisy_ref = noisy_sl
        td_recon_ref = recon_td_blend
    else:
        td_clean_ref = clean_td_filt
        td_noisy_ref = noisy_td_filt
        td_recon_ref = recon_td

    if str(device) == "cuda" or getattr(device, "type", None) == "cuda":
        torch.cuda.synchronize()

    return {
        "idx": int(idx),
        "times_sl": np.asarray(times_sl, dtype=np.float64),
        "clean_td": np.asarray(td_clean_ref, dtype=np.float64),
        "noisy_td": np.asarray(td_noisy_ref, dtype=np.float64),
        "recon_td": np.asarray(td_recon_ref, dtype=np.float64),
        "recon_stack_td": np.asarray(recon_stack_td, dtype=np.float64),
        "recon_band_low": np.asarray(recon_band_low, dtype=np.float64),
        "recon_band_high": np.asarray(recon_band_high, dtype=np.float64),
        "P_sl": np.asarray(P_sl, dtype=np.float64),
        "fs": float(fs),
        "f_low": float(f_low),
        "m1": raw["m1"],
        "m2": raw["m2"],
        "q": raw["q"],
        "chirp_mass": raw["chirp_mass"],
        "inj_snr": raw["inj_snr"],
        "f_median_raw": float(f_median_raw),
        "f_median_key": "" if f_median_key is None else str(f_median_key),
        "runtime_diffusion_sec": float(time.perf_counter() - t0_wall),
    }


# -----------------------------------------------------------------------------
# PyCBC waveform and match utilities
# -----------------------------------------------------------------------------
def make_psd_pycbc(P: np.ndarray, L: int, fs: float, f_low: float, mode: str) -> FrequencySeries:
    require_pycbc()
    df = float(fs) / float(L)
    mode = str(mode).lower().strip()
    if mode == "aligo":
        return aLIGOZeroDetHighPower(int(L) // 2 + 1, df, float(f_low))
    P_use = interp_psd_to_length(P, L, fs)
    P_use = np.maximum(np.asarray(P_use, dtype=np.float64).reshape(-1), 1e-30)
    return FrequencySeries(P_use, delta_f=df)


def time_series(x: np.ndarray, fs: float, epoch: float = 0.0) -> TimeSeries:
    require_pycbc()
    return TimeSeries(np.asarray(x, dtype=np.float64).reshape(-1), delta_t=1.0 / float(fs), epoch=float(epoch))


def pycbc_match_score(a: np.ndarray, b: np.ndarray, P: np.ndarray, fs: float, f_low: float, psd_mode: str) -> float:
    require_pycbc()
    L = min(len(a), len(b))
    if L < 8:
        return float("nan")
    psd = make_psd_pycbc(P, L, fs, f_low, psd_mode)
    h1 = time_series(a[:L], fs)
    h2 = time_series(b[:L], fs)
    try:
        m, _ = match(h1, h2, psd=psd, low_frequency_cutoff=float(f_low))
        return float(m)
    except Exception:
        return float("nan")


def shift_with_zeros(x: np.ndarray, shift: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    out = np.zeros_like(x)
    shift = int(shift)
    if shift == 0:
        return x.copy()
    if abs(shift) >= x.size:
        return out
    if shift > 0:
        out[shift:] = x[:-shift]
    else:
        out[:shift] = x[-shift:]
    return out


def place_waveform_peak_at_index(x: np.ndarray, L: int, target_idx: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    L = int(L)
    target_idx = int(np.clip(target_idx, 0, L - 1))
    out = np.zeros(L, dtype=np.float64)

    if x.size < 8:
        return out

    peak_idx = int(np.argmax(np.abs(x)))
    src0 = max(0, peak_idx - target_idx)
    dst0 = max(0, target_idx - peak_idx)
    n = min(x.size - src0, L - dst0)

    if n > 0:
        out[dst0:dst0 + n] = x[src0:src0 + n]

    return out


def pycbc_optimal_norm(x: np.ndarray, P: np.ndarray, fs: float, f_low: float, psd_mode: str) -> float:
    require_pycbc()
    from pycbc.filter import sigma

    x = np.asarray(x, dtype=np.float64).reshape(-1)
    L = int(x.size)
    if L < 8:
        return float("nan")

    psd = make_psd_pycbc(P, L, fs, f_low, psd_mode)
    h = time_series(x, fs)

    try:
        return float(sigma(h, psd=psd, low_frequency_cutoff=float(f_low)))
    except Exception:
        return float("nan")


def scale_for_plot(
    x: np.ndarray,
    clean: np.ndarray,
    noisy: np.ndarray,
    mode: str,
    P: Optional[np.ndarray] = None,
    fs: Optional[float] = None,
    f_low: Optional[float] = None,
    psd_mode: str = "aligo",
) -> Tuple[np.ndarray, float]:
    mode = str(mode).lower().strip()
    x = np.asarray(x, dtype=np.float64).reshape(-1)

    if mode == "none":
        return x, 1.0

    target = clean if mode in ("clean", "clean_snr") else noisy
    target = np.asarray(target, dtype=np.float64).reshape(-1)

    L = min(x.size, target.size)
    if L < 8:
        return x[:L], 1.0

    x_use = x[:L]
    target_use = target[:L]

    # Prefer PSD-weighted PyCBC norm matching to mirror dataset-generation scaling.
    if mode in ("clean_snr", "noisy_snr"):
        if P is not None and fs is not None and f_low is not None:
            P_use = interp_psd_to_length(np.asarray(P, dtype=np.float64), L, float(fs))
            sx = pycbc_optimal_norm(x_use, P_use, float(fs), float(f_low), psd_mode)
            st = pycbc_optimal_norm(target_use, P_use, float(fs), float(f_low), psd_mode)

            if np.isfinite(sx) and np.isfinite(st) and sx > 0.0 and st > 0.0:
                scale = float(st / sx)
                return x_use * scale, scale

        # Fall back to time-domain scaling if PyCBC norm scaling is unavailable.
        mode = "clean" if mode == "clean_snr" else "noisy"

    # Use the least-squares time-domain fit for the legacy scaling modes.
    a = fit_scale(x_use, target_use)
    if not np.isfinite(a):
        a = 1.0
    return x_use * float(a), float(a)


def generate_ligo_waveform_from_params(
    m1: float,
    m2: float,
    L: int,
    fs: float,
    f_low: float,
    detector: str,
    approximant: str,
    distance: float,
    spin1z: float,
    spin2z: float,
    ra: float,
    dec: float,
    polarization: float,
    inclination: float,
    coa_phase: float,
) -> np.ndarray:
    require_pycbc()
    delta_t = 1.0 / float(fs)
    kwargs = dict(
        approximant=str(approximant),
        mass1=float(m1),
        mass2=float(m2),
        spin1z=float(spin1z),
        spin2z=float(spin2z),
        distance=float(distance),
        delta_t=delta_t,
        f_lower=float(f_low),
        inclination=float(inclination),
        coa_phase=float(coa_phase),
    )
    try:
        hp, hc = get_td_waveform(**kwargs)
    except TypeError:
        kwargs.pop("inclination", None)
        kwargs.pop("coa_phase", None)
        hp, hc = get_td_waveform(**kwargs)

    det = Detector(str(detector))
    signal_td = det.project_wave(hp, hc, ra=float(ra), dec=float(dec), polarization=float(polarization))
    return np.asarray(signal_td, dtype=np.float64).reshape(-1)


# -----------------------------------------------------------------------------
# PyCBC Inference execution
# -----------------------------------------------------------------------------
def infer_trigger_metadata(sample: dict, args) -> dict:
    times = np.asarray(sample["times_sl"], dtype=np.float64).reshape(-1)
    fs = float(sample["fs"])
    L = int(times.size)
    if L < 8:
        zero_idx = L // 2
    else:
        zero_idx = int(np.argmin(np.abs(times)))

    gps_start = float(args.pe_gps_start)
    trigger_time = float(gps_start + zero_idx / fs)
    gps_end_data = float(gps_start + L / fs)
    analysis_start_rel = float(gps_start - trigger_time)
    analysis_end_rel = float(gps_end_data - trigger_time)

    return {
        "gps_start": gps_start,
        "gps_end_data": gps_end_data,
        "trigger_time": trigger_time,
        "analysis_start_rel": analysis_start_rel,
        "analysis_end_rel": analysis_end_rel,
        "zero_idx": int(zero_idx),
        "data_n_samples": int(L),
    }


def export_frame_for_pe(sample: dict, pe_dir: str, args) -> dict:
    require_pycbc()
    from pycbc import frame

    ensure_dir(pe_dir)
    meta = infer_trigger_metadata(sample, args)
    noisy = np.asarray(sample["noisy_td"], dtype=np.float64).reshape(-1)
    fs = float(sample["fs"])
    channel = str(args.pe_channel)
    frame_path = os.path.join(pe_dir, "event.gwf")

    if not np.isfinite(fs) or fs <= 0.0:
        raise ValueError("Invalid sample rate for frame export: %s" % str(fs))

    n_orig = int(noisy.size)
    n_per_sec = int(round(fs))
    if abs(float(n_per_sec) - fs) > 1e-6:
        raise ValueError("Frame export expects integer sample rate, got fs=%.12g" % fs)

    gps_start = float(meta["gps_start"])
    if abs(gps_start - round(gps_start)) > 1e-9:
        raise ValueError("--pe_gps_start must be an integer GPS second. Got %.12f" % gps_start)
    gps_start = float(int(round(gps_start)))

    zero_idx = int(meta.get("zero_idx", 0))
    trigger_offset_sec = 1
    trigger_offset_samples = int(trigger_offset_sec * n_per_sec)
    if zero_idx > trigger_offset_samples:
        trigger_offset_sec = int(np.ceil((zero_idx + 1) / float(n_per_sec)))
        trigger_offset_samples = int(trigger_offset_sec * n_per_sec)

    pad_start = int(trigger_offset_samples - zero_idx)
    if pad_start < 0:
        pad_start = 0
    n_needed = int(pad_start + n_orig)
    frame_seconds = int(np.ceil(float(n_needed) / float(n_per_sec)))
    frame_seconds = max(trigger_offset_sec + 1, frame_seconds)
    n_frame = int(frame_seconds * n_per_sec)
    pad_end = int(n_frame - pad_start - n_orig)
    if pad_end < 0:
        raise RuntimeError("Internal padding error while building PE frame.")

    noisy_frame = np.zeros(n_frame, dtype=np.float64)
    noisy_frame[pad_start:pad_start + n_orig] = noisy

    trigger_time = float(gps_start + trigger_offset_sec)
    gps_end_data = float(gps_start + (pad_start + n_orig) / fs)
    gps_end_frame = float(gps_start + n_frame / fs)
    analysis_start_rel = float(gps_start - trigger_time)
    analysis_end_rel = float(gps_end_frame - trigger_time)

    meta.update({
        "gps_start": gps_start,
        "gps_end_data": gps_end_data,
        "trigger_time": trigger_time,
        "analysis_start_rel": analysis_start_rel,
        "analysis_end_rel": analysis_end_rel,
    })

    ts = TimeSeries(noisy_frame, delta_t=1.0 / fs, epoch=gps_start)
    frame.write_frame(frame_path, channel, ts)

    meta.update({
        "frame_path": frame_path,
        "channel": channel,
        "fs": fs,
        "duration_data": float(n_orig / fs),
        "duration_frame": float(n_frame / fs),
        "gps_end_frame": gps_end_frame,
        "frame_n_samples": int(n_frame),
        "pad_start_samples": int(pad_start),
        "pad_end_samples": int(pad_end),
        "trigger_offset_sec": int(trigger_offset_sec),
        "frame_export_note": (
            "Frame was zero-padded at the beginning and end so the H5 t=0 sample "
            "lands exactly on an integer GPS trigger time and PyCBC receives integer "
            "relative analysis-start/end times."
        ),
    })
    save_json(meta, os.path.join(pe_dir, "event_meta.json"))
    return meta


def resolve_pe_mass_priors(sample: dict, args) -> dict:
    mode = str(args.pe_mass_prior_mode).lower().strip()

    if mode == "around_true":
        c1 = float(sample.get("m1", np.nan))
        c2 = float(sample.get("m2", np.nan))
    elif mode == "manual":
        c1 = float(args.pe_m1_center) if args.pe_m1_center is not None else float("nan")
        c2 = float(args.pe_m2_center) if args.pe_m2_center is not None else float("nan")
    else:
        c1 = float("nan")
        c2 = float("nan")

    if mode in ("around_true", "manual") and np.isfinite(c1) and np.isfinite(c2):
        w = float(args.pe_mass_prior_width)
        m1_min = max(float(args.pe_m1_min), c1 - w)
        m1_max = min(float(args.pe_m1_max), c1 + w)
        m2_min = max(float(args.pe_m2_min), c2 - w)
        m2_max = min(float(args.pe_m2_max), c2 + w)
    else:
        m1_min = float(args.pe_m1_min)
        m1_max = float(args.pe_m1_max)
        m2_min = float(args.pe_m2_min)
        m2_max = float(args.pe_m2_max)

    if m1_max <= m1_min:
        m1_min = float(args.pe_m1_min)
        m1_max = float(args.pe_m1_max)
    if m2_max <= m2_min:
        m2_min = float(args.pe_m2_min)
        m2_max = float(args.pe_m2_max)

    return {
        "m1_min": float(m1_min),
        "m1_max": float(m1_max),
        "m2_min": float(m2_min),
        "m2_max": float(m2_max),
    }


def write_pycbc_inference_config(sample: dict, pe_dir: str, frame_meta: dict, args) -> str:
    ensure_dir(pe_dir)
    path = os.path.join(pe_dir, "pe.ini")
    variable_params = parse_list(args.pe_variable_params)
    mass_priors = resolve_pe_mass_priors(sample, args)

    has_delta_tc = "delta_tc" in variable_params
    has_distance = "distance" in variable_params
    has_phase = "coa_phase" in variable_params

    lines = []
    lines += [
        "[model]",
        "name = %s" % str(args.pe_model),
        "low-frequency-cutoff = %.12g" % float(sample["f_low"]),
        "",
        "[variable_params]",
    ]
    for p in variable_params:
        lines.append("%s =" % p)
    lines += [
        "",
        "[static_params]",
        "approximant = %s" % str(args.pe_approximant),
        "f_lower = %.12g" % float(sample["f_low"]),
        "f_ref = %.12g" % float(args.pe_f_ref),
        "trigger_time = ${data|trigger-time}",
        "spin1z = %.12g" % float(args.spin1z),
        "spin2z = %.12g" % float(args.spin2z),
        "ra = %.12g" % float(args.ra),
        "dec = %.12g" % float(args.dec),
        "polarization = %.12g" % float(args.polarization),
        "inclination = %.12g" % float(args.inclination),
    ]
    if not has_delta_tc:
        lines.append("tc = ${data|trigger-time}")
    if not has_distance:
        lines.append("distance = %.12g" % float(args.template_distance))
    if not has_phase:
        lines.append("coa_phase = %.12g" % float(args.coa_phase))

    if has_delta_tc:
        lines += [
            "",
            "[prior-delta_tc]",
            "name = uniform",
            "min-delta_tc = %.12g" % (-abs(float(args.pe_delta_tc_window))),
            "max-delta_tc = %.12g" % (abs(float(args.pe_delta_tc_window))),
            "",
            "[waveform_transforms-tc]",
            "name = custom",
            "inputs = delta_tc",
            "tc = ${data|trigger-time} + delta_tc",
        ]

    if "mass1" in variable_params:
        lines += [
            "",
            "[prior-mass1]",
            "name = uniform",
            "min-mass1 = %.12g" % mass_priors["m1_min"],
            "max-mass1 = %.12g" % mass_priors["m1_max"],
        ]
    if "mass2" in variable_params:
        lines += [
            "",
            "[prior-mass2]",
            "name = uniform",
            "min-mass2 = %.12g" % mass_priors["m2_min"],
            "max-mass2 = %.12g" % mass_priors["m2_max"],
        ]
    if has_distance:
        lines += [
            "",
            "[prior-distance]",
            "name = uniform_radius",
            "min-distance = %.12g" % float(args.pe_distance_min),
            "max-distance = %.12g" % float(args.pe_distance_max),
        ]
    if has_phase:
        lines += [
            "",
            "[prior-coa_phase]",
            "name = uniform_angle",
        ]

    if "mass1" in variable_params and "mass2" in variable_params and bool(args.pe_mass_order_constraint):
        lines += [
            "",
            "[constraint-1]",
            "name = custom",
            "constraint_arg = mass1 >= mass2",
        ]

    lines += [
        "",
        "[data]",
        "instruments = %s" % str(args.detector),
        "trigger-time = %.12f" % float(frame_meta["trigger_time"]),
        "analysis-start-time = %d" % int(round(float(frame_meta["analysis_start_rel"]))),
        "analysis-end-time = %d" % int(round(float(frame_meta["analysis_end_rel"]))),
        "sample-rate = %.12g" % float(sample["fs"]),
        "channel-name = %s" % str(args.pe_channel),
        "frame-files = %s:%s" % (str(args.detector), os.path.abspath(frame_meta["frame_path"])),
        "psd-model = %s:aLIGOZeroDetHighPower" % str(args.detector),
        "strain-high-pass = %.12g" % float(args.pe_strain_high_pass),
        "pad-data = %.12g" % float(args.pe_pad_data),
        "",
        "[sampler]",
        "name = %s" % str(args.pe_sampler),
    ]

    sampler = str(args.pe_sampler).lower().strip()
    if sampler == "dynesty":
        lines += [
            "nlive = %d" % int(args.pe_nlive),
            "dlogz = %.12g" % float(args.pe_dlogz),
        ]
    elif sampler == "ultranest":
        lines += [
            "min_num_live_points = %d" % int(args.pe_nlive),
            "dlogz = %.12g" % float(args.pe_dlogz),
        ]
    else:
        lines += [
            "nwalkers = %d" % int(args.pe_nwalkers),
            "ntemps = %d" % int(args.pe_ntemps),
            "effective-nsamples = %d" % int(args.pe_effective_nsamples),
            "checkpoint-interval = %d" % int(args.pe_checkpoint_interval),
            "max-samples-per-chain = %d" % int(args.pe_max_samples_per_chain),
            "",
            "[sampler-burn_in]",
            "burn-in-test = nacl & max_posterior",
        ]

    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")

    save_json(
        {
            "variable_params": variable_params,
            "mass_priors": mass_priors,
            "note": "Generated config for PyCBC Inference matched-filter evaluation. This route returns posterior parameter estimates and errors.",
        },
        os.path.join(pe_dir, "pe_config_summary.json"),
    )
    return path


def run_subprocess(
    cmd: List[str],
    cwd: str,
    env_extra: Optional[dict] = None,
    timeout_sec: Optional[float] = None,
) -> Tuple[int, str, str, float]:
    t0 = time.perf_counter()
    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)

    timeout = None
    if timeout_sec is not None:
        try:
            timeout = float(timeout_sec)
            if not np.isfinite(timeout) or timeout <= 0.0:
                timeout = None
        except Exception:
            timeout = None

    try:
        p = subprocess.run(
            cmd,
            cwd=cwd,
            env=env,
            text=True,
            capture_output=True,
            timeout=timeout,
        )
        return int(p.returncode), str(p.stdout), str(p.stderr), float(time.perf_counter() - t0)
    except subprocess.TimeoutExpired as e:
        stdout = e.stdout if e.stdout is not None else ""
        stderr = e.stderr if e.stderr is not None else ""
        if isinstance(stdout, bytes):
            stdout = stdout.decode(errors="replace")
        if isinstance(stderr, bytes):
            stderr = stderr.decode(errors="replace")
        elapsed = float(time.perf_counter() - t0)
        stderr = str(stderr) + "\n__PYTHON_TIMEOUT__: command exceeded timeout_sec=%.3f after %.3f sec\n" % (float(timeout), elapsed)
        return 124, str(stdout), str(stderr), elapsed

def summarize_posterior_file(path: str, params: Sequence[str], qlo: float, qhi: float) -> dict:
    out = {"posterior_read_ok": 0}
    if not os.path.exists(path):
        out["posterior_error"] = "missing inference file"
        return out
    try:
        from pycbc.inference import io
        fp = io.loadfile(path, "r")
        samples = fp.read_samples(list(params))
        out["posterior_read_ok"] = 1
        for p in params:
            arr = np.asarray(samples[p], dtype=np.float64).reshape(-1)
            arr = arr[np.isfinite(arr)]
            if arr.size == 0:
                continue
            lo, med, hi = np.percentile(arr, [float(qlo), 50.0, float(qhi)])
            out["pe_%s_median" % p] = float(med)
            out["pe_%s_low" % p] = float(lo)
            out["pe_%s_high" % p] = float(hi)
            out["pe_%s_err_minus" % p] = float(med - lo)
            out["pe_%s_err_plus" % p] = float(hi - med)
            out["pe_%s_n_samples" % p] = int(arr.size)
        try:
            fp.close()
        except Exception:
            pass
        return out
    except Exception as e:
        out["posterior_error"] = str(e)
        return out


def maybe_plot_pe_posterior(pe_dir: str, inference_path: str, args) -> str:
    exe = shutil.which("pycbc_inference_plot_posterior")
    if exe is None or bool(args.pe_no_posterior_plot) or not os.path.exists(inference_path):
        return ""
    out_png = os.path.join(pe_dir, "posterior_m1_m2.png")
    cmd = [
        exe,
        "--input-file", inference_path,
        "--output-file", out_png,
        "--plot-scatter",
        "--plot-marginal",
        "--parameters", "mass1", "mass2",
    ]
    code, stdout, stderr, _ = run_subprocess(cmd, cwd=pe_dir, env_extra={"OMP_NUM_THREADS": "1"})
    with open(os.path.join(pe_dir, "posterior_plot_stdout.txt"), "w") as f:
        f.write(stdout)
    with open(os.path.join(pe_dir, "posterior_plot_stderr.txt"), "w") as f:
        f.write(stderr)
    return out_png if code == 0 and os.path.exists(out_png) else ""


def run_pycbc_inference_stage(sample: dict, args, case_dir: str) -> dict:
    require_pycbc()
    pe_dir = os.path.join(case_dir, "pycbc_inference")
    ensure_dir(pe_dir)
    t0 = time.perf_counter()

    frame_meta = export_frame_for_pe(sample, pe_dir, args)
    config_path = write_pycbc_inference_config(sample, pe_dir, frame_meta, args)
    output_path = os.path.join(pe_dir, "inference.hdf")

    result = {
        "pe_status": "config_written",
        "pe_dir": pe_dir,
        "pe_config": config_path,
        "pe_frame": frame_meta.get("frame_path", ""),
        "pe_output_file": output_path,
        "pe_trigger_time": frame_meta.get("trigger_time", float("nan")),
        "runtime_pycbc_inference_sec": float("nan"),
    }

    if bool(args.pe_write_config_only):
        result["pe_status"] = "config_only"
        result["runtime_pycbc_inference_sec"] = float(time.perf_counter() - t0)
        save_json(result, os.path.join(pe_dir, "posterior_summary.json"))
        return result

    exe = shutil.which("pycbc_inference")
    if exe is None:
        result["pe_status"] = "failed_no_pycbc_inference_executable"
        result["runtime_pycbc_inference_sec"] = float(time.perf_counter() - t0)
        save_json(result, os.path.join(pe_dir, "posterior_summary.json"))
        return result

    cmd = [
        exe,
        "--config-file", os.path.abspath(config_path),
        "--output-file", os.path.abspath(output_path),
        "--nprocesses", str(int(args.pe_nprocesses)),
        "--seed", str(int(args.seed) + int(sample["idx"])),
        "--verbose",
    ]
    if bool(args.pe_force):
        cmd.append("--force")

    save_json({"cmd": cmd}, os.path.join(pe_dir, "pycbc_inference_command.json"))
    code, stdout, stderr, runtime = run_subprocess(
        cmd,
        cwd=case_dir,
        env_extra={"OMP_NUM_THREADS": str(int(args.pe_omp_threads))},
        timeout_sec=args.pe_timeout_sec,
    )

    ensure_dir(pe_dir)
    with open(os.path.join(pe_dir, "pycbc_inference_stdout.txt"), "w") as f:
        f.write(stdout)
    with open(os.path.join(pe_dir, "pycbc_inference_stderr.txt"), "w") as f:
        f.write(stderr)

    result["pe_returncode"] = int(code)
    result["runtime_pycbc_inference_sec"] = float(runtime)
    if code != 0:
        if int(code) == 124 and "__PYTHON_TIMEOUT__" in str(stderr):
            result["pe_status"] = "timeout"
            result["pe_error_hint"] = "PyCBC Inference exceeded --pe_timeout_sec. See pycbc_inference_stderr.txt and pe.ini in the case directory."
        else:
            result["pe_status"] = "failed"
            result["pe_error_hint"] = "See pycbc_inference_stderr.txt and pe.ini in the case directory."
        save_json(result, os.path.join(pe_dir, "posterior_summary.json"))
        return result

    result["pe_status"] = "completed"
    post_params = list(dict.fromkeys(["mass1", "mass2"] + parse_list(args.pe_variable_params)))
    post = summarize_posterior_file(output_path, post_params, args.pe_ci_low, args.pe_ci_high)
    result.update(post)
    posterior_plot = maybe_plot_pe_posterior(pe_dir, output_path, args)
    result["pe_posterior_plot"] = posterior_plot
    save_json(result, os.path.join(pe_dir, "posterior_summary.json"))
    return result


# -----------------------------------------------------------------------------
# Posterior waveform reconstruction
# -----------------------------------------------------------------------------
def posterior_stat(pe: Optional[dict], name: str, stat: str, default: float = np.nan) -> float:
    if pe is None:
        return float(default)
    key = "pe_%s_%s" % (str(name), str(stat))
    try:
        value = float(pe.get(key, default))
    except Exception:
        value = float(default)
    return value if np.isfinite(value) else float(default)


def posterior_median(pe: Optional[dict], name: str, default: float = np.nan) -> float:
    return posterior_stat(pe, name, "median", default=default)


def circular_angle_diff(x: np.ndarray, center: float) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return np.arctan2(np.sin(x - float(center)), np.cos(x - float(center)))


def read_posterior_arrays(path: str, params: Sequence[str]) -> Tuple[dict, str]:
    arrays = {}
    if not os.path.exists(path):
        return arrays, "missing inference file"

    unique = list(dict.fromkeys([str(p) for p in params if str(p).strip()]))
    fp = None
    errors = []
    try:
        from pycbc.inference import io
        fp = io.loadfile(path, "r")
        try:
            samples = fp.read_samples(unique)
            for name in unique:
                try:
                    arr = np.asarray(samples[name], dtype=np.float64).reshape(-1)
                    if arr.size > 0:
                        arrays[name] = arr
                except Exception as e:
                    errors.append("%s: %s" % (name, str(e)))
        except Exception as e:
            errors.append("bulk read failed: %s" % str(e))
            for name in unique:
                try:
                    samples = fp.read_samples([name])
                    arr = np.asarray(samples[name], dtype=np.float64).reshape(-1)
                    if arr.size > 0:
                        arrays[name] = arr
                except Exception as e2:
                    errors.append("%s: %s" % (name, str(e2)))
    except Exception as e:
        errors.append(str(e))
    finally:
        try:
            if fp is not None:
                fp.close()
        except Exception:
            pass

    if len(arrays) == 0:
        return arrays, "; ".join(errors[:5]) if errors else "no arrays read"

    n = min(arr.size for arr in arrays.values())
    if n <= 0:
        return {}, "empty arrays"
    arrays = {k: np.asarray(v[:n], dtype=np.float64) for k, v in arrays.items()}
    return arrays, "ok"


def finite_posterior_indices(arrays: dict, required: Sequence[str]) -> np.ndarray:
    if not required:
        return np.asarray([], dtype=np.int64)
    if any(k not in arrays for k in required):
        return np.asarray([], dtype=np.int64)
    n = min(np.asarray(arrays[k]).size for k in required)
    if n <= 0:
        return np.asarray([], dtype=np.int64)
    mask = np.ones(n, dtype=bool)
    for k in required:
        mask &= np.isfinite(np.asarray(arrays[k], dtype=np.float64)[:n])
    return np.where(mask)[0].astype(np.int64)


def choose_central_posterior_index(arrays: dict) -> int:
    valid = finite_posterior_indices(arrays, ["mass1", "mass2"])
    if valid.size == 0:
        return 0

    for name in ["logposterior", "loglikelihood", "loglr"]:
        if name in arrays:
            score = np.asarray(arrays[name], dtype=np.float64)
            good = valid[np.isfinite(score[valid])]
            if good.size > 0:
                return int(good[int(np.argmax(score[good]))])

    score = np.zeros(valid.size, dtype=np.float64)
    keys = [k for k in ["mass1", "mass2", "distance", "delta_tc", "coa_phase"] if k in arrays]
    for key in keys:
        arr = np.asarray(arrays[key], dtype=np.float64)[valid]
        med = float(np.nanmedian(arr))
        lo, hi = np.nanpercentile(arr, [16.0, 84.0])
        scale = float(0.5 * (hi - lo))
        if not np.isfinite(scale) or scale <= 0.0:
            scale = float(np.nanstd(arr))
        if not np.isfinite(scale) or scale <= 0.0:
            scale = 1.0
        if key == "coa_phase":
            diff = circular_angle_diff(arr, med)
        else:
            diff = arr - med
        score += (diff / scale) ** 2
    return int(valid[int(np.argmin(score))])


def posterior_value_from_sample(arrays: dict, index: int, name: str, default: float) -> float:
    if name not in arrays:
        return float(default)
    arr = np.asarray(arrays[name], dtype=np.float64).reshape(-1)
    if arr.size == 0:
        return float(default)
    idx = int(np.clip(index, 0, arr.size - 1))
    value = float(arr[idx])
    if not np.isfinite(value):
        return float(default)
    return value


def posterior_params_from_index(arrays: dict, index: int, pe: Optional[dict], args) -> dict:
    m1 = posterior_value_from_sample(arrays, index, "mass1", posterior_median(pe, "mass1", np.nan))
    m2 = posterior_value_from_sample(arrays, index, "mass2", posterior_median(pe, "mass2", np.nan))
    return {
        "m1": float(m1),
        "m2": float(m2),
        "distance": posterior_value_from_sample(arrays, index, "distance", posterior_median(pe, "distance", float(args.template_distance))),
        "coa_phase": posterior_value_from_sample(arrays, index, "coa_phase", posterior_median(pe, "coa_phase", float(args.coa_phase))),
        "delta_tc": posterior_value_from_sample(arrays, index, "delta_tc", posterior_median(pe, "delta_tc", 0.0)),
    }


def build_single_pe_waveform(
    sample: dict,
    args,
    m1: float,
    m2: float,
    distance: float,
    coa_phase: float,
    delta_tc: float,
    scale: Optional[float] = None,
    align_delta_tc: Optional[float] = None,
) -> Optional[dict]:
    times = np.asarray(sample["times_sl"], dtype=np.float64).reshape(-1)
    clean = np.asarray(sample["clean_td"], dtype=np.float64).reshape(-1)
    noisy = np.asarray(sample["noisy_td"], dtype=np.float64).reshape(-1)
    fs = float(sample["fs"])
    f_low = float(sample["f_low"])
    L = int(min(times.size, clean.size, noisy.size))

    if not (np.isfinite(m1) and np.isfinite(m2) and np.isfinite(distance)):
        return None

    hi = float(max(m1, m2))
    lo = float(min(m1, m2))

    raw_full = generate_ligo_waveform_from_params(
        m1=hi,
        m2=lo,
        L=L,
        fs=fs,
        f_low=f_low,
        detector=args.detector,
        approximant=args.approximant,
        distance=float(distance),
        spin1z=args.spin1z,
        spin2z=args.spin2z,
        ra=args.ra,
        dec=args.dec,
        polarization=args.polarization,
        inclination=args.inclination,
        coa_phase=float(coa_phase),
    )

    target_time = float(delta_tc if align_delta_tc is None else align_delta_tc)
    if times.size >= 8:
        target_idx = int(np.argmin(np.abs(times[:L] - target_time)))
    else:
        target_idx = L // 2

    aligned = place_waveform_peak_at_index(raw_full, L, target_idx)

    if scale is None:
        plotted, scale_used = scale_for_plot(
            aligned[:L],
            clean[:L],
            noisy[:L],
            args.pe_plot_scale_to,
            P=np.asarray(sample["P_sl"], dtype=np.float64),
            fs=fs,
            f_low=f_low,
            psd_mode=args.psd_mode,
        )
    else:
        scale_used = float(scale)
        plotted = np.asarray(aligned[:L], dtype=np.float64) * scale_used

    return {
        "m1": hi,
        "m2": lo,
        "distance": float(distance),
        "coa_phase": float(coa_phase),
        "delta_tc": float(delta_tc),
        "target_idx": int(target_idx),
        "scale": float(scale_used),
        "raw": np.asarray(raw_full, dtype=np.float64),
        "aligned": np.asarray(aligned[:L], dtype=np.float64),
        "plot": np.asarray(plotted[:L], dtype=np.float64),
    }


def build_pe_waveform_prediction(sample: dict, pe: Optional[dict], args, case_dir: str) -> Optional[dict]:
    t0 = time.perf_counter()
    if pe is None:
        return None
    if str(pe.get("pe_status", "")).lower() != "completed":
        return None
    if int(pe.get("posterior_read_ok", 0)) != 1:
        return None

    inference_path = str(pe.get("pe_output_file", ""))
    post_params = list(dict.fromkeys(["mass1", "mass2"] + parse_list(args.pe_variable_params)))
    arrays, array_status = read_posterior_arrays(inference_path, post_params)

    central_source = "posterior_sample"
    central_index = -1
    if "mass1" in arrays and "mass2" in arrays:
        central_index = choose_central_posterior_index(arrays)
        pars = posterior_params_from_index(arrays, central_index, pe, args)
    else:
        central_source = "posterior_medians_fallback"
        pars = {
            "m1": posterior_median(pe, "mass1", np.nan),
            "m2": posterior_median(pe, "mass2", np.nan),
            "distance": posterior_median(pe, "distance", float(args.template_distance)),
            "coa_phase": posterior_median(pe, "coa_phase", float(args.coa_phase)),
            "delta_tc": posterior_median(pe, "delta_tc", 0.0),
        }

    if not (np.isfinite(pars["m1"]) and np.isfinite(pars["m2"])):
        return None

    central = build_single_pe_waveform(
        sample=sample,
        args=args,
        m1=pars["m1"],
        m2=pars["m2"],
        distance=pars["distance"],
        coa_phase=pars["coa_phase"],
        delta_tc=pars["delta_tc"],
        scale=None,
    )
    if central is None:
        return None

    clean = np.asarray(sample["clean_td"], dtype=np.float64).reshape(-1)
    P = np.asarray(sample["P_sl"], dtype=np.float64).reshape(-1)
    fs = float(sample["fs"])
    f_low = float(sample["f_low"])
    L = int(min(clean.size, central["plot"].size))
    match_pe_clean = pycbc_match_score(clean[:L], central["plot"][:L], P, fs, f_low, args.psd_mode)

    band_status = "disabled"
    band_low = np.asarray([], dtype=np.float64)
    band_high = np.asarray([], dtype=np.float64)
    low_wave = np.asarray([], dtype=np.float64)
    high_wave = np.asarray([], dtype=np.float64)
    band_n_requested = int(max(0, args.pe_band_nsamples))
    band_n_used = 0
    band_n_failed = 0
    band_q_low = float(args.pe_band_ci_low)
    band_q_high = float(args.pe_band_ci_high)
    band_m1_low = posterior_stat(pe, "mass1", "low", np.nan)
    band_m1_high = posterior_stat(pe, "mass1", "high", np.nan)
    band_m2_low = posterior_stat(pe, "mass2", "low", np.nan)
    band_m2_high = posterior_stat(pe, "mass2", "high", np.nan)

    if not bool(args.no_pe_uncertainty_band):
        valid = finite_posterior_indices(arrays, ["mass1", "mass2"])
        if valid.size > 0 and band_n_requested > 0:
            try:
                rng = np.random.default_rng(int(args.seed) + int(sample["idx"]) + 99173)
                n_take = min(int(band_n_requested), int(valid.size))
                if valid.size > n_take:
                    chosen = rng.choice(valid, size=n_take, replace=False)
                else:
                    chosen = valid.copy()
                if central_index >= 0 and central_index not in set(int(x) for x in chosen):
                    chosen[0] = int(central_index)

                waves = []
                for j in chosen:
                    sample_pars = posterior_params_from_index(arrays, int(j), pe, args)
                    wave = build_single_pe_waveform(
                        sample=sample,
                        args=args,
                        m1=sample_pars["m1"],
                        m2=sample_pars["m2"],
                        distance=central["distance"],
                        coa_phase=central["coa_phase"],
                        delta_tc=sample_pars["delta_tc"],
                        scale=central["scale"],
                        align_delta_tc=central["delta_tc"],
                    )
                    if wave is None:
                        band_n_failed += 1
                        continue
                    waves.append(np.asarray(wave["plot"], dtype=np.float64))

                if len(waves) > 0:
                    Lb = int(min([central["plot"].size] + [w.size for w in waves]))
                    stack = np.stack([w[:Lb] for w in waves], axis=0).astype(np.float64)
                    band_low = np.percentile(stack, band_q_low, axis=0).astype(np.float64)
                    band_high = np.percentile(stack, band_q_high, axis=0).astype(np.float64)
                    low_wave = np.min(stack, axis=0).astype(np.float64)
                    high_wave = np.max(stack, axis=0).astype(np.float64)
                    band_n_used = int(stack.shape[0])
                    band_status = "posterior_sample_envelope"
                else:
                    band_status = "failed_no_valid_waveforms"
            except Exception as e:
                band_status = "failed: %s" % str(e)
        else:
            band_status = "missing_posterior_samples"

        if band_low.size == 0 and all(np.isfinite(v) for v in [band_m1_low, band_m1_high, band_m2_low, band_m2_high]):
            try:
                low = build_single_pe_waveform(
                    sample=sample,
                    args=args,
                    m1=band_m1_low,
                    m2=band_m2_low,
                    distance=central["distance"],
                    coa_phase=central["coa_phase"],
                    delta_tc=central["delta_tc"],
                    scale=central["scale"],
                )
                high = build_single_pe_waveform(
                    sample=sample,
                    args=args,
                    m1=band_m1_high,
                    m2=band_m2_high,
                    distance=central["distance"],
                    coa_phase=central["coa_phase"],
                    delta_tc=central["delta_tc"],
                    scale=central["scale"],
                )
                if low is not None and high is not None:
                    Lb = int(min(central["plot"].size, low["plot"].size, high["plot"].size))
                    stack = np.stack([central["plot"][:Lb], low["plot"][:Lb], high["plot"][:Lb]], axis=0)
                    band_low = np.min(stack, axis=0).astype(np.float64)
                    band_high = np.max(stack, axis=0).astype(np.float64)
                    low_wave = np.asarray(low["plot"][:Lb], dtype=np.float64)
                    high_wave = np.asarray(high["plot"][:Lb], dtype=np.float64)
                    band_n_used = int(stack.shape[0])
                    band_status = "mass_interval_fallback"
            except Exception as e:
                band_status = "failed_interval_fallback: %s" % str(e)

    out = {
        "pe_waveform_status": "ok",
        "pe_waveform_source": str(central_source),
        "pe_waveform_sample_index": int(central_index),
        "pe_waveform_m1": float(central["m1"]),
        "pe_waveform_m2": float(central["m2"]),
        "pe_waveform_distance": float(central["distance"]),
        "pe_waveform_coa_phase": float(central["coa_phase"]),
        "pe_waveform_delta_tc": float(central["delta_tc"]),
        "pe_waveform_target_idx": int(central["target_idx"]),
        "pe_waveform_scale": float(central["scale"]),
        "match_pe_clean": float(match_pe_clean),
        "pe_band_status": str(band_status),
        "pe_band_array_status": str(array_status),
        "pe_band_n_requested": int(band_n_requested),
        "pe_band_n_used": int(band_n_used),
        "pe_band_n_failed": int(band_n_failed),
        "pe_band_q_low": float(band_q_low),
        "pe_band_q_high": float(band_q_high),
        "pe_band_m1_low": float(band_m1_low),
        "pe_band_m1_high": float(band_m1_high),
        "pe_band_m2_low": float(band_m2_low),
        "pe_band_m2_high": float(band_m2_high),
        "runtime_pe_waveform_build_sec": float(time.perf_counter() - t0),
        "pe_waveform_raw": np.asarray(central["raw"], dtype=np.float64),
        "pe_waveform_aligned": np.asarray(central["aligned"], dtype=np.float64),
        "pe_waveform_plot": np.asarray(central["plot"], dtype=np.float64),
        "pe_band_low": np.asarray(band_low, dtype=np.float64),
        "pe_band_high": np.asarray(band_high, dtype=np.float64),
        "pe_low_waveform_plot": np.asarray(low_wave, dtype=np.float64),
        "pe_high_waveform_plot": np.asarray(high_wave, dtype=np.float64),
    }

    save_json(
        {k: v for k, v in out.items() if not isinstance(v, np.ndarray)},
        os.path.join(case_dir, "pycbc_inference_waveform_summary.json"),
    )
    return out


# -----------------------------------------------------------------------------
# Benchmark plotting
# -----------------------------------------------------------------------------
def select_time_window(times: np.ndarray, args) -> np.ndarray:
    times = np.asarray(times, dtype=np.float64).reshape(-1)
    mask = np.ones(times.size, dtype=bool)
    if args.plot_t_min is not None:
        mask &= times >= float(args.plot_t_min)
    if args.plot_t_max is not None:
        mask &= times <= float(args.plot_t_max)
    if not np.any(mask):
        mask = np.ones(times.size, dtype=bool)
    return mask


def build_plot_title(args, sample: dict, pe: Optional[dict], pe_wave: Optional[dict]) -> str:
    m1 = float(sample.get("m1", np.nan))
    m2 = float(sample.get("m2", np.nan))
    q = q_from_masses(m1, m2)
    total_mass = m1 + m2 if np.isfinite(m1) and np.isfinite(m2) else float("nan")
    snr = float(sample.get("inj_snr", np.nan))
    match_pe = float("nan")
    if pe_wave is not None:
        try:
            match_pe = float(pe_wave.get("match_pe_clean", np.nan))
        except Exception:
            match_pe = float("nan")

    if args.plot_title:
        fields = {
            "idx": int(sample["idx"]),
            "m1": m1,
            "m2": m2,
            "M": total_mass,
            "q": q,
            "snr": snr,
            "match": match_pe,
        }
        try:
            return str(args.plot_title).format(**fields)
        except Exception:
            return str(args.plot_title)

    parts = []
    if np.isfinite(total_mass):
        parts.append("Total mass=%.1f" % total_mass)
    if np.isfinite(q):
        parts.append("mass ratio=%.2f" % q)
    if np.isfinite(match_pe):
        parts.append("match=%.4f" % match_pe)
    elif np.isfinite(snr):
        parts.append("SNR=%.1f" % snr)

    if bool(args.title_include_pe) and pe_wave is not None:
        pe_m1 = float(pe_wave.get("pe_waveform_m1", np.nan))
        pe_m2 = float(pe_wave.get("pe_waveform_m2", np.nan))
        if np.isfinite(pe_m1) and np.isfinite(pe_m2):
            parts.append("PE m1=%.2f, m2=%.2f" % (pe_m1, pe_m2))

    if parts:
        return ", ".join(parts)
    return "Matched-filter visual comparison"

def plot_pycbc_inference_waveform_case(case_dir: str, sample: dict, diff: Optional[dict], pe: Optional[dict], pe_wave: Optional[dict], args) -> None:
    if pe_wave is None:
        return
    if not mode_enabled(args, "visual_plot"):
        return

    times = np.asarray(sample["times_sl"], dtype=np.float64)
    clean = np.asarray(sample["clean_td"], dtype=np.float64)
    noisy = np.asarray(sample["noisy_td"], dtype=np.float64)
    recon = None
    if diff is not None and bool(args.plot_diffusion):
        recon = np.asarray(diff["recon_td"], dtype=np.float64)
    pe_pred = np.asarray(pe_wave["pe_waveform_plot"], dtype=np.float64)
    band_low = np.asarray(pe_wave.get("pe_band_low", np.asarray([], dtype=np.float64)), dtype=np.float64)
    band_high = np.asarray(pe_wave.get("pe_band_high", np.asarray([], dtype=np.float64)), dtype=np.float64)

    lengths = [times.size, clean.size, noisy.size, pe_pred.size]
    if recon is not None:
        lengths.append(recon.size)
    has_band = bool(args.plot_pe_band) and band_low.size > 0 and band_high.size > 0
    if has_band:
        lengths += [band_low.size, band_high.size]
    L = min(lengths)

    times = times[:L]
    clean = clean[:L]
    noisy = noisy[:L]
    pe_pred = pe_pred[:L]
    if recon is not None:
        recon = recon[:L]
    if has_band:
        band_low = band_low[:L]
        band_high = band_high[:L]

    mask = select_time_window(times, args)
    fig, ax = plt.subplots(figsize=(10.0, 4.0))

    if bool(args.plot_measurement):
        ax.plot(
            times[mask], noisy[mask],
            lw=float(args.measurement_lw),
            label="Measurement",
            alpha=float(args.measurement_alpha),
            color=str(args.measurement_color),
            zorder=1,
        )

    if has_band:
        ax.fill_between(
            times[mask],
            band_low[mask],
            band_high[mask],
            alpha=float(args.pe_band_alpha),
            label="Matched-filter uncertainty band",
            color=str(args.mf_color),
            zorder=2,
        )

    # Draw the clean waveform first and thicker so it remains visible.
    ax.plot(
        times[mask], clean[mask],
        lw=float(args.clean_lw),
        label="Clean waveform",
        alpha=float(args.clean_alpha),
        color=str(args.clean_color),
        zorder=3,
    )

    if recon is not None:
        ax.plot(
            times[mask], recon[mask],
            lw=float(args.diffusion_lw),
            label="Diffusion model prediction",
            alpha=float(args.diffusion_alpha),
            color=str(args.diffusion_color),
            zorder=4,
        )

    ax.plot(
        times[mask], pe_pred[mask],
        lw=float(args.mf_lw),
        label="Matched-filter prediction",
        alpha=float(args.mf_alpha),
        color=str(args.mf_color),
        zorder=6,
    )

    fig.suptitle(build_plot_title(args, sample, pe, pe_wave))
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Strain")
    ax.grid(True, ls=":", alpha=0.5)

    if args.plot_t_min is not None or args.plot_t_max is not None:
        left = float(args.plot_t_min) if args.plot_t_min is not None else float(np.min(times[mask]))
        right = float(args.plot_t_max) if args.plot_t_max is not None else float(np.max(times[mask]))
        ax.set_xlim(left, right)

    if args.plot_y_min is not None or args.plot_y_max is not None:
        bottom = float(args.plot_y_min) if args.plot_y_min is not None else None
        top = float(args.plot_y_max) if args.plot_y_max is not None else None
        ax.set_ylim(bottom=bottom, top=top)

    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout(rect=[0, 0, 1, 0.95])

    out_name = str(args.visual_plot_name).strip() or "matched_filter_clean_comparison.png"
    root, ext = os.path.splitext(out_name)
    if ext == "":
        ext = ".png"
    out_png = os.path.join(case_dir, root + ext)
    fig.savefig(out_png, dpi=int(args.dpi), bbox_inches="tight")
    if args.save_pdf:
        fig.savefig(os.path.join(case_dir, root + ".pdf"), bbox_inches="tight")
    plt.close(fig)

def compute_diffusion_pe_band_coverage(sample: dict, diff: Optional[dict], pe_wave: Optional[dict], args) -> dict:
    """Measure how often the diffusion waveform lies inside the PE waveform band.

    The percentage is computed along the time axis. For each valid time sample,
    the diffusion prediction is counted as inside the band if:

        min(pe_band_low, pe_band_high) <= diffusion <= max(pe_band_low, pe_band_high)

    Two values are reported:
    - full: over the full shared waveform length
    - plot: over the same time window used in the waveform plot
    """
    empty = {
        "diffusion_inside_pe_band_fraction_full": float("nan"),
        "diffusion_inside_pe_band_percent_full": float("nan"),
        "diffusion_inside_pe_band_n_full": 0,
        "diffusion_inside_pe_band_fraction_plot": float("nan"),
        "diffusion_inside_pe_band_percent_plot": float("nan"),
        "diffusion_inside_pe_band_n_plot": 0,
    }

    if diff is None or pe_wave is None:
        return empty

    recon = np.asarray(diff.get("recon_td", np.asarray([], dtype=np.float64)), dtype=np.float64).reshape(-1)
    band_low = np.asarray(pe_wave.get("pe_band_low", np.asarray([], dtype=np.float64)), dtype=np.float64).reshape(-1)
    band_high = np.asarray(pe_wave.get("pe_band_high", np.asarray([], dtype=np.float64)), dtype=np.float64).reshape(-1)
    times = np.asarray(sample.get("times_sl", np.asarray([], dtype=np.float64)), dtype=np.float64).reshape(-1)

    L = int(min(recon.size, band_low.size, band_high.size, times.size))
    if L < 1:
        return empty

    recon = recon[:L]
    lo = np.minimum(band_low[:L], band_high[:L])
    hi = np.maximum(band_low[:L], band_high[:L])
    times = times[:L]

    valid = np.isfinite(recon) & np.isfinite(lo) & np.isfinite(hi)

    def _coverage(mask):
        m = np.asarray(mask, dtype=bool) & valid
        n = int(np.sum(m))
        if n <= 0:
            return float("nan"), float("nan"), 0
        inside = (recon[m] >= lo[m]) & (recon[m] <= hi[m])
        frac = float(np.mean(inside))
        return frac, 100.0 * frac, n

    full_mask = np.ones(L, dtype=bool)
    plot_mask = select_time_window(times, args)

    frac_full, pct_full, n_full = _coverage(full_mask)
    frac_plot, pct_plot, n_plot = _coverage(plot_mask)

    return {
        "diffusion_inside_pe_band_fraction_full": float(frac_full),
        "diffusion_inside_pe_band_percent_full": float(pct_full),
        "diffusion_inside_pe_band_n_full": int(n_full),
        "diffusion_inside_pe_band_fraction_plot": float(frac_plot),
        "diffusion_inside_pe_band_percent_plot": float(pct_plot),
        "diffusion_inside_pe_band_n_plot": int(n_plot),
    }


# -----------------------------------------------------------------------------
# Output metadata and runtime summaries
# -----------------------------------------------------------------------------
def write_column_descriptions(outdir: str) -> None:
    desc = {
        "idx": "Sample index in the input H5 dataset.",
        "true_m1": "True larger component mass stored in the H5 file.",
        "true_m2": "True smaller component mass stored in the H5 file.",
        "inj_snr": "Injected signal SNR stored in the H5 file, when available.",
        "match_noisy_clean": "PyCBC match between noisy measurement and clean signal.",
        "match_diffusion_clean": "PyCBC match between diffusion reconstruction and clean signal.",
        "pe_mass1_median": "Posterior median of mass1 from PyCBC Inference.",
        "pe_mass1_low": "Lower credible interval bound of mass1 from PyCBC Inference.",
        "pe_mass1_high": "Upper credible interval bound of mass1 from PyCBC Inference.",
        "pe_mass2_median": "Posterior median of mass2 from PyCBC Inference.",
        "pe_mass2_low": "Lower credible interval bound of mass2 from PyCBC Inference.",
        "pe_mass2_high": "Upper credible interval bound of mass2 from PyCBC Inference.",
        "match_pe_clean": "PyCBC match between the PE-generated waveform and clean signal.",
        "match_diffusion_pe": "PyCBC match between diffusion reconstruction and PE-generated waveform, when diffusion is enabled.",
        "diffusion_inside_pe_band_fraction_full": "Fraction of full shared waveform time samples where the diffusion prediction lies inside the matched-filter posterior waveform band.",
        "diffusion_inside_pe_band_percent_full": "Percentage of full shared waveform time samples where the diffusion prediction lies inside the matched-filter posterior waveform band.",
        "diffusion_inside_pe_band_n_full": "Number of valid full-waveform time samples used for diffusion-inside-band percentage.",
        "diffusion_inside_pe_band_fraction_plot": "Fraction of plotted-window time samples where the diffusion prediction lies inside the matched-filter posterior waveform band.",
        "diffusion_inside_pe_band_percent_plot": "Percentage of plotted-window time samples where the diffusion prediction lies inside the matched-filter posterior waveform band.",
        "diffusion_inside_pe_band_n_plot": "Number of valid plotted-window time samples used for diffusion-inside-band percentage.",
        "pe_band_status": "Status of the posterior-sample waveform uncertainty band.",
        "pe_band_m1_low": "mass1 lower credible interval.",
        "pe_band_m1_high": "mass1 upper credible interval.",
        "pe_band_m2_low": "mass2 lower credible interval.",
        "pe_band_m2_high": "mass2 upper credible interval.",
        "pe_band_n_used": "Number of posterior-sample waveforms used to build the uncertainty band.",
        "pe_waveform_source": "How the central PE waveform sample was chosen for plotting.",
        "runtime_pe_waveform_build_sec": "Wall-clock time to regenerate PE waveform and uncertainty band for plotting.",
        "runtime_diffusion_sec": "Wall-clock time for diffusion inference for this sample.",
        "runtime_pycbc_inference_sec": "Wall-clock time for PyCBC Inference for this sample.",
        "runtime_total_case_sec": "Total wall-clock time for the full case, including diffusion, PyCBC Inference, waveform regeneration, saving arrays, metrics, and plotting.",
    }
    save_json(desc, os.path.join(outdir, "column_descriptions.json"))


RUNTIME_METRIC_KEYS = [
    "runtime_diffusion_sec",
    "runtime_pycbc_inference_sec",
    "runtime_pe_waveform_build_sec",
    "diffusion_latency_sec",
    "pe_sampler_latency_sec",
    "pe_waveform_build_sec",
    "pe_total_latency_sec",
    "speedup_pe_total_over_diffusion",
    "runtime_total_case_sec",
]


def finite_float_array_from_rows(rows: Sequence[dict], key: str) -> np.ndarray:
    vals = []
    for row in rows:
        try:
            v = float(row.get(key, np.nan))
        except Exception:
            v = float("nan")
        if np.isfinite(v):
            vals.append(v)
    return np.asarray(vals, dtype=np.float64)


def summarize_float_array(x: np.ndarray) -> dict:
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {
            "n": 0,
            "mean_sec": float("nan"),
            "std_sec": float("nan"),
            "min_sec": float("nan"),
            "median_sec": float("nan"),
            "max_sec": float("nan"),
        }

    return {
        "n": int(x.size),
        "mean_sec": float(np.mean(x)),
        "std_sec": float(np.std(x, ddof=1)) if x.size > 1 else 0.0,
        "min_sec": float(np.min(x)),
        "median_sec": float(np.median(x)),
        "max_sec": float(np.max(x)),
    }


def write_runtime_summary(outdir: str, rows: Sequence[dict]) -> dict:
    summary = {
        "n_cases_total": int(len(rows)),
        "metrics": {},
        "note": "Means and standard deviations are computed over the selected cases in this run. Standard deviation uses ddof=1 when n > 1.",
    }

    csv_rows = []
    for key in RUNTIME_METRIC_KEYS:
        stats = summarize_float_array(finite_float_array_from_rows(rows, key))
        summary["metrics"][key] = stats
        csv_rows.append({"metric": key, **stats})

    save_json(summary, os.path.join(outdir, "runtime_summary.json"))

    csv_path = os.path.join(outdir, "runtime_summary.csv")
    fields = ["metric", "n", "mean_sec", "std_sec", "min_sec", "median_sec", "max_sec"]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in csv_rows:
            w.writerow({k: row.get(k, "") for k in fields})

    return summary


def plot_snr_match_summary(outdir: str, rows: Sequence[dict], args) -> str:
    """Save aggregate injected-SNR vs match-score scatter for diffusion and PE."""
    if bool(args.no_snr_match_plot) or not mode_enabled(args, "snr_match_plot"):
        return ""
    if rows is None or len(rows) == 0:
        return ""

    snr_diff = []
    match_diff = []
    snr_pe = []
    match_pe = []

    for row in rows:
        try:
            snr = float(row.get("inj_snr", np.nan))
        except Exception:
            snr = float("nan")

        try:
            md = float(row.get("match_diffusion_clean", np.nan))
        except Exception:
            md = float("nan")

        try:
            mp = float(row.get("match_pe_clean", np.nan))
        except Exception:
            mp = float("nan")

        if np.isfinite(snr) and np.isfinite(md):
            snr_diff.append(snr)
            match_diff.append(md)
        if np.isfinite(snr) and np.isfinite(mp):
            snr_pe.append(snr)
            match_pe.append(mp)

    if len(snr_diff) == 0 and len(snr_pe) == 0:
        return ""

    fig, ax = plt.subplots(figsize=(7.5, 5.0))

    if len(snr_diff) > 0:
        ax.scatter(
            np.asarray(snr_diff, dtype=np.float64),
            np.asarray(match_diff, dtype=np.float64),
            s=float(args.snr_match_marker_size),
            alpha=float(args.snr_match_alpha),
            label="Diffusion model",
            color="tab:orange",
            edgecolors="none",
        )

    if len(snr_pe) > 0:
        ax.scatter(
            np.asarray(snr_pe, dtype=np.float64),
            np.asarray(match_pe, dtype=np.float64),
            s=float(args.snr_match_marker_size),
            alpha=float(args.snr_match_alpha),
            label="Matched filtering",
            color="tab:blue",
            edgecolors="none",
        )

    ax.set_title(str(args.snr_match_title))
    ax.set_xlabel("Injected SNR")
    ax.set_ylabel("Match score")
    ax.grid(True, ls=":", alpha=0.45)
    ax.legend(frameon=False)

    y_vals = []
    y_vals += [float(v) for v in match_diff if np.isfinite(v)]
    y_vals += [float(v) for v in match_pe if np.isfinite(v)]
    if len(y_vals) > 0:
        ymin = max(0.0, min(y_vals) - 0.04)
        ymax = min(1.05, max(y_vals) + 0.04)
        if ymax <= ymin:
            ymin, ymax = 0.0, 1.05
        ax.set_ylim(ymin, ymax)

    fig.tight_layout()
    out_png = os.path.join(outdir, "snr_vs_match_score.png")
    fig.savefig(out_png, dpi=int(args.dpi), bbox_inches="tight")
    if args.save_pdf:
        fig.savefig(os.path.join(outdir, "snr_vs_match_score.pdf"), bbox_inches="tight")
    plt.close(fig)
    return out_png


# -----------------------------------------------------------------------------
# Accuracy and efficiency summaries
# -----------------------------------------------------------------------------
def finite_values_from_rows(rows: Sequence[dict], key: str) -> np.ndarray:
    vals = []
    for row in rows:
        try:
            v = float(row.get(key, np.nan))
        except Exception:
            v = float("nan")
        if np.isfinite(v):
            vals.append(v)
    return np.asarray(vals, dtype=np.float64)


def summarize_values(x: np.ndarray) -> dict:
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {
            "n_internal": 0,
            "mean": float("nan"),
            "se": float("nan"),
            "std": float("nan"),
            "median": float("nan"),
            "iqr": float("nan"),
            "p90": float("nan"),
            "p95": float("nan"),
            "min": float("nan"),
            "max": float("nan"),
        }

    std = float(np.std(x, ddof=1)) if x.size > 1 else 0.0
    if x.size > 1:
        q25, q75, p90, p95 = np.percentile(x, [25.0, 75.0, 90.0, 95.0])
    else:
        q25 = q75 = p90 = p95 = float(x[0])
    return {
        "n_internal": int(x.size),
        "mean": float(np.mean(x)),
        "se": float(std / np.sqrt(float(x.size))) if x.size > 0 else float("nan"),
        "std": std,
        "median": float(np.median(x)),
        "iqr": float(q75 - q25),
        "p90": float(p90),
        "p95": float(p95),
        "min": float(np.min(x)),
        "max": float(np.max(x)),
    }

def blank_if_nan(x):
    try:
        v = float(x)
    except Exception:
        return ""
    if not np.isfinite(v):
        return ""
    return v


def write_csv_rows(path: str, fieldnames: Sequence[str], rows: Sequence[dict]) -> None:
    ensure_dir(os.path.dirname(os.path.abspath(path)))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k, "") for k in fieldnames})


def mean_absolute_error(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    L = min(a.size, b.size)
    if L < 1:
        return float("nan")
    return float(np.mean(np.abs(a[:L] - b[:L])))


def normalized_mae(clean: np.ndarray, pred: np.ndarray) -> float:
    clean = np.asarray(clean, dtype=np.float64).reshape(-1)
    pred = np.asarray(pred, dtype=np.float64).reshape(-1)
    L = min(clean.size, pred.size)
    if L < 1:
        return float("nan")
    denom = float(np.mean(np.abs(clean[:L])))
    if not np.isfinite(denom) or denom <= 0.0:
        return float("nan")
    mae = mean_absolute_error(clean[:L], pred[:L])
    return float(mae / (denom + 1e-300))


def compute_diffusion_uncertainty_coverage(sample: dict, diff: Optional[dict], args) -> dict:
    empty = {
        "diffusion_coverage_fraction_full": float("nan"),
        "diffusion_coverage_percent_full": float("nan"),
        "diffusion_coverage_n_full": 0,
        "diffusion_coverage_fraction_plot": float("nan"),
        "diffusion_coverage_percent_plot": float("nan"),
        "diffusion_coverage_n_plot": 0,
        "diffusion_band_width_mean": float("nan"),
        "diffusion_band_width_median": float("nan"),
        "diffusion_band_width_max": float("nan"),
    }
    if diff is None:
        return empty

    clean = np.asarray(sample.get("clean_td", np.asarray([], dtype=np.float64)), dtype=np.float64).reshape(-1)
    times = np.asarray(sample.get("times_sl", np.asarray([], dtype=np.float64)), dtype=np.float64).reshape(-1)
    band_low = np.asarray(diff.get("recon_band_low", np.asarray([], dtype=np.float64)), dtype=np.float64).reshape(-1)
    band_high = np.asarray(diff.get("recon_band_high", np.asarray([], dtype=np.float64)), dtype=np.float64).reshape(-1)

    L = int(min(clean.size, times.size, band_low.size, band_high.size))
    if L < 1:
        return empty

    clean = clean[:L]
    times = times[:L]
    lo = np.minimum(band_low[:L], band_high[:L])
    hi = np.maximum(band_low[:L], band_high[:L])
    width = hi - lo
    valid = np.isfinite(clean) & np.isfinite(lo) & np.isfinite(hi)

    def _coverage(mask):
        m = np.asarray(mask, dtype=bool) & valid
        n = int(np.sum(m))
        if n <= 0:
            return float("nan"), float("nan"), 0
        inside = (clean[m] >= lo[m]) & (clean[m] <= hi[m])
        frac = float(np.mean(inside))
        return frac, 100.0 * frac, n

    full_mask = np.ones(L, dtype=bool)
    plot_mask = select_time_window(times, args)
    frac_full, pct_full, n_full = _coverage(full_mask)
    frac_plot, pct_plot, n_plot = _coverage(plot_mask)

    width_valid = width[valid]
    if width_valid.size > 0:
        bw_mean = float(np.mean(width_valid))
        bw_median = float(np.median(width_valid))
        bw_max = float(np.max(width_valid))
    else:
        bw_mean = float("nan")
        bw_median = float("nan")
        bw_max = float("nan")

    return {
        "diffusion_coverage_fraction_full": float(frac_full),
        "diffusion_coverage_percent_full": float(pct_full),
        "diffusion_coverage_n_full": int(n_full),
        "diffusion_coverage_fraction_plot": float(frac_plot),
        "diffusion_coverage_percent_plot": float(pct_plot),
        "diffusion_coverage_n_plot": int(n_plot),
        "diffusion_band_width_mean": float(bw_mean),
        "diffusion_band_width_median": float(bw_median),
        "diffusion_band_width_max": float(bw_max),
    }


def make_accuracy_table_row(rows: Sequence[dict], method: str, match_key: str, gain_key: Optional[str], mae_key: str, mae_norm_key: str, coverage_key: Optional[str]) -> dict:
    match_stats = summarize_values(finite_values_from_rows(rows, match_key))
    mae_stats = summarize_values(finite_values_from_rows(rows, mae_key))
    mae_norm_stats = summarize_values(finite_values_from_rows(rows, mae_norm_key))
    if gain_key:
        gain_stats = summarize_values(finite_values_from_rows(rows, gain_key))
    else:
        gain_stats = {"mean": float("nan"), "se": float("nan")}
    if coverage_key:
        cov_stats = summarize_values(finite_values_from_rows(rows, coverage_key))
    else:
        cov_stats = {"mean": float("nan"), "se": float("nan")}

    return {
        "method": method,
        "match_mean": blank_if_nan(match_stats["mean"]),
        "match_se": blank_if_nan(match_stats["se"]),
        "match_std": blank_if_nan(match_stats["std"]),
        "match_median": blank_if_nan(match_stats["median"]),
        "match_gain_mean": blank_if_nan(gain_stats["mean"]),
        "match_gain_se": blank_if_nan(gain_stats["se"]),
        "mae_mean": blank_if_nan(mae_stats["mean"]),
        "mae_se": blank_if_nan(mae_stats["se"]),
        "mae_norm_mean": blank_if_nan(mae_norm_stats["mean"]),
        "mae_norm_se": blank_if_nan(mae_norm_stats["se"]),
        "coverage_mean_percent": blank_if_nan(cov_stats["mean"]),
        "coverage_se_percent": blank_if_nan(cov_stats["se"]),
    }


def write_accuracy_outputs(outdir: str, rows: Sequence[dict], args) -> None:
    if not mode_enabled(args, "accuracy"):
        return

    per_fields = [
        "idx", "true_m1", "true_m2", "true_q", "true_chirp_mass", "inj_snr",
        "match_noisy_clean", "match_diffusion_clean", "match_pe_clean",
        "match_gain_diffusion", "match_gain_pe",
        "mae_noisy_clean", "mae_diffusion_clean", "mae_pe_clean",
        "mae_norm_noisy_clean", "mae_norm_diffusion_clean", "mae_norm_pe_clean",
        "diffusion_coverage_percent_full", "diffusion_coverage_percent_plot",
        "diffusion_band_width_mean", "diffusion_band_width_median", "diffusion_band_width_max",
    ]
    write_csv_rows(os.path.join(outdir, "accuracy_per_sample.csv"), per_fields, rows)

    table_fields = [
        "method",
        "match_mean", "match_se", "match_std", "match_median",
        "match_gain_mean", "match_gain_se",
        "mae_mean", "mae_se",
        "mae_norm_mean", "mae_norm_se",
        "coverage_mean_percent", "coverage_se_percent",
    ]
    table_rows = [
        make_accuracy_table_row(rows, "Noisy measurement", "match_noisy_clean", None, "mae_noisy_clean", "mae_norm_noisy_clean", None),
        make_accuracy_table_row(rows, "Diffusion model", "match_diffusion_clean", "match_gain_diffusion", "mae_diffusion_clean", "mae_norm_diffusion_clean", "diffusion_coverage_percent_plot"),
        make_accuracy_table_row(rows, "PyCBC Inference", "match_pe_clean", "match_gain_pe", "mae_pe_clean", "mae_norm_pe_clean", None),
    ]
    write_csv_rows(os.path.join(outdir, "accuracy_table_for_latex.csv"), table_fields, table_rows)

    summary = {
        "table_file": os.path.join(outdir, "accuracy_table_for_latex.csv"),
        "per_sample_file": os.path.join(outdir, "accuracy_per_sample.csv"),
        "coverage_note": "Diffusion coverage is the percentage of plotted-window time points where the clean waveform lies inside the diffusion min/max ensemble band.",
        "mae_norm_note": "Normalized MAE is MAE divided by mean absolute clean waveform amplitude for the same sample.",
        "internal_counts": {
            "noisy_match_n": int(summarize_values(finite_values_from_rows(rows, "match_noisy_clean"))["n_internal"]),
            "diffusion_match_n": int(summarize_values(finite_values_from_rows(rows, "match_diffusion_clean"))["n_internal"]),
            "pe_match_n": int(summarize_values(finite_values_from_rows(rows, "match_pe_clean"))["n_internal"]),
        },
    }
    save_json(summary, os.path.join(outdir, "accuracy_summary.json"))


def make_efficiency_table_row(rows: Sequence[dict], method: str, latency_key: str, speedup: float) -> dict:
    lat_stats = summarize_values(finite_values_from_rows(rows, latency_key))
    mean_latency = lat_stats["mean"]
    throughput = 3600.0 / mean_latency if np.isfinite(mean_latency) and mean_latency > 0.0 else float("nan")
    return {
        "method": method,
        "n_completed": int(lat_stats["n_internal"]),
        "latency_mean_sec": blank_if_nan(lat_stats["mean"]),
        "latency_se_sec": blank_if_nan(lat_stats["se"]),
        "latency_std_sec": blank_if_nan(lat_stats["std"]),
        "latency_median_sec": blank_if_nan(lat_stats["median"]),
        "latency_iqr_sec": blank_if_nan(lat_stats["iqr"]),
        "latency_p90_sec": blank_if_nan(lat_stats["p90"]),
        "latency_max_sec": blank_if_nan(lat_stats["max"]),
        "throughput_per_hour": blank_if_nan(throughput),
        "speedup_vs_diffusion": blank_if_nan(speedup),
    }

def write_efficiency_outputs(outdir: str, rows: Sequence[dict], args) -> None:
    if not mode_enabled(args, "efficiency"):
        return

    per_fields = [
        "idx", "true_m1", "true_m2", "true_q", "true_chirp_mass", "inj_snr",
        "diffusion_latency_sec", "pe_sampler_latency_sec", "pe_waveform_build_sec", "pe_total_latency_sec",
        "speedup_pe_total_over_diffusion",
        "match_noisy_clean", "match_diffusion_clean", "match_pe_clean",
        "match_gain_diffusion", "match_gain_pe",
        "match_gain_per_sec_diffusion", "match_gain_per_sec_pe",
        "pe_status", "pe_waveform_status",
    ]
    write_csv_rows(os.path.join(outdir, "efficiency_per_sample.csv"), per_fields, rows)

    diff_mean = summarize_values(finite_values_from_rows(rows, "diffusion_latency_sec"))["mean"]
    pe_mean = summarize_values(finite_values_from_rows(rows, "pe_total_latency_sec"))["mean"]
    if np.isfinite(diff_mean) and diff_mean > 0.0 and np.isfinite(pe_mean) and pe_mean > 0.0:
        pe_speedup = float(pe_mean / diff_mean)
    else:
        pe_speedup = float("nan")

    table_fields = [
        "method", "n_completed",
        "latency_mean_sec", "latency_se_sec", "latency_std_sec", "latency_median_sec", "latency_iqr_sec",
        "latency_p90_sec", "latency_max_sec",
        "throughput_per_hour", "speedup_vs_diffusion",
    ]
    table_rows = [
        make_efficiency_table_row(rows, "Diffusion model", "diffusion_latency_sec", 1.0),
        make_efficiency_table_row(rows, "PyCBC Inference", "pe_total_latency_sec", pe_speedup),
    ]
    write_csv_rows(os.path.join(outdir, "efficiency_table_for_latex.csv"), table_fields, table_rows)

    speedup_stats = summarize_values(finite_values_from_rows(rows, "speedup_pe_total_over_diffusion"))
    speedup_rows = [{
        "comparison": "PyCBC Inference / Diffusion model",
        "mean_speedup": blank_if_nan(speedup_stats["mean"]),
        "se_speedup": blank_if_nan(speedup_stats["se"]),
        "std_speedup": blank_if_nan(speedup_stats["std"]),
        "median_speedup": blank_if_nan(speedup_stats["median"]),
        "iqr_speedup": blank_if_nan(speedup_stats["iqr"]),
        "p90_speedup": blank_if_nan(speedup_stats["p90"]),
        "min_speedup": blank_if_nan(speedup_stats["min"]),
        "max_speedup": blank_if_nan(speedup_stats["max"]),
    }]
    write_csv_rows(
        os.path.join(outdir, "efficiency_speedup_table.csv"),
        ["comparison", "mean_speedup", "se_speedup", "std_speedup", "median_speedup", "iqr_speedup", "p90_speedup", "min_speedup", "max_speedup"],
        speedup_rows,
    )

    status_counts = {}
    for row in rows:
        status = str(row.get("pe_status", "")).strip() or "missing"
        status_counts[status] = int(status_counts.get(status, 0)) + 1

    summary = {
        "table_file": os.path.join(outdir, "efficiency_table_for_latex.csv"),
        "per_sample_file": os.path.join(outdir, "efficiency_per_sample.csv"),
        "speedup_file": os.path.join(outdir, "efficiency_speedup_table.csv"),
        "latency_note": "Diffusion latency is measured from sample preprocessing to diffusion reconstructed waveform. PyCBC total latency is PyCBC Inference stage plus posterior waveform regeneration.",
        "throughput_note": "Throughput is 3600 divided by mean latency in seconds.",
        "robust_stats_note": "Median, IQR, P90 and max are included because PyCBC nested-sampling runtimes can be heavy-tailed.",
        "pe_status_counts": status_counts,
        "internal_counts": {
            "diffusion_latency_n": int(summarize_values(finite_values_from_rows(rows, "diffusion_latency_sec"))["n_internal"]),
            "pe_latency_n": int(summarize_values(finite_values_from_rows(rows, "pe_total_latency_sec"))["n_internal"]),
        },
    }
    save_json(summary, os.path.join(outdir, "efficiency_summary.json"))


SUMMARY_FIELDS = [
    "idx",
    "true_m1",
    "true_m2",
    "true_q",
    "true_chirp_mass",
    "inj_snr",
    "match_noisy_clean",
    "match_diffusion_clean",
    "match_pe_clean",
    "match_diffusion_pe",
    "match_gain_diffusion",
    "match_gain_pe",
    "match_gain_per_sec_diffusion",
    "match_gain_per_sec_pe",
    "mae_noisy_clean",
    "mae_diffusion_clean",
    "mae_pe_clean",
    "mae_norm_noisy_clean",
    "mae_norm_diffusion_clean",
    "mae_norm_pe_clean",
    "diffusion_coverage_fraction_full",
    "diffusion_coverage_percent_full",
    "diffusion_coverage_n_full",
    "diffusion_coverage_fraction_plot",
    "diffusion_coverage_percent_plot",
    "diffusion_coverage_n_plot",
    "diffusion_band_width_mean",
    "diffusion_band_width_median",
    "diffusion_band_width_max",
    "diffusion_inside_pe_band_fraction_full",
    "diffusion_inside_pe_band_percent_full",
    "diffusion_inside_pe_band_n_full",
    "diffusion_inside_pe_band_fraction_plot",
    "diffusion_inside_pe_band_percent_plot",
    "diffusion_inside_pe_band_n_plot",
    "diffusion_latency_sec",
    "pe_sampler_latency_sec",
    "pe_waveform_build_sec",
    "pe_total_latency_sec",
    "speedup_pe_total_over_diffusion",
    "runtime_diffusion_sec",
    "runtime_pycbc_inference_sec",
    "runtime_pe_waveform_build_sec",
    "runtime_total_case_sec",
    "pe_status",
    "pe_returncode",
    "pe_error_hint",
    "pe_dir",
    "pe_config",
    "pe_frame",
    "pe_output_file",
    "pe_trigger_time",
    "posterior_read_ok",
    "posterior_error",
    "pe_posterior_plot",
    "pe_mass1_median",
    "pe_mass1_low",
    "pe_mass1_high",
    "pe_mass1_err_minus",
    "pe_mass1_err_plus",
    "pe_mass1_n_samples",
    "pe_mass2_median",
    "pe_mass2_low",
    "pe_mass2_high",
    "pe_mass2_err_minus",
    "pe_mass2_err_plus",
    "pe_mass2_n_samples",
    "pe_distance_median",
    "pe_distance_low",
    "pe_distance_high",
    "pe_distance_err_minus",
    "pe_distance_err_plus",
    "pe_distance_n_samples",
    "pe_delta_tc_median",
    "pe_delta_tc_low",
    "pe_delta_tc_high",
    "pe_delta_tc_err_minus",
    "pe_delta_tc_err_plus",
    "pe_delta_tc_n_samples",
    "pe_coa_phase_median",
    "pe_coa_phase_low",
    "pe_coa_phase_high",
    "pe_coa_phase_err_minus",
    "pe_coa_phase_err_plus",
    "pe_coa_phase_n_samples",
    "pe_waveform_status",
    "pe_waveform_source",
    "pe_waveform_sample_index",
    "pe_waveform_m1",
    "pe_waveform_m2",
    "pe_waveform_distance",
    "pe_waveform_coa_phase",
    "pe_waveform_delta_tc",
    "pe_waveform_target_idx",
    "pe_waveform_scale",
    "pe_band_status",
    "pe_band_array_status",
    "pe_band_n_requested",
    "pe_band_n_used",
    "pe_band_n_failed",
    "pe_band_q_low",
    "pe_band_q_high",
    "pe_band_m1_low",
    "pe_band_m1_high",
    "pe_band_m2_low",
    "pe_band_m2_high",
    "case_dir",
]

# -----------------------------------------------------------------------------
# Resume and balanced sample selection
# -----------------------------------------------------------------------------
def load_csv_rows(path: str) -> List[dict]:
    if not os.path.exists(path):
        return []
    with open(path, "r", newline="") as f:
        return [dict(row) for row in csv.DictReader(f)]


def row_idx(row: dict) -> Optional[int]:
    try:
        return int(float(row.get("idx", "")))
    except Exception:
        return None


def resume_row_completed(row: dict, args) -> bool:
    status = str(row.get("pe_status", "")).lower().strip()
    wave_status = str(row.get("pe_waveform_status", "")).lower().strip()
    if status != "completed" or wave_status != "ok":
        return False
    try:
        match_pe = float(row.get("match_pe_clean", np.nan))
    except Exception:
        match_pe = float("nan")
    if not np.isfinite(match_pe):
        return False
    if not bool(args.no_diffusion):
        try:
            match_diff = float(row.get("match_diffusion_clean", np.nan))
        except Exception:
            match_diff = float("nan")
        if not np.isfinite(match_diff):
            return False
    return True


def replace_row_for_idx(rows: List[dict], row: dict) -> List[dict]:
    idx = row_idx(row)
    if idx is None:
        rows.append(row)
        return rows
    out = [r for r in rows if row_idx(r) != idx]
    out.append(row)
    return out


def write_all_outputs_for_current_rows(outdir: str, summary_csv: str, rows: Sequence[dict], args) -> None:
    write_csv_rows(summary_csv, SUMMARY_FIELDS, rows)
    write_accuracy_outputs(outdir, rows, args)
    write_efficiency_outputs(outdir, rows, args)
    write_runtime_summary(outdir, rows)


def get_dataset_scalar_array(h5: h5py.File, keys: Sequence[str], n_total: int) -> np.ndarray:
    key = first_existing_key(h5, keys)
    out = np.full(int(n_total), np.nan, dtype=np.float64)
    if key is None:
        return out
    try:
        arr = np.asarray(h5[key][:], dtype=np.float64).reshape(-1)
        n = min(out.size, arr.size)
        out[:n] = arr[:n]
        return out
    except Exception:
        pass
    for i in range(int(n_total)):
        try:
            out[i] = safe_item(h5[key][i], default=np.nan)
        except Exception:
            out[i] = np.nan
    return out


def choose_balanced_indices(h5: h5py.File, args, n_total: int) -> List[int]:
    target_n = int(args.target_n) if int(args.target_n) > 0 else int(args.n_samples)
    target_n = max(1, min(target_n, int(n_total)))

    m1_raw = get_dataset_scalar_array(h5, ["mass1", "m1", "label_m1"], n_total)
    m2_raw = get_dataset_scalar_array(h5, ["mass2", "m2", "label_m2"], n_total)
    snr = get_dataset_scalar_array(h5, ["snr", "inj_snr", "target_snr"], n_total)

    hi = np.maximum(m1_raw, m2_raw)
    lo = np.minimum(m1_raw, m2_raw)
    total_mass = hi + lo
    q = lo / np.maximum(hi, 1e-300)

    ok = (
        np.isfinite(total_mass)
        & np.isfinite(q)
        & np.isfinite(snr)
        & (snr >= float(args.snr_min))
        & (snr <= float(args.snr_max))
        & (q >= float(args.q_min))
    )
    pool_all = np.where(ok)[0].astype(np.int64)
    if pool_all.size == 0:
        raise RuntimeError("Balanced selection found no samples after filtering.")

    snr_edges = np.linspace(float(args.snr_min), float(args.snr_max), int(args.snr_bins) + 1)
    if pool_all.size >= int(args.mass_bins):
        mass_edges = np.quantile(total_mass[pool_all], np.linspace(0.0, 1.0, int(args.mass_bins) + 1))
    else:
        mass_edges = np.linspace(np.nanmin(total_mass[pool_all]), np.nanmax(total_mass[pool_all]), int(args.mass_bins) + 1)
    if pool_all.size >= int(args.q_bins):
        q_edges = np.quantile(q[pool_all], np.linspace(0.0, 1.0, int(args.q_bins) + 1))
    else:
        q_edges = np.linspace(np.nanmin(q[pool_all]), np.nanmax(q[pool_all]), int(args.q_bins) + 1)

    mass_edges = np.maximum.accumulate(mass_edges)
    q_edges = np.maximum.accumulate(q_edges)
    for edges in (mass_edges, q_edges):
        for j in range(1, len(edges)):
            if edges[j] <= edges[j - 1]:
                edges[j] = edges[j - 1] + 1e-6

    rng = np.random.default_rng(int(args.seed))
    cells = []
    for si in range(int(args.snr_bins)):
        for mi in range(int(args.mass_bins)):
            for qi in range(int(args.q_bins)):
                s_lo, s_hi = snr_edges[si], snr_edges[si + 1]
                m_lo, m_hi = mass_edges[mi], mass_edges[mi + 1]
                q_lo, q_hi = q_edges[qi], q_edges[qi + 1]
                s_mask = (snr >= s_lo) & ((snr <= s_hi) if si == int(args.snr_bins) - 1 else (snr < s_hi))
                m_mask = (total_mass >= m_lo) & ((total_mass <= m_hi) if mi == int(args.mass_bins) - 1 else (total_mass < m_hi))
                q_mask = (q >= q_lo) & ((q <= q_hi) if qi == int(args.q_bins) - 1 else (q < q_hi))
                inds = np.where(ok & s_mask & m_mask & q_mask)[0].astype(np.int64)
                if inds.size == 0:
                    continue
                center = {
                    "snr": float(0.5 * (s_lo + s_hi)),
                    "total_mass": float(0.5 * (m_lo + m_hi)),
                    "q": float(0.5 * (q_lo + q_hi)),
                }
                cells.append((si, mi, qi, inds, center))

    if len(cells) == 0:
        raise RuntimeError("Balanced selection found no populated SNR/mass/q cells.")

    chosen = []
    chosen_set = set()
    summaries = []
    cell_order = np.arange(len(cells), dtype=np.int64)
    round_id = 0
    mass_scale = max(1e-6, float(np.nanstd(total_mass[pool_all])))
    q_scale = max(1e-6, float(np.nanstd(q[pool_all])))
    snr_scale = max(1e-6, (float(args.snr_max) - float(args.snr_min)) / max(1, int(args.snr_bins)))

    while len(chosen) < target_n:
        rng.shuffle(cell_order)
        progress = False
        for cell_idx in cell_order:
            si, mi, qi, inds, center = cells[int(cell_idx)]
            available = np.asarray([int(i) for i in inds if int(i) not in chosen_set], dtype=np.int64)
            if available.size == 0:
                continue
            d_snr = (snr[available] - center["snr"]) / snr_scale
            d_mass = (total_mass[available] - center["total_mass"]) / mass_scale
            d_q = (q[available] - center["q"]) / q_scale
            score = d_snr ** 2 + d_mass ** 2 + d_q ** 2
            pick = int(available[int(np.argmin(score))])
            chosen.append(pick)
            chosen_set.add(pick)
            summaries.append({
                "idx": pick,
                "round": int(round_id),
                "snr_bin": int(si),
                "mass_bin": int(mi),
                "q_bin": int(qi),
                "actual_snr": float(snr[pick]),
                "actual_total_mass": float(total_mass[pick]),
                "actual_q": float(q[pick]),
                "actual_m1": float(hi[pick]),
                "actual_m2": float(lo[pick]),
            })
            progress = True
            if len(chosen) >= target_n:
                break
        round_id += 1
        if not progress:
            break

    if len(chosen) < target_n:
        remaining = np.asarray([int(i) for i in pool_all if int(i) not in chosen_set], dtype=np.int64)
        if remaining.size > 0:
            need = min(target_n - len(chosen), remaining.size)
            extra = rng.choice(remaining, size=need, replace=False)
            for pick in extra:
                pick = int(pick)
                chosen.append(pick)
                chosen_set.add(pick)
                summaries.append({
                    "idx": pick,
                    "round": int(round_id),
                    "snr_bin": -1,
                    "mass_bin": -1,
                    "q_bin": -1,
                    "actual_snr": float(snr[pick]),
                    "actual_total_mass": float(total_mass[pick]),
                    "actual_q": float(q[pick]),
                    "actual_m1": float(hi[pick]),
                    "actual_m2": float(lo[pick]),
                })

    chosen = [int(i) for i in chosen[:target_n]]
    save_json({
        "selection": "balanced",
        "target_n": int(target_n),
        "selected_n": int(len(chosen)),
        "snr_range": [float(args.snr_min), float(args.snr_max)],
        "q_min": float(args.q_min),
        "snr_bins": int(args.snr_bins),
        "mass_bins": int(args.mass_bins),
        "q_bins": int(args.q_bins),
        "selected": summaries[:len(chosen)],
    }, os.path.join(args.outdir, "selected_indices_balanced_summary.json"))
    return chosen


def choose_indices(h5: h5py.File, args) -> List[int]:
    noisy_key = first_existing_key(h5, ["noisy", "noisy_signal", "measurement"])
    if noisy_key is None:
        raise KeyError("Could not find noisy dataset in H5")
    n_total = int(h5[noisy_key].shape[0])

    manual = parse_idx_list(args.idx_list)
    if manual is not None:
        return [int(i) for i in manual if 0 <= int(i) < n_total]

    if args.idx is not None:
        idx = int(args.idx)
        if idx < 0 or idx >= n_total:
            raise IndexError("--idx out of range for H5")
        return [idx]

    selected_path = os.path.join(args.outdir, "selected_indices.txt")
    if bool(args.resume) and os.path.exists(selected_path):
        with open(selected_path, "r") as f:
            prior = parse_idx_list(f.read())
        if prior:
            return [int(i) for i in prior if 0 <= int(i) < n_total]

    selection = str(args.selection).lower().strip()
    if selection == "balanced":
        idxs = choose_balanced_indices(h5, args, n_total)
        idxs = np.asarray(idxs, dtype=np.int64)
        return [int(i) for i in idxs]

    rng = np.random.default_rng(int(args.seed))
    n = min(int(args.n_samples), n_total)
    idxs = rng.choice(np.arange(n_total), size=n, replace=False)
    idxs = np.asarray(idxs, dtype=np.int64)
    idxs.sort()
    return [int(i) for i in idxs]

def run(args) -> None:
    require_pycbc()
    args.outdir = os.path.abspath(args.outdir)
    ensure_dir(args.outdir)
    write_column_descriptions(args.outdir)
    save_json(vars(args), os.path.join(args.outdir, "run_config.json"))

    diff_ctx = prepare_diffusion(args)
    summary_csv = os.path.join(args.outdir, "benchmarking_summary.csv")
    runtime_rows = load_csv_rows(summary_csv) if bool(args.resume) else []
    completed_by_idx = {}
    if bool(args.resume):
        for existing_row in runtime_rows:
            existing_idx = row_idx(existing_row)
            if existing_idx is not None and resume_row_completed(existing_row, args):
                completed_by_idx[int(existing_idx)] = existing_row

    with h5py.File(args.data, "r") as h5:
        idxs = choose_indices(h5, args)
        if len(idxs) == 0:
            raise RuntimeError("No valid indices selected.")

        selected_path = os.path.join(args.outdir, "selected_indices.txt")
        with open(selected_path, "w") as f:
            f.write(",".join(str(i) for i in idxs))

        iterable = maybe_iter(idxs, total=len(idxs), desc="cases", disable=args.no_tqdm)
        for idx in iterable:
            if bool(args.resume) and int(idx) in completed_by_idx and not bool(args.rerun_completed):
                print("[resume] skipping completed case_%06d" % int(idx))
                continue

            case_dir = os.path.join(args.outdir, "case_%06d" % int(idx))
            ensure_dir(case_dir)
            case_t0 = time.perf_counter()

            raw = read_raw_sample(h5, idx, args)
            diff = evaluate_diffusion_one(h5, idx, diff_ctx, args)
            sample = raw if diff is None else diff
            if diff is None:
                sample = raw
                sample["runtime_diffusion_sec"] = float("nan")

            pe = run_pycbc_inference_stage(sample, args, case_dir=case_dir)
            pe_wave = build_pe_waveform_prediction(sample, pe, args, case_dir=case_dir)

            clean = np.asarray(sample["clean_td"], dtype=np.float64)
            noisy = np.asarray(sample["noisy_td"], dtype=np.float64)
            P = np.asarray(sample["P_sl"], dtype=np.float64)
            fs = float(sample["fs"])
            f_low = float(sample["f_low"])

            match_noisy_clean = pycbc_match_score(clean, noisy, P, fs, f_low, args.psd_mode)
            match_pe_clean = float("nan")
            match_diffusion_pe = float("nan")
            if pe_wave is not None:
                pe_pred = np.asarray(pe_wave["pe_waveform_plot"], dtype=np.float64)
                match_pe_clean = pycbc_match_score(clean, pe_pred, P, fs, f_low, args.psd_mode)
            if diff is not None:
                recon = np.asarray(diff["recon_td"], dtype=np.float64)
                match_diffusion_clean = pycbc_match_score(clean, recon, P, fs, f_low, args.psd_mode)
                if pe_wave is not None:
                    match_diffusion_pe = pycbc_match_score(recon, np.asarray(pe_wave["pe_waveform_plot"], dtype=np.float64), P, fs, f_low, args.psd_mode)
            else:
                match_diffusion_clean = float("nan")

            mae_noisy_clean = mean_absolute_error(clean, noisy)
            mae_norm_noisy_clean = normalized_mae(clean, noisy)

            if diff is not None:
                recon = np.asarray(diff["recon_td"], dtype=np.float64)
                mae_diffusion_clean = mean_absolute_error(clean, recon)
                mae_norm_diffusion_clean = normalized_mae(clean, recon)
            else:
                mae_diffusion_clean = float("nan")
                mae_norm_diffusion_clean = float("nan")

            if pe_wave is not None:
                pe_pred = np.asarray(pe_wave["pe_waveform_plot"], dtype=np.float64)
                mae_pe_clean = mean_absolute_error(clean, pe_pred)
                mae_norm_pe_clean = normalized_mae(clean, pe_pred)
            else:
                mae_pe_clean = float("nan")
                mae_norm_pe_clean = float("nan")

            match_gain_diffusion = (match_diffusion_clean - match_noisy_clean) if (np.isfinite(match_diffusion_clean) and np.isfinite(match_noisy_clean)) else float("nan")
            match_gain_pe = (match_pe_clean - match_noisy_clean) if (np.isfinite(match_pe_clean) and np.isfinite(match_noisy_clean)) else float("nan")

            diffusion_latency_sec = float(sample.get("runtime_diffusion_sec", np.nan))
            pe_sampler_latency_sec = float(pe.get("runtime_pycbc_inference_sec", np.nan)) if pe is not None else float("nan")
            pe_waveform_build_sec = float(pe_wave.get("runtime_pe_waveform_build_sec", np.nan)) if pe_wave is not None else float("nan")
            pe_total_latency_sec = float("nan")
            pe_completed_ok = (
                pe is not None
                and str(pe.get("pe_status", "")).lower() == "completed"
                and pe_wave is not None
                and str(pe_wave.get("pe_waveform_status", "")).lower() == "ok"
                and np.isfinite(match_pe_clean)
            )
            if pe_completed_ok and np.isfinite(pe_sampler_latency_sec):
                pe_total_latency_sec = pe_sampler_latency_sec
                if np.isfinite(pe_waveform_build_sec):
                    pe_total_latency_sec += pe_waveform_build_sec

            speedup_pe_total_over_diffusion = float("nan")
            if np.isfinite(pe_total_latency_sec) and np.isfinite(diffusion_latency_sec) and diffusion_latency_sec > 0.0:
                speedup_pe_total_over_diffusion = float(pe_total_latency_sec / diffusion_latency_sec)

            match_gain_per_sec_diffusion = float("nan")
            if np.isfinite(match_gain_diffusion) and np.isfinite(diffusion_latency_sec) and diffusion_latency_sec > 0.0:
                match_gain_per_sec_diffusion = float(match_gain_diffusion / diffusion_latency_sec)

            match_gain_per_sec_pe = float("nan")
            if np.isfinite(match_gain_pe) and np.isfinite(pe_total_latency_sec) and pe_total_latency_sec > 0.0:
                match_gain_per_sec_pe = float(match_gain_pe / pe_total_latency_sec)

            diffusion_coverage = compute_diffusion_uncertainty_coverage(sample, diff, args)
            band_coverage = compute_diffusion_pe_band_coverage(sample, diff, pe_wave, args)

            np.savez_compressed(
                os.path.join(case_dir, "waveform_arrays.npz"),
                time=np.asarray(sample["times_sl"], dtype=np.float64),
                clean=np.asarray(clean, dtype=np.float64),
                noisy=np.asarray(noisy, dtype=np.float64),
                diffusion=np.asarray(diff["recon_td"], dtype=np.float64) if diff is not None else np.asarray([], dtype=np.float64),
                diffusion_band_low=np.asarray(diff["recon_band_low"], dtype=np.float64) if diff is not None else np.asarray([], dtype=np.float64),
                diffusion_band_high=np.asarray(diff["recon_band_high"], dtype=np.float64) if diff is not None else np.asarray([], dtype=np.float64),
                diffusion_stack=np.asarray(diff["recon_stack_td"], dtype=np.float64) if diff is not None and bool(args.save_diffusion_stack) else np.asarray([], dtype=np.float64),
                pe_prediction=np.asarray(pe_wave["pe_waveform_plot"], dtype=np.float64) if pe_wave is not None else np.asarray([], dtype=np.float64),
                pe_raw=np.asarray(pe_wave["pe_waveform_raw"], dtype=np.float64) if pe_wave is not None else np.asarray([], dtype=np.float64),
                pe_aligned=np.asarray(pe_wave["pe_waveform_aligned"], dtype=np.float64) if pe_wave is not None else np.asarray([], dtype=np.float64),
                pe_band_low=np.asarray(pe_wave["pe_band_low"], dtype=np.float64) if pe_wave is not None else np.asarray([], dtype=np.float64),
                pe_band_high=np.asarray(pe_wave["pe_band_high"], dtype=np.float64) if pe_wave is not None else np.asarray([], dtype=np.float64),
                pe_low_waveform=np.asarray(pe_wave["pe_low_waveform_plot"], dtype=np.float64) if pe_wave is not None else np.asarray([], dtype=np.float64),
                pe_high_waveform=np.asarray(pe_wave["pe_high_waveform_plot"], dtype=np.float64) if pe_wave is not None else np.asarray([], dtype=np.float64),
            )

            if pe_wave is not None:
                plot_pycbc_inference_waveform_case(case_dir, sample, diff, pe, pe_wave, args)

            row = {
                "idx": int(idx),
                "true_m1": sample["m1"],
                "true_m2": sample["m2"],
                "true_q": sample["q"],
                "true_chirp_mass": sample["chirp_mass"],
                "inj_snr": sample["inj_snr"],
                "match_noisy_clean": match_noisy_clean,
                "match_diffusion_clean": match_diffusion_clean,
                "match_pe_clean": match_pe_clean,
                "match_diffusion_pe": match_diffusion_pe,
                "match_gain_diffusion": match_gain_diffusion,
                "match_gain_pe": match_gain_pe,
                "match_gain_per_sec_diffusion": match_gain_per_sec_diffusion,
                "match_gain_per_sec_pe": match_gain_per_sec_pe,
                "mae_noisy_clean": mae_noisy_clean,
                "mae_diffusion_clean": mae_diffusion_clean,
                "mae_pe_clean": mae_pe_clean,
                "mae_norm_noisy_clean": mae_norm_noisy_clean,
                "mae_norm_diffusion_clean": mae_norm_diffusion_clean,
                "mae_norm_pe_clean": mae_norm_pe_clean,
                **diffusion_coverage,
                **band_coverage,
                "diffusion_latency_sec": diffusion_latency_sec,
                "pe_sampler_latency_sec": pe_sampler_latency_sec,
                "pe_waveform_build_sec": pe_waveform_build_sec,
                "pe_total_latency_sec": pe_total_latency_sec,
                "speedup_pe_total_over_diffusion": speedup_pe_total_over_diffusion,
                "runtime_diffusion_sec": sample.get("runtime_diffusion_sec", np.nan),
                "runtime_total_case_sec": float(time.perf_counter() - case_t0),
                "case_dir": case_dir,
            }
            if pe is not None:
                for k, v in pe.items():
                    if k in SUMMARY_FIELDS:
                        row[k] = v
            if pe_wave is not None:
                for k, v in pe_wave.items():
                    if k in SUMMARY_FIELDS and not isinstance(v, np.ndarray):
                        row[k] = v
            runtime_rows = replace_row_for_idx(runtime_rows, dict(row))
            write_csv_rows(summary_csv, SUMMARY_FIELDS, runtime_rows)
            if bool(args.write_tables_each_case):
                write_all_outputs_for_current_rows(args.outdir, summary_csv, runtime_rows, args)

    write_accuracy_outputs(args.outdir, runtime_rows, args)
    write_efficiency_outputs(args.outdir, runtime_rows, args)

    runtime_summary = write_runtime_summary(args.outdir, runtime_rows)
    total_stats = runtime_summary.get("metrics", {}).get("runtime_total_case_sec", {})
    if int(total_stats.get("n", 0)) > 0:
        print(
            "[runtime] total case time = %.3f +/- %.3f sec over n=%d"
            % (
                float(total_stats.get("mean_sec", np.nan)),
                float(total_stats.get("std_sec", np.nan)),
                int(total_stats.get("n", 0)),
            )
        )
    snr_plot_path = plot_snr_match_summary(args.outdir, runtime_rows, args)
    if snr_plot_path:
        print("[done] SNR plot -> %s" % snr_plot_path)

    if mode_enabled(args, "accuracy"):
        print("[done] accuracy table -> %s" % os.path.join(args.outdir, "accuracy_table_for_latex.csv"))
    if mode_enabled(args, "efficiency"):
        print("[done] efficiency table -> %s" % os.path.join(args.outdir, "efficiency_table_for_latex.csv"))

    print("[done] runtime -> %s" % os.path.join(args.outdir, "runtime_summary.csv"))
    print("[done] summary -> %s" % summary_csv)
    print("[done] outdir  -> %s" % args.outdir)


# -----------------------------------------------------------------------------
# Command-line interface
# -----------------------------------------------------------------------------

def parse_args():
    ap = argparse.ArgumentParser("GW benchmarking harness using PyCBC Inference matched-filter evaluation.")

    ap.add_argument("--data", required=True, type=str, help="Path to dataset_test.h5")
    ap.add_argument("--ckpt", type=str, default=None, help="Path to diffusion checkpoint")
    ap.add_argument("--outdir", type=str, default=DEFAULT_OUTDIR)
    ap.add_argument("--model_dir", type=str, default=DEFAULT_MODEL_DIR, help="Directory containing model.py for diffusion inference")
    ap.add_argument(
        "--modes",
        type=str,
        default="visual_plot",
        help="Comma-separated modes to run. Current modes: visual_plot, snr_match_plot, accuracy, efficiency. Use all to enable all modes.",
    )

    ap.add_argument("--idx", type=int, default=None)
    ap.add_argument("--idx_list", type=str, default=None, help="Comma-separated indices, e.g. 12,158,431")
    ap.add_argument("--n_samples", type=int, default=3)
    ap.add_argument("--selection", type=str, default="random", choices=["random", "balanced"], help="Sample-selection strategy when --idx and --idx_list are not provided.")
    ap.add_argument("--target_n", type=int, default=0, help="Target number of selected samples for --selection balanced. If 0, uses --n_samples.")
    ap.add_argument("--snr_min", type=float, default=10.0, help="Minimum injected SNR for balanced selection.")
    ap.add_argument("--snr_max", type=float, default=30.0, help="Maximum injected SNR for balanced selection.")
    ap.add_argument("--snr_bins", type=int, default=4, help="Number of SNR bins for balanced selection.")
    ap.add_argument("--mass_bins", type=int, default=3, help="Number of total-mass bins for balanced selection.")
    ap.add_argument("--q_bins", type=int, default=3, help="Number of mass-ratio bins for balanced selection.")
    ap.add_argument("--q_min", type=float, default=0.35, help="Minimum q=min(m1,m2)/max(m1,m2) for balanced selection.")
    ap.add_argument("--resume", action="store_true", help="Skip already completed cases in benchmarking_summary.csv and keep writing outputs.")
    ap.add_argument("--rerun_completed", action="store_true", help="With --resume, rerun completed cases instead of skipping them.")
    ap.add_argument("--write_tables_each_case", action="store_true", help="Rewrite summary, accuracy, efficiency and runtime tables after every case.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no_tqdm", action="store_true")

    ap.add_argument("--include_diffusion", dest="no_diffusion", action="store_false", help="Run diffusion inference. Default is off.")
    ap.add_argument("--no_diffusion", dest="no_diffusion", action="store_true", help="Skip diffusion inference.")
    ap.set_defaults(no_diffusion=True)
    ap.add_argument("--device", type=str, default=None, choices=[None, "cuda", "cpu"])
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--t0", type=int, default=800)
    ap.add_argument("--schedule", type=str, default="cosine", choices=["linear", "cosine"])
    ap.add_argument("--init", type=str, default="y2t", choices=["noise", "y2t"])
    ap.add_argument("--n_avg", type=int, default=16)
    ap.add_argument("--save_diffusion_stack", action="store_true", help="Save the full diffusion ensemble stack inside waveform_arrays.npz. Default is off to save disk space.")
    ap.add_argument("--selfcond_ema", type=float, default=0.95)
    ap.add_argument("--eta_lowt", type=float, default=0.0)
    ap.add_argument("--eta_tcut", type=int, default=100)
    ap.add_argument("--sigma_mode", type=str, default="std", choices=["std", "mad", "fixed"])
    ap.add_argument("--sigma_fixed", type=float, default=1.0)
    ap.add_argument("--clamp_inputs", type=float, default=None)
    ap.add_argument("--meta_stats", type=str, default=None)
    ap.add_argument("--plot_clean_td", type=str, default="raw", choices=["raw", "filt"])

    ap.add_argument("--sampling_rate", type=float, default=None)
    ap.add_argument("--f_low", type=float, default=None)
    ap.add_argument("--detector", type=str, default="H1")
    ap.add_argument("--approximant", type=str, default="SEOBNRv4", help="Approximant used for regenerated plotting waveform.")
    ap.add_argument("--pe_approximant", type=str, default="SEOBNRv4_ROM", help="Approximant used inside PyCBC Inference likelihood. Prefer frequency-domain approximants such as SEOBNRv4_ROM.")
    ap.add_argument("--template_distance", type=float, default=410.0)
    ap.add_argument("--spin1z", type=float, default=0.0)
    ap.add_argument("--spin2z", type=float, default=0.0)
    ap.add_argument("--ra", type=float, default=0.0)
    ap.add_argument("--dec", type=float, default=0.0)
    ap.add_argument("--polarization", type=float, default=0.0)
    ap.add_argument("--inclination", type=float, default=0.0)
    ap.add_argument("--coa_phase", type=float, default=0.0)
    ap.add_argument("--psd_mode", type=str, default="aligo", choices=["dataset", "aligo"])

    ap.add_argument("--pe_write_config_only", action="store_true", help="Write event.gwf and pe.ini but do not run pycbc_inference.")
    ap.add_argument("--pe_force", action="store_true", help="Pass --force to pycbc_inference.")
    ap.add_argument("--pe_timeout_sec", type=float, default=0.0, help="Timeout for each PyCBC Inference subprocess. Use 0 to disable.")
    ap.add_argument("--pe_channel", type=str, default="H1:STRAIN")
    ap.add_argument("--pe_gps_start", type=float, default=1000000000.0)
    ap.add_argument("--pe_model", type=str, default="gaussian_noise")
    ap.add_argument("--pe_sampler", type=str, default="ultranest")
    ap.add_argument("--pe_nprocesses", type=int, default=4)
    ap.add_argument("--pe_omp_threads", type=int, default=1)
    ap.add_argument("--pe_variable_params", type=str, default="mass1,mass2,delta_tc,distance,coa_phase")
    ap.add_argument(
        "--pe_mass_order_constraint",
        dest="pe_mass_order_constraint",
        action="store_true",
        default=False,
        help="Add hard mass ordering constraint mass1 >= mass2. Default is off because UltraNest can fail when constraints return -inf.",
    )
    ap.add_argument(
        "--no_pe_mass_order_constraint",
        dest="pe_mass_order_constraint",
        action="store_false",
        help="Disable hard mass ordering constraint.",
    )
    ap.add_argument("--pe_mass_prior_mode", type=str, default="full", choices=["full", "around_true", "manual"])
    ap.add_argument("--pe_mass_prior_width", type=float, default=10.0)
    ap.add_argument("--pe_m1_center", type=float, default=None)
    ap.add_argument("--pe_m2_center", type=float, default=None)
    ap.add_argument("--pe_m1_min", type=float, default=10.0)
    ap.add_argument("--pe_m1_max", type=float, default=90.0)
    ap.add_argument("--pe_m2_min", type=float, default=10.0)
    ap.add_argument("--pe_m2_max", type=float, default=90.0)
    ap.add_argument("--pe_delta_tc_window", type=float, default=0.03)
    ap.add_argument("--pe_distance_min", type=float, default=10.0)
    ap.add_argument("--pe_distance_max", type=float, default=5000.0)
    ap.add_argument("--pe_f_ref", type=float, default=20.0)
    ap.add_argument("--pe_strain_high_pass", type=float, default=15.0)
    ap.add_argument("--pe_pad_data", type=float, default=0.0)
    ap.add_argument("--pe_ci_low", type=float, default=5.0)
    ap.add_argument("--pe_ci_high", type=float, default=95.0)
    ap.add_argument("--pe_no_posterior_plot", action="store_true")
    ap.add_argument(
        "--pe_plot_scale_to",
        type=str,
        default="clean_snr",
        choices=["clean_snr", "noisy_snr", "clean", "noisy", "none"],
        help=(
            "Scale PE-generated waveform for plotting. "
            "clean_snr matches the clean waveform's PSD-weighted PyCBC norm, "
            "which is closest to the dataset generation convention. "
            "clean and noisy keep the older least-squares time-domain scaling."
        ),
    )
    ap.add_argument("--no_pe_uncertainty_band", action="store_true", help="Do not plot the posterior waveform band around the PE prediction.")
    ap.add_argument("--pe_band_alpha", type=float, default=0.18, help="Alpha value for the PE waveform uncertainty band.")
    ap.add_argument("--pe_band_nsamples", type=int, default=50, help="Number of posterior samples used to build the waveform uncertainty band.")
    ap.add_argument("--pe_band_ci_low", type=float, default=5.0, help="Lower percentile for the posterior waveform band.")
    ap.add_argument("--pe_band_ci_high", type=float, default=95.0, help="Upper percentile for the posterior waveform band.")

    ap.add_argument("--pe_nlive", type=int, default=300)
    ap.add_argument("--pe_dlogz", type=float, default=0.5)
    ap.add_argument("--pe_nwalkers", type=int, default=100)
    ap.add_argument("--pe_ntemps", type=int, default=10)
    ap.add_argument("--pe_effective_nsamples", type=int, default=500)
    ap.add_argument("--pe_checkpoint_interval", type=int, default=1000)
    ap.add_argument("--pe_max_samples_per_chain", type=int, default=1000)

    ap.add_argument("--plot_t_min", type=float, default=-1.0)
    ap.add_argument("--plot_t_max", type=float, default=0.05)
    ap.add_argument("--plot_y_min", type=float, default=None)
    ap.add_argument("--plot_y_max", type=float, default=None)
    ap.add_argument("--plot_measurement", action="store_true", help="Include noisy measurement line. Default is off.")
    ap.add_argument("--plot_diffusion", action="store_true", help="Include diffusion prediction in visual plots. Default is off.")
    ap.add_argument("--plot_pe_band", action="store_true", help="Include the PE posterior waveform band in visual plots. Default is off.")
    ap.add_argument("--visual_plot_name", type=str, default="matched_filter_clean_comparison.png")
    ap.add_argument("--plot_title", type=str, default="")
    ap.add_argument("--title_include_pe", action="store_true", default=False)
    ap.add_argument("--no_title_include_pe", dest="title_include_pe", action="store_false")
    ap.add_argument("--clean_color", type=str, default="black")
    ap.add_argument("--mf_color", type=str, default="tab:blue")
    ap.add_argument("--diffusion_color", type=str, default="tab:orange")
    ap.add_argument("--measurement_color", type=str, default="tab:green")
    ap.add_argument("--clean_lw", type=float, default=2.8)
    ap.add_argument("--mf_lw", type=float, default=1.35)
    ap.add_argument("--diffusion_lw", type=float, default=1.5)
    ap.add_argument("--measurement_lw", type=float, default=0.9)
    ap.add_argument("--clean_alpha", type=float, default=0.85)
    ap.add_argument("--mf_alpha", type=float, default=0.98)
    ap.add_argument("--diffusion_alpha", type=float, default=0.90)
    ap.add_argument("--measurement_alpha", type=float, default=0.45)
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--save_pdf", action="store_true")
    ap.add_argument("--no_snr_match_plot", action="store_true", help="Do not save the aggregate SNR vs match-score scatter plot.")
    ap.add_argument("--snr_match_title", type=str, default="SNR dependence of matched filtering vs diffusion")
    ap.add_argument("--snr_match_marker_size", type=float, default=42.0)
    ap.add_argument("--snr_match_alpha", type=float, default=0.85)

    args = ap.parse_args()

    valid_modes = {"visual_plot", "snr_match_plot", "accuracy", "efficiency", "all"}
    bad_modes = [m for m in get_modes(args) if m not in valid_modes]
    if bad_modes:
        ap.error("Unknown --modes value(s): %s" % ",".join(bad_modes))
    if not args.no_diffusion and args.ckpt is None:
        ap.error("--ckpt is required when --include_diffusion is used")
    if args.pe_mass_prior_mode == "manual" and (args.pe_m1_center is None or args.pe_m2_center is None):
        ap.error("--pe_mass_prior_mode manual requires --pe_m1_center and --pe_m2_center")
    if not PYCBC_AVAILABLE:
        ap.error("PyCBC is not available. Run this script in WSL with pycbc installed.")
    if args.snr_bins < 1 or args.mass_bins < 1 or args.q_bins < 1:
        ap.error("--snr_bins, --mass_bins and --q_bins must all be >= 1")
    if args.snr_max <= args.snr_min:
        ap.error("--snr_max must be larger than --snr_min")
    if args.pe_timeout_sec is not None and float(args.pe_timeout_sec) <= 0.0:
        args.pe_timeout_sec = None
    args.outdir = os.path.abspath(args.outdir)

    return args


# -----------------------------------------------------------------------------
# Entry point
# -----------------------------------------------------------------------------

def main():
    args = parse_args()
    run(args)


if __name__ == "__main__":
    main()

