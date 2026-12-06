#!/usr/bin/env python3
"""Glitch metrics and plotting for paired GW datasets."""

# -----------------------------------------------------------------------------
# Imports
# -----------------------------------------------------------------------------

import argparse
import csv
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


# -----------------------------------------------------------------------------
# Project imports
# -----------------------------------------------------------------------------

_THIS_DIR = Path(__file__).resolve().parent
_REPO_SRC = _THIS_DIR.parent
_CORE_DIR = _REPO_SRC / "core"
if str(_CORE_DIR) not in sys.path:
    sys.path.insert(0, str(_CORE_DIR))

from model import UNet1D, CustomDiffusion


# -----------------------------------------------------------------------------
# Optional dependencies
# -----------------------------------------------------------------------------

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
    from statsmodels.nonparametric.smoothers_lowess import lowess as statsmodels_lowess
    _HAS_STATSMODELS_LOWESS = True
except Exception:
    statsmodels_lowess = None
    _HAS_STATSMODELS_LOWESS = False


# -----------------------------------------------------------------------------
# Metric columns and logging state
# -----------------------------------------------------------------------------

BAR_NO_COL = "no_global_match_recon"
BAR_GL_COL = "gl_global_match_recon"
PENALTY_COL = "match_penalty_recon"
MAE_NO_COL = "no_win_mae_recon"
MAE_GL_COL = "gl_win_mae_recon"
MAE_DELTA_COL = "d_win_mae_recon"

_LOG_QUIET = False
_LOG_VERBOSE = False


def _set_log_flags(args) -> None:
    global _LOG_QUIET, _LOG_VERBOSE
    _LOG_QUIET = bool(getattr(args, "quiet", False))
    _LOG_VERBOSE = bool(getattr(args, "verbose", False))


def _log(msg: str, verbose_only: bool = False) -> None:
    if _LOG_QUIET:
        return
    if verbose_only and not _LOG_VERBOSE:
        return
    print(str(msg))


def _resolve_path(path):
    if path is None:
        return None
    return str(Path(path).expanduser().resolve())


# -----------------------------------------------------------------------------
# General utilities
# -----------------------------------------------------------------------------

def set_seed(seed: int = 1234):
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _to_numpy(x):
    return np.asarray(x, dtype=np.float64)


def _ensure_dir(p):
    if p:
        Path(p).expanduser().mkdir(parents=True, exist_ok=True)


def _append_csv_row(path: str, fieldnames, row: dict):
    _ensure_dir(os.path.dirname(os.path.abspath(path)))
    exists = os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        if not exists:
            w.writeheader()
        w.writerow(row)


def _parse_idx_list(s: str):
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


def _mad_std(x: np.ndarray) -> float:
    x64 = np.asarray(x, dtype=np.float64)
    return 1.4826 * np.median(np.abs(x64 - np.median(x64))) + 1e-24


def _safe_item(x, default=np.nan):
    try:
        return float(np.array(x).item())
    except Exception:
        return float(default)


def _decode_h5_str(x):
    try:
        if isinstance(x, (bytes, np.bytes_)):
            return x.decode("utf-8", errors="ignore")
        if isinstance(x, str):
            return x
        a = np.array(x)
        if a.shape == ():
            v = a.item()
            if isinstance(v, (bytes, np.bytes_)):
                return v.decode("utf-8", errors="ignore")
            if isinstance(v, str):
                return v
        return str(x)
    except Exception:
        return ""


def _as_int_if_finite(x, default=-1):
    try:
        xf = float(np.array(x).item())
        if np.isfinite(xf):
            return int(round(xf))
    except Exception:
        pass
    return int(default)


def _rfftfreq(n, fs):
    return np.fft.rfftfreq(n, d=1.0 / fs)


def _interp_psd_to_length(P, L_tgt, fs):
    P = _to_numpy(P).reshape(-1)
    k_tgt = L_tgt // 2 + 1
    if P.shape[-1] == k_tgt:
        return P
    k_src = P.shape[-1]
    l_src = (k_src - 1) * 2
    f_src = _rfftfreq(l_src, fs)
    f_tgt = _rfftfreq(L_tgt, fs)
    return np.interp(f_tgt, f_src, P, left=P[0], right=P[-1])


def _load_mask_or_lengths(f: h5py.File, idx: int, L: int, pad_side: str = "left"):
    if "mask" in f:
        try:
            m = np.asarray(f["mask"][idx], dtype=np.float32).reshape(-1)
            if m.size == L:
                return m
        except Exception:
            pass

    if "lengths" in f:
        try:
            ln = int(np.array(f["lengths"][idx]).item())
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


def _mask_to_slice(mask: np.ndarray):
    mask = np.asarray(mask, dtype=np.float32).reshape(-1)
    idxs = np.where(mask > 0.5)[0]
    if idxs.size == 0:
        return slice(0, mask.size)
    return slice(int(idxs[0]), int(idxs[-1]) + 1)


def _mae(a, b):
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    L = min(a.size, b.size)
    if L < 1:
        return float("nan")
    return float(np.mean(np.abs(a[:L] - b[:L])))


# -----------------------------------------------------------------------------
# Glitch metadata and window construction
# -----------------------------------------------------------------------------

def _read_glitch_meta_list(h5: h5py.File, idx: int):
    if "glitch_meta_json" not in h5:
        return None
    try:
        s = _decode_h5_str(h5["glitch_meta_json"][idx])
        if not s:
            return []
        meta = json.loads(s)
        if isinstance(meta, dict):
            return [meta]
        if isinstance(meta, list):
            return meta
        return []
    except Exception:
        return []


def _union_spans_from_meta_list(meta_list, win_sigma=6.0):
    spans = []
    if not meta_list:
        return spans
    for m in meta_list:
        try:
            t0 = float(m.get("t0", np.nan))
            st = float(m.get("sigma_t", np.nan))
        except Exception:
            continue
        if not np.isfinite(t0) or not np.isfinite(st) or st <= 0:
            continue
        lo = float(t0 - float(win_sigma) * st)
        hi = float(t0 + float(win_sigma) * st)
        if hi < lo:
            lo, hi = hi, lo
        spans.append((lo, hi))
    return spans


def _infer_spans_from_glitch_waveform(x_axis, g_td, thr_frac=0.2, min_len=2):
    x_axis = np.asarray(x_axis, dtype=np.float64).reshape(-1)
    g = np.asarray(g_td, dtype=np.float64).reshape(-1)
    L = min(x_axis.size, g.size)
    if L < 8:
        return []
    x_axis = x_axis[:L]
    g = g[:L]
    a = np.abs(g)
    m = float(np.max(a))
    if not np.isfinite(m) or m <= 0:
        return []
    thr = float(thr_frac) * m
    on = (a >= thr).astype(np.int8)
    idxs = np.where(on > 0)[0]
    if idxs.size == 0:
        return []
    spans = []
    start = int(idxs[0])
    prev = int(idxs[0])
    for j in idxs[1:]:
        j = int(j)
        if j == prev + 1:
            prev = j
            continue
        if (prev - start + 1) >= int(min_len):
            spans.append((float(x_axis[start]), float(x_axis[prev])))
        start = j
        prev = j
    if (prev - start + 1) >= int(min_len):
        spans.append((float(x_axis[start]), float(x_axis[prev])))
    spans2 = []
    for lo, hi in spans:
        if hi < lo:
            lo, hi = hi, lo
        spans2.append((lo, hi))
    return spans2


def _build_window_mask_from_spans(times, spans):
    times = np.asarray(times, dtype=np.float64).reshape(-1)
    mask = np.zeros(times.size, dtype=bool)
    for lo, hi in spans:
        if not np.isfinite(lo) or not np.isfinite(hi):
            continue
        if hi < lo:
            lo, hi = hi, lo
        mask |= ((times >= lo) & (times <= hi))
    return mask


def _load_glitch_window_mask(with_f: h5py.File, idx: int, sl, times_sl, glitch_win_sigma: float, glitch_thr_frac: float):
    times_sl = np.asarray(times_sl, dtype=np.float64).reshape(-1)
    L = times_sl.size

    if "glitch_mask" in with_f:
        try:
            gm = np.asarray(with_f["glitch_mask"][idx], dtype=np.float32).reshape(-1)
            full_len = np.asarray(with_f["noisy"][idx]).reshape(-1).size
            if gm.size == full_len:
                gm = gm[sl]
            if gm.size == L:
                out = gm > 0.5
                if np.any(out):
                    return out
        except Exception:
            pass

    if ("glitch_union_t_start" in with_f) and ("glitch_union_t_end" in with_f):
        try:
            t0 = float(np.array(with_f["glitch_union_t_start"][idx]).item())
            t1 = float(np.array(with_f["glitch_union_t_end"][idx]).item())
            if np.isfinite(t0) and np.isfinite(t1):
                if t1 < t0:
                    t0, t1 = t1, t0
                out = (times_sl >= t0) & (times_sl <= t1)
                if np.any(out):
                    return out
        except Exception:
            pass

    meta_list = _read_glitch_meta_list(with_f, idx)
    spans = _union_spans_from_meta_list(meta_list, win_sigma=float(glitch_win_sigma))
    if len(spans) > 0:
        out = _build_window_mask_from_spans(times_sl, spans)
        if np.any(out):
            return out

    if "glitch" in with_f:
        try:
            g = np.asarray(with_f["glitch"][idx], dtype=np.float64).reshape(-1)
            full_len = np.asarray(with_f["noisy"][idx]).reshape(-1).size
            if g.size == full_len:
                g = g[sl]
            if g.size == L:
                spans = _infer_spans_from_glitch_waveform(times_sl, g, thr_frac=float(glitch_thr_frac))
                if len(spans) > 0:
                    out = _build_window_mask_from_spans(times_sl, spans)
                    if np.any(out):
                        return out
        except Exception:
            pass

    return np.zeros(L, dtype=bool)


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

    return np.fft.irfft(Yw, n=L), dict(
        df=float(df),
        psd_min=float(np.nanmin(P)),
        psd_max=float(np.nanmax(P)),
        frac_psd_bad=float(np.mean(bad)),
        frac_bins_killed=float(np.mean(kill)),
    )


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


def _kill_mask_from_psd(P, L, fs, f_low):
    P = np.asarray(P, dtype=np.float64).reshape(-1)
    freqs = _rfftfreq(L, fs)
    bad = (~np.isfinite(P)) | (P <= 0.0)
    low = freqs < float(f_low)
    kill = bad | low
    return freqs, bad, low, kill


def _blend_recon_with_noisy_on_killed_bins(recon_td, noisy_td, P, fs, f_low):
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


def _find_meta_stats_path(ckpt_path: str, override: str = None):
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
    raise KeyError("Missing meta dataset '%s' (after alias or case-ins resolution)." % key)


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
        x_t = (
            a_bar_sqrt[t_prev].view(1, 1, 1) * x0_hat
            + one_minus_a_bar_sqrt[t_prev].view(1, 1, 1) * eps_hat
        )

        if (eta_lowt is not None) and (float(eta_lowt) > 0.0) and (t <= int(eta_tcut)):
            x_t = x_t + float(eta_lowt) * torch.randn_like(x_t)

        x0_sc = float(selfcond_ema) * x0_sc + (1.0 - float(selfcond_ema)) * x0_hat.detach()

    return x_t.view(-1).detach().cpu().numpy()


# -----------------------------------------------------------------------------
# Paired dataset mapping
# -----------------------------------------------------------------------------

def _pair_key_from_file(h5: h5py.File, idx: int):
    pair_id = _as_int_if_finite(h5["pair_id"][idx], default=idx) if "pair_id" in h5 else int(idx)
    orig_idx = _as_int_if_finite(h5["orig_idx"][idx], default=idx) if "orig_idx" in h5 else int(idx)
    return pair_id, orig_idx


def _build_pair_mapping(no_f: h5py.File, gl_f: h5py.File):
    no_map = {}
    gl_map = {}
    for i in range(int(no_f["noisy"].shape[0])):
        no_map[_pair_key_from_file(no_f, i)] = i
    for i in range(int(gl_f["noisy"].shape[0])):
        gl_map[_pair_key_from_file(gl_f, i)] = i
    common = [k for k in gl_map.keys() if k in no_map]
    common.sort(key=lambda t: (t[0], t[1]))
    return [(k, no_map[k], gl_map[k]) for k in common]


# -----------------------------------------------------------------------------
# Per-sample inference and evaluation
# -----------------------------------------------------------------------------

def evaluate_one(h5: h5py.File, idx: int, model, diffusion, args_in, preproc, device, amp_enabled, args, meta_mean, meta_std, sca_keys, return_plot_extras=False):
    noisy = np.asarray(h5["noisy"][idx], dtype=np.float64).reshape(-1)
    clean = np.asarray(h5["signal"][idx], dtype=np.float64).reshape(-1) if "signal" in h5 else None
    noise_raw = np.asarray(h5["noise"][idx], dtype=np.float64).reshape(-1) if "noise" in h5 else None
    times = np.asarray(h5["times"][idx], dtype=np.float64).reshape(-1) if "times" in h5 else None

    fs_attr = float(h5.attrs.get("sampling_rate", 4096.0))
    f_low_attr = float(h5.attrs.get("f_lower", 20.0))
    fs = float(h5.attrs.get("sampling_rate", fs_attr))
    f_low = _safe_item(h5["psd_f_lower"][idx], default=f_low_attr) if "psd_f_lower" in h5 else f_low_attr

    m1 = _safe_item(h5["mass1"][idx]) if "mass1" in h5 else float("nan")
    m2 = _safe_item(h5["mass2"][idx]) if "mass2" in h5 else float("nan")
    inj_snr = _safe_item(h5["snr"][idx]) if "snr" in h5 else float("nan")
    if "q" in h5:
        q = _safe_item(h5["q"][idx])
    else:
        q = (m1 / m2) if np.isfinite(m1) and np.isfinite(m2) and m2 != 0 else float("nan")
    chirp_mass = _safe_item(h5["chirp_mass"][idx]) if "chirp_mass" in h5 else float("nan")

    if "psd_model" in h5:
        P = np.asarray(h5["psd_model"][idx], dtype=np.float64).reshape(-1)
    elif "psd" in h5:
        P = np.asarray(h5["psd"][idx], dtype=np.float64).reshape(-1)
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
    times_sl = times[sl] if (times is not None and times.size == noisy.size) else (np.arange(noisy_sl.size, dtype=np.float64) / fs)

    P_sl = _interp_psd_to_length(P, noisy_sl.size, fs)
    whiten_scale = str(preproc.get("whiten_scale", "none"))
    if whiten_scale not in ("none", "sqrt_4df"):
        whiten_scale = "none"

    noisy_w, _ = whiten_with_psd_safe(noisy_sl, P_sl, fs=fs, f_low=f_low, scale=whiten_scale)
    clean_w = None
    if clean_sl is not None:
        clean_w, _ = whiten_with_psd_safe(clean_sl, P_sl, fs=fs, f_low=f_low, scale=whiten_scale)
    noise_w = None
    if noise_sl is not None:
        noise_w, _ = whiten_with_psd_safe(noise_sl, P_sl, fs=fs, f_low=f_low, scale=whiten_scale)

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
        f_median_raw, _ = _read_f_median_scalar(h5, idx, preferred_keys=sca_keys)
        meta_asmb = np.asarray([f_median_raw], dtype=np.float32)
        meta_asmb = np.nan_to_num(meta_asmb, nan=0.0, posinf=0.0, neginf=0.0)
        if meta_mean is not None and meta_std is not None:
            meta_vec = (meta_asmb - meta_mean) / (meta_std + 1e-8)
        else:
            meta_vec = meta_asmb
        meta_t = torch.from_numpy(meta_vec[None]).to(device).float()
        fft_channels = meta_t.view(1, 1, 1).expand(-1, -1, L)
        cond = torch.cat([y_t, fft_channels], dim=1)
    else:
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
    noisy_td_filt = unwhiten_with_psd_safe(noisy_w, P_sl, fs=fs, f_low=f_low, scale=whiten_scale)
    clean_td_filt = None
    if clean_sl is not None:
        clean_w_dbg, _ = whiten_with_psd_safe(clean_sl, P_sl, fs=fs, f_low=f_low, scale=whiten_scale)
        clean_td_filt = unwhiten_with_psd_safe(clean_w_dbg, P_sl, fs=fs, f_low=f_low, scale=whiten_scale)
    recon_td_blend = _blend_recon_with_noisy_on_killed_bins(recon_td, noisy_sl, P_sl, fs, f_low)

    td_mode = str(args.plot_clean_td).lower().strip()
    if td_mode == "raw":
        td_clean_ref = clean_sl
        td_noisy_ref = noisy_sl
        td_recon_ref = recon_td_blend
    else:
        td_clean_ref = clean_td_filt if clean_td_filt is not None else clean_sl
        td_noisy_ref = noisy_td_filt
        td_recon_ref = recon_td

    unc_lo = None
    unc_hi = None
    if bool(return_plot_extras) and int(stack_norm.shape[0]) >= 2:
        td_members = []
        for member_norm in stack_norm:
            member_w = np.asarray(member_norm, dtype=np.float64) * sigma
            member_td = unwhiten_with_psd_safe(
                member_w, P_sl, fs=fs, f_low=f_low, scale=whiten_scale
            )
            if td_mode == "raw":
                member_td = _blend_recon_with_noisy_on_killed_bins(
                    member_td, noisy_sl, P_sl, fs, f_low
                )
            td_members.append(np.asarray(member_td, dtype=np.float64))
        td_stack = np.stack(td_members, axis=0)
        unc_lo = np.min(td_stack, axis=0).astype(np.float64)
        unc_hi = np.max(td_stack, axis=0).astype(np.float64)

    result = {
        "idx": int(idx),
        "slice": sl,
        "times_sl": np.asarray(times_sl, dtype=np.float64),
        "clean_td": np.asarray(td_clean_ref, dtype=np.float64) if td_clean_ref is not None else None,
        "noisy_td": np.asarray(td_noisy_ref, dtype=np.float64),
        "recon_td": np.asarray(td_recon_ref, dtype=np.float64),
        "P_sl": np.asarray(P_sl, dtype=np.float64),
        "fs": float(fs),
        "f_low": float(f_low),
        "m1": float(m1),
        "m2": float(m2),
        "q": float(q),
        "chirp_mass": float(chirp_mass),
        "inj_snr": float(inj_snr),
    }
    if bool(return_plot_extras):
        result["unc_lo"] = unc_lo
        result["unc_hi"] = unc_hi
    return result


# -----------------------------------------------------------------------------
# Plotting utilities
# -----------------------------------------------------------------------------

def ensure_dir(path):
    _ensure_dir(path)


PLOT_NO_COLOR = "royalblue"
PLOT_GL_COLOR = "tab:red"
PLOT_DERIVED_COLOR = "forestgreen"
PLOT_SCATTER_COLOR = "royalblue"
PLOT_TREND_COLOR = "tab:red"
PLOT_EDGE_COLOR = "black"
PLOT_EDGE_WIDTH = 0.8

_PAPER_STYLE_ACTIVE = False
_SAVE_FORMATS = ("png",)
_HIDE_TITLES = False
_HEATMAP_CMAP = "viridis"
_HEATMAP_VMIN = 0.0
_HEATMAP_VMAX = 1.0
_HIST_BAR_WIDTH_FRAC = 1.0


def _parse_save_formats(value):
    text = "png" if value is None else str(value).strip().lower()
    formats = []
    for item in text.split(","):
        item = item.strip().lstrip(".")
        if not item:
            continue
        if item not in ("png", "pdf"):
            raise ValueError("Unsupported save format: %s. Use png and/or pdf." % item)
        if item not in formats:
            formats.append(item)
    if not formats:
        formats = ["png"]
    return tuple(formats)


def _configure_plot_runtime(args):
    global _PAPER_STYLE_ACTIVE
    global _SAVE_FORMATS
    global _HIDE_TITLES
    global _HEATMAP_CMAP
    global _HEATMAP_VMIN
    global _HEATMAP_VMAX
    global _HIST_BAR_WIDTH_FRAC

    _PAPER_STYLE_ACTIVE = bool(getattr(args, "paper_style", False))
    _SAVE_FORMATS = _parse_save_formats(getattr(args, "save_formats", "png"))
    _HIDE_TITLES = bool(getattr(args, "hide_titles", False))
    _HEATMAP_CMAP = str(getattr(args, "heatmap_cmap", "viridis"))
    _HEATMAP_VMIN = float(getattr(args, "heatmap_vmin", 0.0))
    _HEATMAP_VMAX = float(getattr(args, "heatmap_vmax", 1.0))
    _HIST_BAR_WIDTH_FRAC = float(getattr(args, "hist_bar_width_frac", 0.92))

    if _HEATMAP_VMAX <= _HEATMAP_VMIN:
        raise ValueError("heatmap-vmax must be larger than heatmap-vmin")
    if not (0.0 < _HIST_BAR_WIDTH_FRAC <= 1.0):
        raise ValueError("hist-bar-width-frac must satisfy 0 < value <= 1")

    if _PAPER_STYLE_ACTIVE:
        plt.rcParams.update({
            "font.family": "DejaVu Sans",
            "mathtext.fontset": "dejavusans",
            "font.size": 10.5,
            "axes.titlesize": 13.0,
            "axes.titleweight": "normal",
            "axes.labelsize": 12.0,
            "axes.linewidth": 1.0,
            "xtick.labelsize": 10.5,
            "ytick.labelsize": 10.5,
            "legend.fontsize": 10.0,
            "legend.frameon": False,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.major.size": 5.0,
            "ytick.major.size": 5.0,
            "xtick.minor.size": 3.0,
            "ytick.minor.size": 3.0,
            "xtick.major.width": 0.9,
            "ytick.major.width": 0.9,
            "xtick.minor.width": 0.7,
            "ytick.minor.width": 0.7,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        })


def _figure_size(kind="standard"):
    if not _PAPER_STYLE_ACTIVE:
        return (8.0, 6.0) if kind == "heatmap" else (8.0, 5.0)
    if kind == "heatmap":
        return (7.4, 6.2)
    return (7.2, 4.8)


def _set_axes_title(ax, title):
    if not _HIDE_TITLES:
        ax.set_title(title, pad=10.0 if _PAPER_STYLE_ACTIVE else None)


def _style_axes(ax, grid_axis="y", minor_ticks=True):
    if not _PAPER_STYLE_ACTIVE:
        if grid_axis is not None:
            ax.grid(axis=grid_axis, alpha=0.25, zorder=0)
        return

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(1.0)
    ax.spines["bottom"].set_linewidth(1.0)
    ax.tick_params(axis="both", which="both", direction="in")
    if minor_ticks:
        ax.minorticks_on()
    if grid_axis is not None:
        ax.grid(
            axis=grid_axis,
            color="0.86",
            linestyle="-",
            linewidth=0.7,
            alpha=0.75,
            zorder=0,
        )


def _save_figure(fig, outpath, dpi):
    base = Path(outpath)
    if base.suffix:
        base = base.with_suffix("")
    for fmt in _SAVE_FORMATS:
        target = base.with_suffix("." + fmt)
        fig.savefig(
            target,
            dpi=int(dpi),
            bbox_inches="tight",
            facecolor="white",
        )


def clean_type_combo(value):
    if pd.isna(value):
        return "Unknown"
    text = str(value).strip()
    if text in ("Chirplet + Sine Gaussian", "Sine Gaussian + Chirplet"):
        return "Mixed"
    return text


def _parse_float_edges(value, default_edges):
    if value is None:
        if default_edges is None:
            raise ValueError("No bin edges were provided.")
        edges = list(default_edges)
    elif isinstance(value, (list, tuple, np.ndarray)):
        edges = [float(v) for v in value]
    else:
        text = str(value).strip()
        if text == "":
            if default_edges is None:
                raise ValueError("No bin edges were provided.")
            edges = list(default_edges)
        elif (":" in text) and ("," not in text):
            parts = [part.strip() for part in text.split(":") if part.strip()]
            if len(parts) != 3:
                raise ValueError("Colon bin format must be start:end:step, for example 10:30:1")
            start = float(parts[0])
            end = float(parts[1])
            step = float(parts[2])
            if step <= 0.0:
                raise ValueError("Bin step must be positive.")
            if end <= start:
                raise ValueError("Bin end must be larger than bin start.")
            edges = list(np.arange(start, end + 0.5 * step, step, dtype=float))
            if len(edges) == 0 or edges[0] != start:
                edges = [start] + edges
            if edges[-1] < end:
                edges.append(end)
            if edges[-1] > end and np.isclose(edges[-1], end, rtol=0.0, atol=1e-9):
                edges[-1] = end
            elif edges[-1] > end:
                edges[-1] = end
        else:
            edges = [float(part.strip()) for part in text.split(",") if part.strip()]

    if len(edges) < 2:
        raise ValueError("Bin edges need at least two values.")

    edges = np.asarray(edges, dtype=float)
    if not np.all(np.isfinite(edges)):
        raise ValueError("Bin edges must all be finite numbers.")
    if np.any(np.diff(edges) <= 0):
        raise ValueError("Bin edges must be strictly increasing.")
    return edges


def _parse_percentile_range(value):
    if value is None:
        return None
    text = str(value).strip().lower()
    if text in ("", "none", "off", "false", "no"):
        return None
    text = text.replace(":", ",").replace("-", ",")
    parts = [part.strip() for part in text.split(",") if part.strip()]
    if len(parts) != 2:
        raise ValueError("Percentile range must be 'low,high' or 'none'.")
    lo = float(parts[0])
    hi = float(parts[1])
    if hi < lo:
        lo, hi = hi, lo
    if lo < 0.0 or hi > 100.0 or hi <= lo:
        raise ValueError("Percentiles must satisfy 0 <= low < high <= 100.")
    return lo, hi



def _compute_spread_band(values, center_value, band_style="std", band_percentiles=None):
    values = np.asarray(values, dtype=float).reshape(-1)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return np.nan, np.nan

    band_style = str(band_style).lower().strip()
    if band_style in ("", "none", "off", "false", "no"):
        return np.nan, np.nan

    if band_style == "std":
        if values.size <= 1:
            return float(center_value), float(center_value)
        std = float(np.std(values, ddof=1))
        return float(center_value) - std, float(center_value) + std

    if band_style == "percentile":
        pr = _parse_percentile_range(band_percentiles)
        if pr is None:
            pr = (16.0, 84.0)
        lo, hi = np.nanpercentile(values, [pr[0], pr[1]])
        return float(lo), float(hi)

    raise ValueError("Unknown band style: %s" % str(band_style))


def _build_binned_curve(x, y, bin_edges, stat="median", band_style="std", band_percentiles=None):
    x = np.asarray(x, dtype=float).reshape(-1)
    y = np.asarray(y, dtype=float).reshape(-1)
    edges = np.asarray(bin_edges, dtype=float)

    centers = []
    trend = []
    band_lo = []
    band_hi = []

    stat = str(stat).lower().strip()

    for left, right in zip(edges[:-1], edges[1:]):
        if right == edges[-1]:
            mask = (x >= left) & (x <= right)
        else:
            mask = (x >= left) & (x < right)

        x_bin = x[mask]
        y_bin = y[mask]
        if y_bin.size == 0:
            continue

        center_x = float(np.median(x_bin))
        if stat == "mean":
            center_y = float(np.mean(y_bin))
        else:
            center_y = float(np.median(y_bin))

        lo, hi = _compute_spread_band(
            y_bin,
            center_y,
            band_style=band_style,
            band_percentiles=band_percentiles,
        )

        centers.append(center_x)
        trend.append(center_y)
        band_lo.append(lo)
        band_hi.append(hi)

    return (
        np.asarray(centers, dtype=float),
        np.asarray(trend, dtype=float),
        np.asarray(band_lo, dtype=float),
        np.asarray(band_hi, dtype=float),
    )


def _build_rolling_curve(
    x,
    y,
    x_min,
    x_max,
    window_half_width=2.0,
    step=0.25,
    stat="median",
    band_style="percentile",
    band_percentiles=None,
    min_count=5,
):
    x = np.asarray(x, dtype=float).reshape(-1)
    y = np.asarray(y, dtype=float).reshape(-1)
    if step <= 0.0:
        raise ValueError("Rolling step must be positive.")
    if window_half_width <= 0.0:
        raise ValueError("Rolling half-width must be positive.")

    centers = np.arange(float(x_min), float(x_max) + 0.5 * float(step), float(step), dtype=float)
    stat = str(stat).lower().strip()

    trend = []
    band_lo = []
    band_hi = []
    valid_centers = []

    for center in centers:
        mask = np.abs(x - center) <= float(window_half_width)
        y_win = y[mask]
        if y_win.size < int(min_count):
            continue

        if stat == "mean":
            center_y = float(np.mean(y_win))
        else:
            center_y = float(np.median(y_win))

        lo, hi = _compute_spread_band(
            y_win,
            center_y,
            band_style=band_style,
            band_percentiles=band_percentiles,
        )

        valid_centers.append(float(center))
        trend.append(center_y)
        band_lo.append(lo)
        band_hi.append(hi)

    return (
        np.asarray(valid_centers, dtype=float),
        np.asarray(trend, dtype=float),
        np.asarray(band_lo, dtype=float),
        np.asarray(band_hi, dtype=float),
    )


def _build_lowess_curve(
    x,
    y,
    x_min,
    x_max,
    step=0.25,
    lowess_frac=0.30,
    lowess_it=2,
    band_style="percentile",
    band_percentiles=None,
    band_half_width=2.0,
    min_count=5,
):
    x = np.asarray(x, dtype=float).reshape(-1)
    y = np.asarray(y, dtype=float).reshape(-1)
    if step <= 0.0:
        raise ValueError("LOWESS step must be positive.")

    if not _HAS_STATSMODELS_LOWESS:
        _log("[warn] statsmodels LOWESS missing; using rolling median")
        return _build_rolling_curve(
            x,
            y,
            x_min=x_min,
            x_max=x_max,
            window_half_width=band_half_width,
            step=step,
            stat="median",
            band_style=band_style,
            band_percentiles=band_percentiles,
            min_count=min_count,
        )

    order = np.argsort(x)
    x_sorted = x[order]
    y_sorted = y[order]
    y_lowess = statsmodels_lowess(y_sorted, x_sorted, frac=float(lowess_frac), it=int(lowess_it), return_sorted=False)

    x_grid = np.arange(float(x_min), float(x_max) + 0.5 * float(step), float(step), dtype=float)
    y_grid = np.interp(x_grid, x_sorted, y_lowess)

    band_lo = []
    band_hi = []
    for center, center_y in zip(x_grid, y_grid):
        mask = np.abs(x - center) <= float(band_half_width)
        y_win = y[mask]
        if y_win.size < int(min_count):
            band_lo.append(np.nan)
            band_hi.append(np.nan)
            continue
        lo, hi = _compute_spread_band(
            y_win,
            center_y,
            band_style=band_style,
            band_percentiles=band_percentiles,
        )
        band_lo.append(lo)
        band_hi.append(hi)

    return (
        np.asarray(x_grid, dtype=float),
        np.asarray(y_grid, dtype=float),
        np.asarray(band_lo, dtype=float),
        np.asarray(band_hi, dtype=float),
    )


def _filter_xy_for_plot(x, y, percentile_range=None, plot_frac=1.0, random_seed=1234):
    x = np.asarray(x, dtype=float).reshape(-1)
    y = np.asarray(y, dtype=float).reshape(-1)
    valid = np.isfinite(x) & np.isfinite(y)
    x = x[valid]
    y = y[valid]

    pr = _parse_percentile_range(percentile_range)
    if pr is not None and y.size > 0:
        y_lo, y_hi = np.nanpercentile(y, [pr[0], pr[1]])
        keep = (y >= y_lo) & (y <= y_hi)
        x = x[keep]
        y = y[keep]

    frac = float(plot_frac)
    if frac <= 0.0 or frac > 1.0:
        raise ValueError("plot fraction must satisfy 0 < frac <= 1.")
    if frac < 1.0 and x.size > 0:
        rng = np.random.default_rng(int(random_seed))
        n_keep = max(1, int(round(frac * x.size)))
        idx = rng.choice(np.arange(x.size), size=n_keep, replace=False)
        idx.sort()
        x = x[idx]
        y = y[idx]

    return x, y


def _interp_trend_y(x_values, trend_x, trend_y):
    x_values = np.asarray(x_values, dtype=float).reshape(-1)
    trend_x = np.asarray(trend_x, dtype=float).reshape(-1)
    trend_y = np.asarray(trend_y, dtype=float).reshape(-1)

    ok = np.isfinite(trend_x) & np.isfinite(trend_y)
    trend_x = trend_x[ok]
    trend_y = trend_y[ok]
    if trend_x.size < 2:
        return np.full_like(x_values, np.nan, dtype=float)

    order = np.argsort(trend_x)
    trend_x = trend_x[order]
    trend_y = trend_y[order]

    unique_x, unique_idx = np.unique(trend_x, return_index=True)
    unique_y = trend_y[unique_idx]
    if unique_x.size < 2:
        return np.full_like(x_values, np.nan, dtype=float)

    return np.interp(x_values, unique_x, unique_y, left=np.nan, right=np.nan)


def _clip_scatter_to_trend(
    x_scatter,
    y_scatter,
    x_fit,
    y_fit,
    trend_x,
    trend_y,
    band_lo,
    band_hi,
    mode="none",
    factor=2.0,
):
    """Clip only the visible scatter points relative to the fitted trend.

    This does not change the trend fit. It is only a display control to reduce
    outlying points that make the relationship hard to see.
    """
    x_scatter = np.asarray(x_scatter, dtype=float).reshape(-1)
    y_scatter = np.asarray(y_scatter, dtype=float).reshape(-1)
    x_fit = np.asarray(x_fit, dtype=float).reshape(-1)
    y_fit = np.asarray(y_fit, dtype=float).reshape(-1)

    mode = str(mode).lower().strip()
    if mode in ("", "none", "off", "false", "no"):
        return x_scatter, y_scatter, 0, int(x_scatter.size)

    if x_scatter.size == 0 or trend_x is None or np.asarray(trend_x).size < 2:
        return x_scatter, y_scatter, 0, int(x_scatter.size)

    factor = float(factor)
    if factor <= 0.0 or not np.isfinite(factor):
        return x_scatter, y_scatter, 0, int(x_scatter.size)

    y_trend_scatter = _interp_trend_y(x_scatter, trend_x, trend_y)
    keep = np.isfinite(y_trend_scatter) & np.isfinite(y_scatter)

    if mode == "trend_band":
        band_lo = np.asarray(band_lo, dtype=float).reshape(-1)
        band_hi = np.asarray(band_hi, dtype=float).reshape(-1)
        lo_i = _interp_trend_y(x_scatter, trend_x, band_lo)
        hi_i = _interp_trend_y(x_scatter, trend_x, band_hi)
        ok_band = np.isfinite(lo_i) & np.isfinite(hi_i)
        lower = y_trend_scatter - factor * np.maximum(y_trend_scatter - lo_i, 0.0)
        upper = y_trend_scatter + factor * np.maximum(hi_i - y_trend_scatter, 0.0)
        keep &= ok_band & (y_scatter >= lower) & (y_scatter <= upper)
    elif mode == "residual_mad":
        y_trend_fit = _interp_trend_y(x_fit, trend_x, trend_y)
        ok_fit = np.isfinite(y_fit) & np.isfinite(y_trend_fit)
        if np.sum(ok_fit) < 3:
            return x_scatter, y_scatter, 0, int(x_scatter.size)
        residual_fit = y_fit[ok_fit] - y_trend_fit[ok_fit]
        residual_center = float(np.nanmedian(residual_fit))
        mad = float(1.4826 * np.nanmedian(np.abs(residual_fit - residual_center)))
        if (not np.isfinite(mad)) or mad <= 0.0:
            mad = float(np.nanstd(residual_fit, ddof=1))
        if (not np.isfinite(mad)) or mad <= 0.0:
            return x_scatter, y_scatter, 0, int(x_scatter.size)
        residual_scatter = y_scatter - y_trend_scatter
        keep &= np.abs(residual_scatter - residual_center) <= factor * mad
    else:
        raise ValueError("Unknown scatter clip mode: %s" % str(mode))

    removed = int(x_scatter.size - np.sum(keep))
    return x_scatter[keep], y_scatter[keep], removed, int(x_scatter.size)


def _bin_labels_from_edges(edges):
    labels = []
    for left, right in zip(edges[:-1], edges[1:]):
        labels.append("%g-%g" % (float(left), float(right)))
    return labels


def _auto_edges_from_series(values, n_bins, fallback_min=0.0, fallback_max=1.0):
    arr = np.asarray(values, dtype=float).reshape(-1)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        lo = float(fallback_min)
        hi = float(fallback_max)
    else:
        lo = float(np.nanmin(arr))
        hi = float(np.nanmax(arr))

    if (not np.isfinite(lo)) or (not np.isfinite(hi)):
        lo = float(fallback_min)
        hi = float(fallback_max)

    if hi <= lo:
        span = max(1.0, abs(lo) * 0.05)
        lo = lo - span
        hi = hi + span

    return np.linspace(lo, hi, int(n_bins) + 1, dtype=float)


def add_plot_columns(df, signal_snr_bins=None, glitch_snr_bins=None):
    df = df.copy()
    signal_edges = _parse_float_edges(signal_snr_bins, [5, 10, 20, 30])
    glitch_edges = _parse_float_edges(glitch_snr_bins, [10, 15, 20, 25, 30])

    df["glitch_type_clean"] = df["type_combo_unique"].apply(clean_type_combo)
    df["overlap_label"] = np.where(df["glitch_overlaps_merger_window"].astype(float) > 0.5, "Overlap", "No overlap")

    # Define the penalty as no-glitch match minus glitch match so larger
    # positive values indicate a larger loss in reconstruction match.
    if BAR_NO_COL in df.columns and BAR_GL_COL in df.columns:
        df[PENALTY_COL] = df[BAR_NO_COL].astype(float) - df[BAR_GL_COL].astype(float)
    elif "d_global_match_recon" in df.columns:
        # Preserve compatibility with older CSV files where the stored signed
        # change used glitch match minus no-glitch match.
        df[PENALTY_COL] = -df["d_global_match_recon"].astype(float)
    else:
        raise KeyError(
            "Cannot construct match penalty: expected no/glitch match columns "
            "or legacy d_global_match_recon."
        )

    df["snr_bin"] = pd.cut(
        df["inj_snr"],
        bins=signal_edges,
        labels=_bin_labels_from_edges(signal_edges),
        include_lowest=True,
        right=True,
    )
    df["glitch_snr_bin"] = pd.cut(
        df["max_glitch_snr"],
        bins=glitch_edges,
        labels=_bin_labels_from_edges(glitch_edges),
        include_lowest=True,
        right=True,
    )
    return df

def grouped_bar_summary(df, group_col, group_order, no_col, gl_col):
    rows = []
    for group_name in group_order:
        sub = df[df[group_col] == group_name]
        if len(sub) == 0:
            continue
        rows.append(
            {
                group_col: group_name,
                "count": len(sub),
                "no_mean": sub[no_col].mean(),
                "no_std": sub[no_col].std(ddof=1),
                "gl_mean": sub[gl_col].mean(),
                "gl_std": sub[gl_col].std(ddof=1),
            }
        )
    return pd.DataFrame(rows)


def single_metric_summary(df, group_col, group_order, value_col):
    rows = []
    for group_name in group_order:
        sub = df[df[group_col] == group_name][value_col].dropna()
        if len(sub) == 0:
            continue
        rows.append(
            {
                group_col: group_name,
                "count": len(sub),
                "mean": sub.mean(),
                "std": sub.std(ddof=1),
                "median": sub.median(),
            }
        )
    return pd.DataFrame(rows)


def save_df(df, path):
    df.to_csv(path, index=False)


def bounded_asymmetric_yerr(means, stds, lower_bound=None, upper_bound=None):
    means = np.asarray(means, dtype=float)
    stds = np.nan_to_num(np.asarray(stds, dtype=float), nan=0.0)
    lower_err = stds.copy()
    upper_err = stds.copy()
    if lower_bound is not None:
        lower_err = np.minimum(lower_err, means - lower_bound)
        lower_err = np.maximum(lower_err, 0.0)
    if upper_bound is not None:
        upper_err = np.minimum(upper_err, upper_bound - means)
        upper_err = np.maximum(upper_err, 0.0)
    return np.vstack([lower_err, upper_err])


def plot_grouped_bar(
    summary_df,
    group_col,
    title,
    xlabel,
    ylabel,
    outpath,
    dpi,
    y_bounds=None,
    scientific_y=False,
    x_tick_rotation=0,
    x_tick_ha="center",
):
    x = np.arange(len(summary_df), dtype=float)
    width = 0.30 if _PAPER_STYLE_ACTIVE else 0.36
    offset = 0.17 if _PAPER_STYLE_ACTIVE else width / 2.0
    fig, ax = plt.subplots(figsize=_figure_size("standard"))

    no_means = summary_df["no_mean"].values
    gl_means = summary_df["gl_mean"].values
    no_stds = summary_df["no_std"].fillna(0).values
    gl_stds = summary_df["gl_std"].fillna(0).values

    lower = None if y_bounds is None else y_bounds[0]
    upper = None if y_bounds is None else y_bounds[1]

    no_yerr = bounded_asymmetric_yerr(no_means, no_stds, lower, upper)
    gl_yerr = bounded_asymmetric_yerr(gl_means, gl_stds, lower, upper)

    edge_width = 0.95 if _PAPER_STYLE_ACTIVE else PLOT_EDGE_WIDTH
    err_width = 1.2
    common_bar_kwargs = {
        "edgecolor": PLOT_EDGE_COLOR,
        "linewidth": edge_width,
        "alpha": 0.92,
        "error_kw": {
            "ecolor": "black",
            "elinewidth": err_width,
            "capthick": err_width,
        },
        "zorder": 2,
    }
    ax.bar(
        x - offset,
        no_means,
        width,
        yerr=no_yerr,
        capsize=4,
        label="No glitch",
        color=PLOT_NO_COLOR,
        **common_bar_kwargs,
    )
    ax.bar(
        x + offset,
        gl_means,
        width,
        yerr=gl_yerr,
        capsize=4,
        label="Glitch",
        color=PLOT_GL_COLOR,
        **common_bar_kwargs,
    )

    ax.set_xticks(x)
    ax.set_xticklabels(
        summary_df[group_col].astype(str).tolist(),
        rotation=float(x_tick_rotation),
        ha=str(x_tick_ha),
    )
    _set_axes_title(ax, title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if y_bounds is not None:
        ax.set_ylim(y_bounds[0], y_bounds[1])
        if _PAPER_STYLE_ACTIVE and np.isclose(y_bounds[0], 0.0) and np.isclose(y_bounds[1], 1.0):
            ax.set_yticks(np.linspace(0.0, 1.0, 6))
    if scientific_y:
        ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    ax.legend(frameon=False, loc="best")
    _style_axes(ax, grid_axis="y", minor_ticks=False)
    fig.tight_layout()
    _save_figure(fig, outpath, dpi)
    plt.close(fig)



def _resolve_histogram_edges(values, n_bins, explicit_edges=None, x_min=None, x_max=None):
    """Resolve equal-width x bins for a binned metric histogram."""
    if explicit_edges is not None and str(explicit_edges).strip() != "":
        return _parse_float_edges(explicit_edges, None)

    n_bins = int(n_bins)
    if n_bins < 1:
        raise ValueError("Histogram bin count must be at least 1.")

    arr = np.asarray(values, dtype=float).reshape(-1)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0 and (x_min is None or x_max is None):
        raise ValueError("Cannot infer histogram edges from an empty x series.")

    lo = float(x_min) if x_min is not None else float(np.nanmin(arr))
    hi = float(x_max) if x_max is not None else float(np.nanmax(arr))
    if (not np.isfinite(lo)) or (not np.isfinite(hi)) or hi <= lo:
        raise ValueError("Histogram x limits must be finite with x_max > x_min.")

    return np.linspace(lo, hi, n_bins + 1, dtype=float)


def _format_histogram_edge(value):
    value = float(value)
    if np.isclose(value, round(value), rtol=0.0, atol=1e-8):
        return str(int(round(value)))
    text = "%.1f" % value
    return text.rstrip("0").rstrip(".")


def binned_metric_summary(
    df,
    xcol,
    ycol,
    bin_edges,
    stat="median",
    band_style="percentile",
    band_percentiles="16,84",
    percentile_range=None,
    min_count=1,
):
    """Summarize one metric in x bins for histogram-style bar plots."""
    x, y = _filter_xy_for_plot(
        df[xcol].to_numpy(dtype=float),
        df[ycol].to_numpy(dtype=float),
        percentile_range=percentile_range,
        plot_frac=1.0,
        random_seed=1234,
    )
    edges = np.asarray(bin_edges, dtype=float)
    stat = str(stat).lower().strip()
    if stat not in ("median", "mean"):
        raise ValueError("Histogram stat must be 'median' or 'mean'.")

    rows = []
    min_count = max(1, int(min_count))
    for i, (left, right) in enumerate(zip(edges[:-1], edges[1:])):
        if i == len(edges) - 2:
            mask = (x >= left) & (x <= right)
        else:
            mask = (x >= left) & (x < right)

        values = y[mask]
        values = values[np.isfinite(values)]
        count = int(values.size)
        if count >= min_count:
            center = float(np.mean(values)) if stat == "mean" else float(np.median(values))
            lo, hi = _compute_spread_band(
                values,
                center,
                band_style=band_style,
                band_percentiles=band_percentiles,
            )
        else:
            center = np.nan
            lo = np.nan
            hi = np.nan

        rows.append(
            {
                "bin_index": int(i),
                "bin_left": float(left),
                "bin_right": float(right),
                "bin_label": "%s-%s" % (_format_histogram_edge(left), _format_histogram_edge(right)),
                "count": count,
                "stat": stat,
                "value": center,
                "band_low": lo,
                "band_high": hi,
            }
        )

    return pd.DataFrame(rows)


def _continuous_axis_ticks(x_min, x_max, preferred_step=5.0):
    """Return simple numerical ticks for a continuous binned x axis."""
    x_min = float(x_min)
    x_max = float(x_max)
    step = float(preferred_step)
    if (not np.isfinite(x_min)) or (not np.isfinite(x_max)) or x_max <= x_min:
        return np.asarray([], dtype=float)
    if step <= 0.0:
        return np.linspace(x_min, x_max, 5, dtype=float)

    first = np.ceil(x_min / step) * step
    ticks = np.arange(first, x_max + 0.5 * step, step, dtype=float)
    if ticks.size == 0 or not np.isclose(ticks[0], x_min, rtol=0.0, atol=1e-9):
        ticks = np.insert(ticks, 0, x_min)
    if not np.isclose(ticks[-1], x_max, rtol=0.0, atol=1e-9):
        ticks = np.append(ticks, x_max)
    return np.unique(np.round(ticks, 10))


def plot_binned_metric_histogram(
    summary_df,
    title,
    xlabel,
    ylabel,
    outpath,
    dpi,
    scientific_y=False,
    color=PLOT_DERIVED_COLOR,
    x_tick_rotation=45.0,
    min_count=1,
    zero_line=False,
    x_label_mode="bin_labels",
    label_every=1,
):
    """Plot binned metric summaries on their true continuous x intervals."""
    fig, ax = plt.subplots(figsize=_figure_size("standard"))

    left = summary_df["bin_left"].to_numpy(dtype=float)
    right = summary_df["bin_right"].to_numpy(dtype=float)
    widths = right - left
    centers = left + 0.5 * widths
    values = summary_df["value"].to_numpy(dtype=float)
    lows = summary_df["band_low"].to_numpy(dtype=float)
    highs = summary_df["band_high"].to_numpy(dtype=float)
    counts = summary_df["count"].to_numpy(dtype=int)

    valid = (
        np.isfinite(left)
        & np.isfinite(right)
        & np.isfinite(widths)
        & (widths > 0.0)
        & np.isfinite(values)
        & (counts >= max(1, int(min_count)))
    )

    if zero_line:
        ax.axhline(
            0.0,
            linewidth=1.0,
            linestyle="--",
            alpha=0.75,
            color="0.30",
            zorder=1,
        )

    if np.any(valid):
        width_frac = _HIST_BAR_WIDTH_FRAC if _PAPER_STYLE_ACTIVE else 1.0
        display_widths = widths[valid] * width_frac
        bar_left = centers[valid] - 0.5 * display_widths
        ax.bar(
            bar_left,
            values[valid],
            width=display_widths,
            align="edge",
            color=color,
            alpha=0.92 if _PAPER_STYLE_ACTIVE else 0.90,
            edgecolor=PLOT_EDGE_COLOR,
            linewidth=0.95 if _PAPER_STYLE_ACTIVE else PLOT_EDGE_WIDTH,
            zorder=2,
        )

        low_err = np.maximum(values[valid] - lows[valid], 0.0)
        high_err = np.maximum(highs[valid] - values[valid], 0.0)
        finite_err = np.isfinite(low_err) & np.isfinite(high_err)
        if np.any(finite_err):
            valid_idx = np.where(valid)[0][finite_err]
            ax.errorbar(
                centers[valid_idx],
                values[valid_idx],
                yerr=np.vstack([low_err[finite_err], high_err[finite_err]]),
                fmt="none",
                ecolor="black",
                elinewidth=1.25,
                capsize=4.0,
                capthick=1.25,
                zorder=3,
            )

    finite_edges = np.isfinite(left) & np.isfinite(right)
    if np.any(finite_edges):
        x_min = float(np.nanmin(left[finite_edges]))
        x_max = float(np.nanmax(right[finite_edges]))
        ax.set_xlim(x_min, x_max)

        label_every = max(1, int(label_every))
        x_label_mode = str(x_label_mode).lower().strip()
        if x_label_mode == "bin_labels":
            tick_positions = centers[finite_edges]
            tick_labels = summary_df.loc[finite_edges, "bin_label"].astype(str).tolist()
            tick_labels = [
                label if (i % label_every) == 0 else ""
                for i, label in enumerate(tick_labels)
            ]
            ax.set_xticks(tick_positions)
            ax.set_xticklabels(
                tick_labels,
                rotation=float(x_tick_rotation),
                ha="right" if float(x_tick_rotation) != 0.0 else "center",
            )
        elif x_label_mode == "numeric":
            ticks = _continuous_axis_ticks(x_min, x_max, preferred_step=5.0)
            if ticks.size > 0:
                ax.set_xticks(ticks)
                ax.set_xticklabels(
                    [_format_histogram_edge(v) for v in ticks],
                    rotation=float(x_tick_rotation),
                    ha="right" if float(x_tick_rotation) != 0.0 else "center",
                )
        else:
            raise ValueError("Unknown histogram x-label mode: %s" % x_label_mode)

    if scientific_y:
        ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0), useMathText=True)
        if _PAPER_STYLE_ACTIVE:
            ax.yaxis.get_offset_text().set_size(10.0)

    _set_axes_title(ax, title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    _style_axes(ax, grid_axis="y", minor_ticks=False)
    fig.tight_layout()
    _save_figure(fig, outpath, dpi)
    plt.close(fig)


def plot_scatter_with_trend(
    df,
    xcol,
    ycol,
    title,
    xlabel,
    ylabel,
    outpath,
    dpi,
    n_bins=12,
    bin_edges=None,
    line_color=PLOT_TREND_COLOR,
    scatter_color=PLOT_SCATTER_COLOR,
    scatter_size=14,
    scatter_alpha=0.18,
    xscale="linear",
    scientific_y=False,
    trend_method="rolling_median",
    trend_stat="median",
    band_style="percentile",
    band_percentiles="16,84",
    plot_frac=1.0,
    random_seed=1234,
    rolling_window_half_width=2.0,
    rolling_step=0.25,
    lowess_frac=0.30,
    lowess_it=2,
    lowess_band_half_width=2.0,
    min_count=5,
    percentile_range=None,
    trend_x_min=None,
    trend_x_max=None,
    error_display="shade",
    error_every=4,
    error_capsize=4.0,
    error_alpha=0.85,
    band_alpha=0.18,
    scatter_clip_mode="none",
    scatter_clip_factor=2.0,
):
    x_raw = df[xcol].to_numpy(dtype=float)
    y_raw = df[ycol].to_numpy(dtype=float)

    # Fit trends using the full percentile-filtered data while downsampling only
    # the displayed scatter. This preserves the fitted trend while keeping the
    # figure readable.
    x_fit, y_fit = _filter_xy_for_plot(
        x_raw,
        y_raw,
        percentile_range=percentile_range,
        plot_frac=1.0,
        random_seed=random_seed,
    )
    x_scatter, y_scatter = _filter_xy_for_plot(
        x_raw,
        y_raw,
        percentile_range=percentile_range,
        plot_frac=plot_frac,
        random_seed=random_seed,
    )

    fig, ax = plt.subplots(figsize=_figure_size("standard"))

    x = x_fit
    y = y_fit

    trend_method = str(trend_method).lower().strip()
    trend_stat = str(trend_stat).lower().strip()

    trend_x = np.array([], dtype=float)
    trend_y = np.array([], dtype=float)
    band_lo = np.array([], dtype=float)
    band_hi = np.array([], dtype=float)
    label = None

    if x.size > 0:
        if trend_x_min is None:
            x_min_use = float(np.nanmin(x))
        else:
            x_min_use = float(trend_x_min)
        if trend_x_max is None:
            x_max_use = float(np.nanmax(x))
        else:
            x_max_use = float(trend_x_max)
        if (not np.isfinite(x_min_use)) or (not np.isfinite(x_max_use)) or x_max_use <= x_min_use:
            x_min_use = float(np.nanmin(x))
            x_max_use = float(np.nanmax(x))

        if trend_method == "binned_median":
            if bin_edges is None:
                edges = np.linspace(np.nanmin(x), np.nanmax(x), int(n_bins) + 1)
            else:
                edges = np.asarray(bin_edges, dtype=float)
            trend_x, trend_y, band_lo, band_hi = _build_binned_curve(
                x,
                y,
                bin_edges=edges,
                stat="median",
                band_style=band_style,
                band_percentiles=band_percentiles,
            )
            label = "Binned median"
        elif trend_method == "binned_mean":
            if bin_edges is None:
                edges = np.linspace(np.nanmin(x), np.nanmax(x), int(n_bins) + 1)
            else:
                edges = np.asarray(bin_edges, dtype=float)
            trend_x, trend_y, band_lo, band_hi = _build_binned_curve(
                x,
                y,
                bin_edges=edges,
                stat="mean",
                band_style=band_style,
                band_percentiles=band_percentiles,
            )
            label = "Binned mean"
        elif trend_method == "rolling_median":
            trend_x, trend_y, band_lo, band_hi = _build_rolling_curve(
                x,
                y,
                x_min=x_min_use,
                x_max=x_max_use,
                window_half_width=float(rolling_window_half_width),
                step=float(rolling_step),
                stat="median",
                band_style=band_style,
                band_percentiles=band_percentiles,
                min_count=int(min_count),
            )
            label = "Rolling median"
        elif trend_method == "rolling_mean":
            trend_x, trend_y, band_lo, band_hi = _build_rolling_curve(
                x,
                y,
                x_min=x_min_use,
                x_max=x_max_use,
                window_half_width=float(rolling_window_half_width),
                step=float(rolling_step),
                stat="mean",
                band_style=band_style,
                band_percentiles=band_percentiles,
                min_count=int(min_count),
            )
            label = "Rolling mean"
        elif trend_method == "lowess":
            trend_x, trend_y, band_lo, band_hi = _build_lowess_curve(
                x,
                y,
                x_min=x_min_use,
                x_max=x_max_use,
                step=float(rolling_step),
                lowess_frac=float(lowess_frac),
                lowess_it=int(lowess_it),
                band_style=band_style,
                band_percentiles=band_percentiles,
                band_half_width=float(lowess_band_half_width),
                min_count=int(min_count),
            )
            label = "LOWESS"
        else:
            raise ValueError("Unknown trend method: %s" % str(trend_method))

    clip_mode = str(scatter_clip_mode).lower().strip()
    if clip_mode not in ("", "none", "off", "false", "no") and trend_x.size > 1:
        before = int(x_scatter.size)
        x_scatter, y_scatter, removed, total = _clip_scatter_to_trend(
            x_scatter,
            y_scatter,
            x_fit,
            y_fit,
            trend_x,
            trend_y,
            band_lo,
            band_hi,
            mode=clip_mode,
            factor=float(scatter_clip_factor),
        )
        if total > 0:
            kept = int(x_scatter.size)
            _log(
                "[clip] %s: kept %d/%d using %s factor %.3g"
                % (str(title), kept, total, clip_mode, float(scatter_clip_factor)),
                verbose_only=True,
            )

    if x_scatter.size > 0:
        ax.scatter(
            x_scatter,
            y_scatter,
            s=scatter_size,
            alpha=scatter_alpha,
            color=scatter_color,
            edgecolors="none",
            zorder=1,
        )

    if trend_x.size > 0:
        error_display = str(error_display).lower().strip()
        if error_display in ("off", "false", "no"):
            error_display = "none"
        if error_display not in ("none", "shade", "errorbar", "both"):
            raise ValueError("Unknown error display: %s" % str(error_display))

        valid_band = np.isfinite(trend_x) & np.isfinite(trend_y) & np.isfinite(band_lo) & np.isfinite(band_hi)
        if np.any(valid_band) and error_display in ("shade", "both"):
            ax.fill_between(
                trend_x[valid_band],
                band_lo[valid_band],
                band_hi[valid_band],
                color=line_color,
                alpha=float(band_alpha),
                linewidth=0,
                zorder=2,
            )

        if np.any(valid_band) and error_display in ("errorbar", "both"):
            valid_idx = np.where(valid_band)[0]
            every = max(1, int(error_every))
            valid_idx = valid_idx[::every]
            yerr_low = np.maximum(trend_y[valid_idx] - band_lo[valid_idx], 0.0)
            yerr_high = np.maximum(band_hi[valid_idx] - trend_y[valid_idx], 0.0)
            ax.errorbar(
                trend_x[valid_idx],
                trend_y[valid_idx],
                yerr=np.vstack([yerr_low, yerr_high]),
                fmt="none",
                ecolor=line_color,
                elinewidth=1.7,
                capsize=float(error_capsize),
                alpha=float(error_alpha),
                zorder=2,
            )

        ax.plot(
            trend_x,
            trend_y,
            linewidth=2.8,
            color=line_color,
            label=label,
            zorder=3,
        )
        ax.legend()

    if ycol == PENALTY_COL:
        ax.axhline(0.0, linewidth=1, linestyle="--", alpha=0.7, color="gray")
    if scientific_y:
        ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))

    ax.set_xscale(xscale)
    _set_axes_title(ax, title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    _style_axes(ax, grid_axis="both", minor_ticks=True)
    fig.tight_layout()
    _save_figure(fig, outpath, dpi)
    plt.close(fig)

def plot_boxplot(df, group_col, value_col, group_order, title, xlabel, ylabel, outpath, dpi, scientific_y=False):
    data = [df.loc[df[group_col] == group_name, value_col].dropna().values for group_name in group_order]
    fig, ax = plt.subplots(figsize=_figure_size("standard"))
    box = ax.boxplot(
        data,
        tick_labels=group_order,
        showfliers=False,
        patch_artist=True,
        boxprops={"facecolor": PLOT_DERIVED_COLOR, "edgecolor": PLOT_EDGE_COLOR, "linewidth": PLOT_EDGE_WIDTH},
        whiskerprops={"color": PLOT_EDGE_COLOR, "linewidth": PLOT_EDGE_WIDTH},
        capprops={"color": PLOT_EDGE_COLOR, "linewidth": PLOT_EDGE_WIDTH},
        medianprops={"color": PLOT_EDGE_COLOR, "linewidth": 1.4},
    )
    for patch in box["boxes"]:
        patch.set_alpha(0.90)
    if value_col == PENALTY_COL:
        ax.axhline(0.0, linewidth=1, linestyle="--", alpha=0.7, color="black")
    _set_axes_title(ax, title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if scientific_y:
        ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0), useMathText=True)
    _style_axes(ax, grid_axis="y", minor_ticks=False)
    fig.tight_layout()
    _save_figure(fig, outpath, dpi)
    plt.close(fig)

def make_heatmap_table(df, xcol, ycol, value_col, x_bins, y_bins, min_count):
    work = df.copy()
    work["x_bin"] = pd.cut(work[xcol], bins=x_bins, include_lowest=True, right=True)
    work["y_bin"] = pd.cut(work[ycol], bins=y_bins, include_lowest=True, right=True)
    grouped = work.groupby(["y_bin", "x_bin"], observed=False)[value_col].agg(["median", "count"]).reset_index()
    grouped.loc[grouped["count"] < min_count, "median"] = np.nan
    heatmap = grouped.pivot(index="y_bin", columns="x_bin", values="median")
    counts = grouped.pivot(index="y_bin", columns="x_bin", values="count")
    return heatmap, counts


def interval_labels(interval_index, decimals=1):
    labels = []
    decimals = max(0, int(decimals))
    zero_tol = 0.5 * (10.0 ** (-decimals)) if decimals > 0 else 0.5

    for interval in interval_index:
        if pd.isna(interval):
            labels.append("NA")
            continue

        left = float(interval.left)
        right = float(interval.right)

        # pandas expands the first include_lowest interval slightly below zero.
        # Clamp values that round to zero so labels do not display as -0.00.
        if abs(left) < zero_tol:
            left = 0.0
        if abs(right) < zero_tol:
            right = 0.0

        if decimals <= 0:
            labels.append(f"{left:.0f}-{right:.0f}")
        else:
            labels.append(f"{left:.{decimals}f}-{right:.{decimals}f}")
    return labels


def plot_heatmap(
    heatmap_df,
    title,
    xlabel,
    ylabel,
    colorbar_label,
    outpath,
    dpi,
    scientific_cbar=False,
    x_label_decimals=1,
    y_label_decimals=2,
):
    fig, ax = plt.subplots(figsize=_figure_size("heatmap"))
    data = heatmap_df.to_numpy(dtype=float)
    masked = np.ma.masked_invalid(data)
    x_edges = np.arange(heatmap_df.shape[1] + 1, dtype=float)
    y_edges = np.arange(heatmap_df.shape[0] + 1, dtype=float)

    cmap_name = str(_HEATMAP_CMAP).strip()
    if cmap_name.lower() == "viridis_light":
        # Retain the viridis ordering while omitting its darkest and brightest
        # extremes to improve contrast without changing the plotted data values
        # or the fixed colourbar limits.
        base_cmap = plt.get_cmap("viridis")
        sampled_colors = base_cmap(np.linspace(0.16, 0.94, 256))
        cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
            "viridis_light",
            sampled_colors,
        )
    else:
        cmap = plt.get_cmap(cmap_name)

    try:
        cmap = cmap.copy()
    except Exception:
        pass
    cmap.set_bad("0.94")

    im = ax.pcolormesh(
        x_edges,
        y_edges,
        masked,
        shading="flat",
        cmap=cmap,
        vmin=_HEATMAP_VMIN,
        vmax=_HEATMAP_VMAX,
        edgecolors=PLOT_EDGE_COLOR,
        linewidth=0.35 if _PAPER_STYLE_ACTIVE else 0.45,
    )

    ax.set_xticks(np.arange(heatmap_df.shape[1], dtype=float) + 0.5)
    ax.set_yticks(np.arange(heatmap_df.shape[0], dtype=float) + 0.5)
    ax.set_xticklabels(
        interval_labels(heatmap_df.columns, decimals=x_label_decimals),
        rotation=45,
        ha="right",
    )
    ax.set_yticklabels(
        interval_labels(heatmap_df.index, decimals=y_label_decimals)
    )
    _set_axes_title(ax, title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if _PAPER_STYLE_ACTIVE:
        ax.set_aspect("equal", adjustable="box")
        ax.tick_params(axis="both", which="both", direction="out", length=3.5)
    else:
        ax.tick_params(axis="both", which="both", direction="out")

    cbar = fig.colorbar(
        im,
        ax=ax,
        fraction=0.046 if _PAPER_STYLE_ACTIVE else 0.05,
        pad=0.035,
        ticks=np.linspace(_HEATMAP_VMIN, _HEATMAP_VMAX, 6),
    )
    cbar.set_label(colorbar_label, rotation=90, labelpad=10)
    cbar.outline.set_linewidth(0.8)
    if scientific_cbar:
        cbar.formatter.set_powerlimits((0, 0))
        cbar.update_ticks()

    fig.tight_layout()
    _save_figure(fig, outpath, dpi)
    plt.close(fig)


def list_available_plots(plot_groups, plot_aliases=None):
    print("Available groups:")
    for key in ["all"]:
        print(f"  {key}")

    print("\nAvailable plot keys:")
    for key in plot_groups["all"]:
        print(f"  {key}")

    if plot_aliases:
        print("\nAccepted aliases:")
        for alias, target in sorted(plot_aliases.items()):
            if alias != target:
                print(f"  {alias} -> {target}")


def expand_plot_selection(selected, plot_groups, plot_aliases=None):
    plot_aliases = plot_aliases or {}
    expanded = []
    for item in selected:
        item = str(item).strip()
        item = plot_aliases.get(item, item)
        if item in plot_groups:
            expanded.extend(plot_groups[item])
        else:
            expanded.append(item)

    ordered = []
    seen = set()
    for item in expanded:
        item = plot_aliases.get(item, item)
        if item not in seen:
            ordered.append(item)
            seen.add(item)

    unknown = [item for item in ordered if item not in plot_groups["all"]]
    if unknown:
        raise ValueError(f"Unknown plot keys: {', '.join(unknown)}")
    return ordered


# -----------------------------------------------------------------------------
# Qualitative 2x3 glitch reconstruction grid
# -----------------------------------------------------------------------------

def _parse_grid_text_list(value, expected, separator="|"):
    if value is None:
        return None
    parts = [str(x).strip() for x in str(value).split(separator)]
    parts = [x for x in parts if x != ""]
    if len(parts) != int(expected):
        raise ValueError(
            "Expected %d grid labels separated by '%s'; got %d."
            % (int(expected), str(separator), len(parts))
        )
    return parts


def _pretty_glitch_type(raw_type, glitch_count=None):
    text = clean_type_combo(raw_type)
    low = str(text).strip().lower()
    count = None
    try:
        count = int(round(float(glitch_count)))
    except Exception:
        count = None

    if low in ("sine gaussian", "sine-gaussian", "sine_gaussian"):
        return "Sine-Gaussian glitch"
    if low == "chirplet":
        return "Chirplet glitch"
    if low == "mixed" or ("chirplet" in low and "sine" in low):
        if count is None or count >= 2:
            return "Double (mixed) glitch"
        return "Mixed glitch"
    if not str(text).strip() or low == "unknown":
        return "Glitch"
    return "%s glitch" % str(text).strip()


def _load_glitch_trace_for_grid(h5, idx, result, plot_clean_td="raw"):
    if "glitch" not in h5:
        return None
    try:
        g = np.asarray(h5["glitch"][idx], dtype=np.float64).reshape(-1)
        sl = result["slice"]
        full_len = np.asarray(h5["noisy"][idx]).reshape(-1).size
        if g.size == full_len:
            g = g[sl]
        target_len = int(np.asarray(result["times_sl"]).size)
        if g.size != target_len:
            return None

        if str(plot_clean_td).lower().strip() == "raw":
            return g

        # For filtered plotting, apply the same PSD passband used for the waveform
        # display so the glitch trace remains in the same representation.
        gw, _ = whiten_with_psd_safe(
            g,
            result["P_sl"],
            fs=float(result["fs"]),
            f_low=float(result["f_low"]),
            scale="none",
        )
        return unwhiten_with_psd_safe(
            gw,
            result["P_sl"],
            fs=float(result["fs"]),
            f_low=float(result["f_low"]),
            scale="none",
        )
    except Exception:
        return None


def _apply_grid_standardised_defaults(args):
    defaults = {
        "grid_title": "Glitch-Contaminated Reconstructions",
        "grid_outname": "glitch_reconstructions_2x3.png",
        "grid_width": 17.0,
        "grid_height": 7.6,
        "grid_left": 0.060,
        "grid_right": 0.992,
        "grid_top": 0.885,
        "grid_bottom": 0.130,
        "grid_wspace": 0.080,
        "grid_hspace": 0.40,
        "grid_title_y": 0.975,
        "grid_legend_bbox_y": 0.010,
        "grid_xlabel_y": 0.080,
        "grid_panel_title_band_ratio": 0.30,
        "grid_panel_title_text_y": 0.30,
        "grid_panel_subtitle_band_ratio": 0.02,
        "grid_panel_subtitle_text_y": 0.08,
        "grid_title_fontsize": 24.0,
        "grid_panel_title_fontsize": 14.0,
        "grid_panel_subtitle_fontsize": 13.0,
        "grid_axis_label_fontsize": 14.0,
        "grid_legend_fontsize": 13.0,
        "grid_panel_label_fontsize": 12.0,
    }
    for name, value in defaults.items():
        if getattr(args, name, None) is None:
            setattr(args, name, value)

    if args.grid_panel_labels is None:
        args.grid_panel_labels = "i),ii),iii),iv),v),vi)"
    return args


def _plot_glitch_grid2x3(outpath, records, args):
    if len(records) != 6:
        raise ValueError("plot_grid2x3 requires exactly 6 records; got %d." % len(records))

    panel_labels = [x.strip() for x in str(args.grid_panel_labels).split(",") if x.strip()]
    if len(panel_labels) != 6:
        raise ValueError("--grid_panel_labels must contain exactly six comma-separated labels.")

    subtitle_overrides = _parse_grid_text_list(args.grid_panel_subtitles, 6, separator="|")
    snr_labels = None
    if args.grid_snr_labels is not None:
        snr_labels = [x.strip() for x in str(args.grid_snr_labels).split(",") if x.strip()]
        if len(snr_labels) != 6:
            raise ValueError("--grid_snr_labels must contain exactly six comma-separated values.")

    fig = plt.figure(figsize=(float(args.grid_width), float(args.grid_height)))
    outer = fig.add_gridspec(
        2,
        3,
        left=float(args.grid_left),
        right=float(args.grid_right),
        bottom=float(args.grid_bottom),
        top=float(args.grid_top),
        wspace=float(args.grid_wspace),
        hspace=float(args.grid_hspace),
    )

    axes = [[None for _ in range(3)] for _ in range(2)]
    title_axes = [[None for _ in range(3)] for _ in range(2)]
    subtitle_axes = [[None for _ in range(3)] for _ in range(2)]

    title_ratio = max(0.02, float(args.grid_panel_title_band_ratio))
    subtitle_ratio = max(0.02, float(args.grid_panel_subtitle_band_ratio))

    for k, rec in enumerate(records):
        row = k // 3
        col = k % 3
        inner = outer[row, col].subgridspec(
            3,
            1,
            height_ratios=[title_ratio, 1.0, subtitle_ratio],
            hspace=0.0,
        )
        tax = fig.add_subplot(inner[0])
        tax.axis("off")
        share_ref = axes[0][col] if bool(args.grid_share_x) and row > 0 else None
        ax = fig.add_subplot(inner[1], sharex=share_ref)
        sax = fig.add_subplot(inner[2])
        sax.axis("off")
        axes[row][col] = ax
        title_axes[row][col] = tax
        subtitle_axes[row][col] = sax

        result = rec["result"]
        x = np.asarray(result["times_sl"], dtype=np.float64)
        noisy = np.asarray(result["noisy_td"], dtype=np.float64)
        recon = np.asarray(result["recon_td"], dtype=np.float64)
        clean = result.get("clean_td", None)
        glitch = rec.get("glitch_td", None)
        unc_lo = result.get("unc_lo", None)
        unc_hi = result.get("unc_hi", None)

        # Draw traces in a fixed order so the clean waveform remains visible.
        ax.plot(
            x,
            noisy,
            color="tab:green",
            lw=float(args.grid_measurement_lw),
            alpha=float(args.grid_measurement_alpha),
            zorder=1,
        )
        if bool(args.grid_uncertainty_band) and unc_lo is not None and unc_hi is not None:
            ax.fill_between(
                x,
                np.asarray(unc_lo, dtype=np.float64),
                np.asarray(unc_hi, dtype=np.float64),
                color="tab:orange",
                alpha=float(args.grid_uncertainty_alpha),
                linewidth=0.0,
                zorder=2,
            )
        if bool(args.grid_plot_glitch_trace) and glitch is not None:
            ax.plot(
                x,
                np.asarray(glitch, dtype=np.float64),
                color="tab:blue",
                lw=float(args.grid_glitch_lw),
                alpha=float(args.grid_glitch_alpha),
                zorder=3,
            )
        ax.plot(
            x,
            recon,
            color="tab:orange",
            lw=float(args.grid_recon_lw),
            alpha=0.98,
            zorder=4,
        )
        if clean is not None:
            ax.plot(
                x,
                np.asarray(clean, dtype=np.float64),
                color="tab:purple",
                lw=float(args.grid_clean_lw),
                alpha=float(args.grid_clean_alpha),
                zorder=5,
            )

        total_mass = float(result["m1"] + result["m2"])
        q = float(result.get("q", float("nan")))
        if np.isfinite(q) and q > 1.0:
            q = 1.0 / q
        match_val = float(rec.get("match", float("nan")))

        if subtitle_overrides is not None:
            glitch_line = subtitle_overrides[k]
        else:
            glitch_type = _pretty_glitch_type(
                rec.get("glitch_type", ""),
                rec.get("glitch_count", None),
            )
            if snr_labels is not None:
                snr_text = snr_labels[k]
            else:
                inj = float(result.get("inj_snr", float("nan")))
                snr_text = "%.1f" % inj if np.isfinite(inj) else "NA"
            glitch_line = "%s (SNR = %s)" % (glitch_type, snr_text)

        metadata = (
            r"$M_{\rm tot}=%.1f\,M_{\odot}$, $q=%.2f$, match=%s"
            % (
                total_mass,
                q,
                ("%.3f" % match_val) if np.isfinite(match_val) else "NA",
            )
        )

        meta_y = float(args.grid_panel_title_text_y)
        glitch_y = min(0.95, meta_y + 0.46)

        tax.text(
            0.5,
            glitch_y,
            glitch_line,
            ha="center",
            va="center",
            fontsize=float(args.grid_panel_title_fontsize),
            fontweight="bold",
        )
        tax.text(
            0.5,
            meta_y,
            metadata,
            ha="center",
            va="center",
            fontsize=float(args.grid_panel_title_fontsize),
        )

        ax.text(
            0.015,
            0.955,
            panel_labels[k],
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=float(args.grid_panel_label_fontsize),
            fontweight="bold",
            zorder=10,
        )

        if args.xlim_min is not None or args.xlim_max is not None:
            ax.set_xlim(left=args.xlim_min, right=args.xlim_max)

        ax.grid(True, ls=":", alpha=0.35)
        ax.tick_params(
            axis="both",
            labelsize=max(8.0, float(args.grid_axis_label_fontsize) - 3.0),
        )

        if col == 0:
            ax.set_ylabel("Strain", fontsize=float(args.grid_axis_label_fontsize))

        if row == 1:
            ax.set_xlabel(
                "Time from merger (s)",
                fontsize=float(args.grid_axis_label_fontsize),
            )

        if bool(args.grid_share_x) and row == 0:
            ax.tick_params(axis="x", labelbottom=False)

    fig.suptitle(
        str(args.grid_title),
        fontsize=float(args.grid_title_fontsize),
        y=float(args.grid_title_y),
    )

    legend_handles = [
        Line2D([0], [0], color="tab:green", lw=1.2, alpha=0.75, label="Measurement"),
        Line2D([0], [0], color="tab:blue", lw=1.3, label="Injected glitch"),
        Patch(
            color="tab:orange",
            alpha=float(args.grid_uncertainty_alpha),
            label="Diffusion uncertainty",
        ),
        Line2D(
            [0], [0],
            color="tab:orange",
            lw=1.8,
            label="Diffusion model prediction",
        ),
        Line2D([0], [0], color="tab:purple", lw=1.2, label="Clean waveform"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=5,
        frameon=False,
        fontsize=float(args.grid_legend_fontsize),
        bbox_to_anchor=(0.5, float(args.grid_legend_bbox_y)),
    )

    _ensure_dir(os.path.dirname(os.path.abspath(outpath)))
    fig.savefig(
        outpath,
        dpi=int(args.dpi),
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)

def cmd_plot_grid2x3(args):
    args = _apply_grid_standardised_defaults(args)
    outdir = _resolve_path(args.outdir)
    _ensure_dir(outdir)

    idxs = _parse_idx_list(args.idx_list)
    if idxs is None or len(idxs) != 6:
        raise ValueError("plot_grid2x3 requires exactly six indices in --idx_list, preserved row-major.")

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    amp_enabled = bool(args.amp and device.type == "cuda")
    set_seed(int(args.seed))

    if not _pycbc_available():
        raise RuntimeError("PyCBC is required because the panel match score uses pycbc.filter.match.")

    _log("[model] loading checkpoint")
    ckpt = torch.load(args.ckpt, map_location=device)
    model, args_in, meta_dim_ckpt = build_model_from_ckpt(ckpt, device)
    T = int(args_in.get("T", ckpt.get("preproc_contract", {}).get("T", 1000)))
    diffusion = CustomDiffusion(T=T, device=str(device))
    preproc = ckpt.get("preproc_contract", {}) or {}

    meta_dim_train = int(preproc.get("meta_dim", args_in.get("meta_dim", meta_dim_ckpt)))
    if meta_dim_train > 0 and meta_dim_train != 1:
        raise RuntimeError(
            "This script is for f_median-only checkpoints (meta_dim=1). Found meta_dim=%d."
            % meta_dim_train
        )
    sca_keys = list(preproc.get("meta_scalar_keys", []))
    meta_mean = None
    meta_std = None
    stats_path = _find_meta_stats_path(args.ckpt, args.meta_stats)
    if meta_dim_train > 0 and stats_path and os.path.exists(stats_path):
        st = np.load(stats_path, allow_pickle=True)
        meta_mean = np.asarray(st["mean"], dtype=np.float32).reshape(-1)
        meta_std = np.asarray(st["std"], dtype=np.float32).reshape(-1)
        if meta_mean.size != meta_dim_train or meta_std.size != meta_dim_train:
            meta_mean = None
            meta_std = None

    records = []
    _log("[data] opening with-glitch H5")
    with h5py.File(args.data_gl, "r") as h5:
        n_total = int(h5["noisy"].shape[0])
        for idx in idxs:
            if idx < 0 or idx >= n_total:
                raise IndexError("Grid index %d is outside dataset range [0, %d)." % (idx, n_total))
            result = evaluate_one(
                h5,
                idx,
                model,
                diffusion,
                args_in,
                preproc,
                device,
                amp_enabled,
                args,
                meta_mean,
                meta_std,
                sca_keys,
                return_plot_extras=True,
            )
            match_val = _pycbc_match(
                result["clean_td"],
                result["recon_td"],
                result["P_sl"],
                result["fs"],
                result["f_low"],
                args.match_psd,
            )
            glitch_type = _decode_h5_str(h5["type_combo_unique"][idx]) if "type_combo_unique" in h5 else ""
            glitch_count = _safe_item(h5["glitch_count"][idx]) if "glitch_count" in h5 else float("nan")
            glitch_td = _load_glitch_trace_for_grid(h5, idx, result, plot_clean_td=args.plot_clean_td)
            records.append(
                {
                    "idx": int(idx),
                    "result": result,
                    "match": float(match_val),
                    "glitch_type": glitch_type,
                    "glitch_count": glitch_count,
                    "glitch_td": glitch_td,
                }
            )
            _log(
                "[grid] idx=%d Mtot=%.1f q=%.3f SNR=%.3f match=%.3f type=%s"
                % (
                    int(idx),
                    float(result["m1"] + result["m2"]),
                    float(result["q"]),
                    float(result["inj_snr"]),
                    float(match_val),
                    str(glitch_type),
                )
            )

    outpath = os.path.join(outdir, str(args.grid_outname))
    _plot_glitch_grid2x3(outpath, records, args)

    cfg = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "ckpt": os.path.abspath(args.ckpt),
        "data_gl": os.path.abspath(args.data_gl),
        "outdir": os.path.abspath(outdir),
        "output_plot": os.path.abspath(outpath),
        "idxs": [int(i) for i in idxs],
        "steps": int(args.steps),
        "t0": int(args.t0),
        "schedule": str(args.schedule),
        "init": str(args.init),
        "n_avg": int(args.n_avg),
        "selfcond_ema": float(args.selfcond_ema),
        "plot_clean_td": str(args.plot_clean_td),
        "match_psd": str(args.match_psd),
        "grid_title": str(args.grid_title),
        "grid_panel_labels": str(args.grid_panel_labels),
        "grid_snr_labels": None if args.grid_snr_labels is None else str(args.grid_snr_labels),
        "grid_panel_subtitles": None if args.grid_panel_subtitles is None else str(args.grid_panel_subtitles),
    }
    with open(os.path.join(outdir, "glitch_grid2x3_run_config.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    _log("[done] grid: %s" % outpath)


# -----------------------------------------------------------------------------
# Command-line interface
# -----------------------------------------------------------------------------

def build_parser():
    parser = argparse.ArgumentParser(description="Glitch metrics and plots.")
    sub = parser.add_subparsers(dest="command", required=True)

    # Paired no-glitch/glitch metric evaluation.
    ap = sub.add_parser("run_metrics", help="Run paired glitch metrics.")
    ap.add_argument("--ckpt", required=True, type=str)
    ap.add_argument("--data_no", required=True, type=str, help="No-glitch H5")
    ap.add_argument("--data_gl", required=True, type=str, help="With-glitch H5")
    ap.add_argument("--outdir", required=True, type=str)
    ap.add_argument("--csv", type=str, default=None)
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--t0", type=int, default=800)
    ap.add_argument("--schedule", type=str, default="cosine", choices=["linear", "cosine"])
    ap.add_argument("--init", type=str, default="y2t", choices=["noise", "y2t"])
    ap.add_argument("--n_avg", type=int, default=5)
    ap.add_argument("--selfcond_ema", type=float, default=0.95)
    ap.add_argument("--eta_lowt", type=float, default=0.0)
    ap.add_argument("--eta_tcut", type=int, default=100)
    ap.add_argument("--sigma_mode", type=str, default="std", choices=["std", "mad", "fixed"])
    ap.add_argument("--sigma_fixed", type=float, default=1.0)
    ap.add_argument("--clamp_inputs", type=float, default=None)
    ap.add_argument("--plot_clean_td", type=str, default="raw", choices=["raw", "filt", "both"])
    ap.add_argument("--idx", type=int, default=None)
    ap.add_argument("--idx_list", type=str, default=None)
    ap.add_argument("--idx_every", type=int, default=None)
    ap.add_argument("--idx_max", type=int, default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--meta_stats", type=str, default=None)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--print_every", type=int, default=0)
    ap.add_argument("--quiet", action="store_true", help="Reduce terminal output")
    ap.add_argument("--verbose", action="store_true", help="Print extra details")
    ap.add_argument("--no_tqdm", "--no-tqdm", action="store_true", help="Disable progress bars")
    ap.add_argument("--match_psd", type=str, default="aligo", choices=["dataset", "aligo"])
    ap.add_argument("--glitch_win_sigma", type=float, default=6.0)
    ap.add_argument("--glitch_thr_frac", type=float, default=0.2)

    # Quantitative plots from an existing metrics CSV.
    ap = sub.add_parser("plot", help="Make plots from a metrics CSV.")
    ap.add_argument("--csv", type=str, default=None, help="Metrics CSV")
    ap.add_argument("--outdir", type=str, default=None, help="Output directory")
    ap.add_argument("--summaries-dir", type=str, default=None, help="Summary CSV directory")
    ap.add_argument("--dpi", type=int, default=300, help="Raster output dpi")
    ap.add_argument("--min-heatmap-count", type=int, default=5, help="Min heatmap count")
    ap.add_argument(
        "--paper-style",
        action="store_true",
        help="Apply consistent publication-style typography, spacing, ticks, grids, and export settings",
    )
    ap.add_argument(
        "--save-formats",
        type=str,
        default="png",
        help="Comma-separated figure formats: png,pdf",
    )
    ap.add_argument(
        "--hide-titles",
        action="store_true",
        help="Hide in-figure titles when LaTeX subcaptions provide them",
    )
    ap.add_argument(
        "--hist-bar-width-frac",
        type=float,
        default=0.92,
        help="Displayed histogram bar width as a fraction of the true bin width",
    )
    ap.add_argument(
        "--heatmap-cmap",
        type=str,
        default="viridis",
        help="Matplotlib colormap for the glitch-property heatmap; use viridis_light for a softened viridis scale",
    )
    ap.add_argument("--heatmap-vmin", type=float, default=0.0, help="Heatmap colour scale minimum")
    ap.add_argument("--heatmap-vmax", type=float, default=1.0, help="Heatmap colour scale maximum")
    ap.add_argument("--quiet", action="store_true", help="Reduce terminal output")
    ap.add_argument("--verbose", action="store_true", help="Print extra details")
    ap.add_argument(
        "--signal-snr-bins",
        type=str,
        default="5:30:5",
        help="Signal SNR bins",
    )
    ap.add_argument(
        "--glitch-snr-bins",
        type=str,
        default="10:30:1",
        help="Glitch SNR bins",
    )
    ap.add_argument(
        "--property-f0-bins",
        type=str,
        default=None,
        help="Glitch f0 bins",
    )
    ap.add_argument(
        "--property-duration-bins",
        type=str,
        default=None,
        help="Glitch duration bins",
    )
    ap.add_argument(
        "--property-bin-count",
        type=int,
        default=12,
        help="Default inferred property bin count for both heatmap axes",
    )
    ap.add_argument(
        "--property-f0-bin-count",
        type=int,
        default=None,
        help="Override inferred glitch-frequency bin count",
    )
    ap.add_argument(
        "--property-duration-bin-count",
        type=int,
        default=None,
        help="Override inferred glitch-duration bin count",
    )
    ap.add_argument(
        "--heatmap-label-decimals",
        type=int,
        default=None,
        help="Backward-compatible override applying the same decimal places to both heatmap axes",
    )
    ap.add_argument(
        "--heatmap-x-label-decimals",
        type=int,
        default=1,
        help="Decimal places shown for glitch-frequency heatmap intervals",
    )
    ap.add_argument(
        "--heatmap-y-label-decimals",
        type=int,
        default=2,
        help="Decimal places shown for glitch-duration heatmap intervals",
    )
    ap.add_argument(
        "--type-order",
        type=str,
        default="Chirplet,Sine Gaussian,Mixed",
        help="Glitch type order",
    )
    ap.add_argument(
        "--penalty-percentile-range",
        type=str,
        default="15,85",
        help="Penalty y percentile range",
    )
    ap.add_argument(
        "--mae-percentile-range",
        type=str,
        default="15,85",
        help="MAE y percentile range",
    )
    ap.add_argument(
        "--penalty-plot-frac",
        type=float,
        default=0.15,
        help="Penalty scatter fraction",
    )
    ap.add_argument(
        "--mae-plot-frac",
        type=float,
        default=0.15,
        help="MAE scatter fraction",
    )
    ap.add_argument(
        "--plot-random-seed",
        type=int,
        default=1234,
        help="Plot sampling seed",
    )
    ap.add_argument(
        "--penalty-plot-style",
        type=str,
        default="histogram",
        choices=["scatter", "histogram"],
        help="Plot 2 representation",
    )
    ap.add_argument(
        "--mae-plot-style",
        type=str,
        default="histogram",
        choices=["scatter", "histogram"],
        help="Plot 5 representation",
    )
    ap.add_argument("--penalty-hist-bins", type=int, default=13, help="Plot 2 histogram x-bin count")
    ap.add_argument("--mae-hist-bins", type=int, default=13, help="Plot 5 histogram x-bin count")
    ap.add_argument(
        "--penalty-hist-edges",
        type=str,
        default=None,
        help="Optional explicit Plot 2 histogram edges; overrides --penalty-hist-bins",
    )
    ap.add_argument(
        "--mae-hist-edges",
        type=str,
        default=None,
        help="Optional explicit Plot 5 histogram edges; overrides --mae-hist-bins",
    )
    ap.add_argument(
        "--penalty-hist-stat",
        type=str,
        default="mean",
        choices=["median", "mean"],
        help="Plot 2 bar height statistic",
    )
    ap.add_argument(
        "--mae-hist-stat",
        type=str,
        default="mean",
        choices=["median", "mean"],
        help="Plot 5 bar height statistic",
    )
    ap.add_argument("--penalty-hist-min-count", type=int, default=1, help="Minimum samples per Plot 2 bar")
    ap.add_argument("--mae-hist-min-count", type=int, default=1, help="Minimum samples per Plot 5 bar")
    ap.add_argument(
        "--hist-xtick-rotation",
        type=float,
        default=45.0,
        help="Histogram x-label rotation",
    )
    ap.add_argument(
        "--hist-x-label-mode",
        type=str,
        default="bin_labels",
        choices=["bin_labels", "numeric"],
        help="Use interval labels or a simpler numeric histogram x-axis",
    )
    ap.add_argument(
        "--hist-label-every",
        type=int,
        default=1,
        help="Show every nth histogram interval label",
    )
    ap.add_argument(
        "--derived-color",
        type=str,
        default=PLOT_DERIVED_COLOR,
        help="Matplotlib colour for derived-metric plots",
    )
    ap.add_argument(
        "--plots",
        nargs="+",
        default=["all"],
        help=(
            "Plots to generate. Available: all, match_by_signal_snr, "
            "penalty_vs_glitch_snr, match_vs_glitch_properties, "
            "match_by_glitch_type, local_mae_change_vs_glitch_snr."
        ),
    )
    ap.add_argument("--signal-snr-xtick-rotation", type=float, default=30.0, help="Signal SNR label rotation")
    ap.add_argument(
        "--penalty-trend-method",
        type=str,
        default="rolling_median",
        choices=["binned_median", "binned_mean", "rolling_median", "rolling_mean", "lowess"],
        help="Penalty trend method",
    )
    ap.add_argument(
        "--mae-trend-method",
        type=str,
        default="rolling_median",
        choices=["binned_median", "binned_mean", "rolling_median", "rolling_mean", "lowess"],
        help="MAE trend method",
    )
    ap.add_argument("--penalty-trend-step", type=float, default=0.25, help="Penalty trend step")
    ap.add_argument("--mae-trend-step", type=float, default=0.25, help="MAE trend step")
    ap.add_argument("--penalty-window-half-width", type=float, default=2.0, help="Penalty window half-width")
    ap.add_argument("--mae-window-half-width", type=float, default=2.0, help="MAE window half-width")
    ap.add_argument("--penalty-min-window-count", type=int, default=5, help="Penalty min count")
    ap.add_argument("--mae-min-window-count", type=int, default=5, help="MAE min count")
    ap.add_argument(
        "--penalty-band-style",
        type=str,
        default="std",
        choices=["none", "std", "percentile"],
        help="Penalty band style",
    )
    ap.add_argument(
        "--mae-band-style",
        type=str,
        default="std",
        choices=["none", "std", "percentile"],
        help="MAE band style",
    )
    ap.add_argument("--penalty-band-percentiles", type=str, default="16,84", help="Penalty band percentiles")
    ap.add_argument("--mae-band-percentiles", type=str, default="16,84", help="MAE band percentiles")
    ap.add_argument(
        "--penalty-error-display",
        type=str,
        default="shade",
        choices=["none", "shade", "errorbar", "both"],
        help="Penalty error style",
    )
    ap.add_argument(
        "--mae-error-display",
        type=str,
        default="shade",
        choices=["none", "shade", "errorbar", "both"],
        help="MAE error style",
    )
    ap.add_argument("--penalty-error-every", type=int, default=4, help="Penalty error stride")
    ap.add_argument("--mae-error-every", type=int, default=4, help="MAE error stride")
    ap.add_argument("--trend-band-alpha", type=float, default=0.18, help="Trend band alpha")
    ap.add_argument("--trend-error-alpha", type=float, default=0.85, help="Trend error alpha")
    ap.add_argument("--trend-error-capsize", type=float, default=4.0, help="Trend error capsize")
    ap.add_argument("--penalty-trend-x-min", type=float, default=None, help="Penalty trend x min")
    ap.add_argument("--penalty-trend-x-max", type=float, default=None, help="Penalty trend x max")
    ap.add_argument("--mae-trend-x-min", type=float, default=None, help="MAE trend x min")
    ap.add_argument("--mae-trend-x-max", type=float, default=None, help="MAE trend x max")
    ap.add_argument("--penalty-lowess-frac", type=float, default=0.30, help="Penalty LOWESS frac")
    ap.add_argument("--mae-lowess-frac", type=float, default=0.30, help="MAE LOWESS frac")
    ap.add_argument("--penalty-lowess-it", type=int, default=2, help="Penalty LOWESS iterations")
    ap.add_argument("--mae-lowess-it", type=int, default=2, help="MAE LOWESS iterations")
    ap.add_argument("--scatter-alpha", type=float, default=0.45, help="Scatter alpha")
    ap.add_argument("--scatter-size", type=float, default=18.0, help="Scatter marker size")
    ap.add_argument(
        "--penalty-scatter-clip-mode",
        type=str,
        default="none",
        choices=["none", "trend_band", "residual_mad"],
        help="Penalty scatter clipping",
    )
    ap.add_argument(
        "--mae-scatter-clip-mode",
        type=str,
        default="none",
        choices=["none", "trend_band", "residual_mad"],
        help="MAE scatter clipping",
    )
    ap.add_argument("--penalty-scatter-clip-factor", type=float, default=2.0, help="Penalty clip factor")
    ap.add_argument("--mae-scatter-clip-factor", type=float, default=2.0, help="MAE clip factor")
    ap.add_argument("--list-plots", action="store_true", help="List plot keys")

    # Six-panel qualitative reconstruction grid.
    ap = sub.add_parser("plot_grid2x3", help="Make a six-panel qualitative glitch reconstruction grid directly from the with-glitch H5.")
    ap.add_argument("--ckpt", required=True, type=str)
    ap.add_argument("--data_gl", required=True, type=str, help="With-glitch H5")
    ap.add_argument("--outdir", required=True, type=str)
    ap.add_argument("--idx_list", required=True, type=str, help="Exactly six comma-separated indices in row-major order")
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--t0", type=int, default=800)
    ap.add_argument("--schedule", type=str, default="cosine", choices=["linear", "cosine"])
    ap.add_argument("--init", type=str, default="y2t", choices=["noise", "y2t"])
    ap.add_argument("--n_avg", type=int, default=16)
    ap.add_argument("--selfcond_ema", type=float, default=0.95)
    ap.add_argument("--eta_lowt", type=float, default=0.0)
    ap.add_argument("--eta_tcut", type=int, default=100)
    ap.add_argument("--sigma_mode", type=str, default="std", choices=["std", "mad", "fixed"])
    ap.add_argument("--sigma_fixed", type=float, default=1.0)
    ap.add_argument("--clamp_inputs", type=float, default=None)
    ap.add_argument("--plot_clean_td", type=str, default="raw", choices=["raw", "filt", "both"])
    ap.add_argument("--match_psd", type=str, default="aligo", choices=["dataset", "aligo"])
    ap.add_argument("--meta_stats", type=str, default=None)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--verbose", action="store_true")

    # Publication-grid controls are independent of the quantitative plot command.
    ap.add_argument("--standardised_plot", "--standardised-plot", dest="standardised_plot", action="store_true")
    ap.add_argument("--grid_title", "--grid-title", dest="grid_title", type=str, default=None)
    ap.add_argument("--grid_outname", "--grid-outname", dest="grid_outname", type=str, default=None)
    ap.add_argument("--grid_panel_labels", "--grid-panel-labels", dest="grid_panel_labels", type=str, default=None)
    ap.add_argument(
        "--grid_panel_subtitles",
        "--grid-panel-subtitles",
        dest="grid_panel_subtitles",
        type=str,
        default=None,
        help="Optional six panel subtitles separated by |. If omitted, glitch type is read from H5.",
    )
    ap.add_argument(
        "--grid_snr_labels",
        "--grid-snr-labels",
        dest="grid_snr_labels",
        type=str,
        default=None,
        help="Optional six comma-separated display SNR labels, e.g. 25,25,25,12.5,12.5,12.5.",
    )
    ap.add_argument("--grid_width", "--grid-width", dest="grid_width", type=float, default=None)
    ap.add_argument("--grid_height", "--grid-height", dest="grid_height", type=float, default=None)
    ap.add_argument("--grid_left", "--grid-left", dest="grid_left", type=float, default=None)
    ap.add_argument("--grid_right", "--grid-right", dest="grid_right", type=float, default=None)
    ap.add_argument("--grid_top", "--grid-top", dest="grid_top", type=float, default=None)
    ap.add_argument("--grid_bottom", "--grid-bottom", dest="grid_bottom", type=float, default=None)
    ap.add_argument("--grid_wspace", "--grid-wspace", dest="grid_wspace", type=float, default=None)
    ap.add_argument("--grid_hspace", "--grid-hspace", dest="grid_hspace", type=float, default=None)
    ap.add_argument("--grid_title_y", "--grid-title-y", dest="grid_title_y", type=float, default=None)
    ap.add_argument("--grid_legend_bbox_y", "--grid-legend-bbox-y", dest="grid_legend_bbox_y", type=float, default=None)
    ap.add_argument("--grid_xlabel_y", "--grid-xlabel-y", dest="grid_xlabel_y", type=float, default=None)
    ap.add_argument("--grid_panel_title_band_ratio", "--grid-panel-title-band-ratio", dest="grid_panel_title_band_ratio", type=float, default=None)
    ap.add_argument("--grid_panel_title_text_y", "--grid-panel-title-text-y", dest="grid_panel_title_text_y", type=float, default=None)
    ap.add_argument("--grid_panel_subtitle_band_ratio", "--grid-panel-subtitle-band-ratio", dest="grid_panel_subtitle_band_ratio", type=float, default=None)
    ap.add_argument("--grid_panel_subtitle_text_y", "--grid-panel-subtitle-text-y", dest="grid_panel_subtitle_text_y", type=float, default=None)
    ap.add_argument("--grid_title_fontsize", "--grid-title-fontsize", dest="grid_title_fontsize", type=float, default=None)
    ap.add_argument("--grid_panel_title_fontsize", "--grid-panel-title-fontsize", dest="grid_panel_title_fontsize", type=float, default=None)
    ap.add_argument("--grid_panel_subtitle_fontsize", "--grid-panel-subtitle-fontsize", dest="grid_panel_subtitle_fontsize", type=float, default=None)
    ap.add_argument("--grid_axis_label_fontsize", "--grid-axis-label-fontsize", dest="grid_axis_label_fontsize", type=float, default=None)
    ap.add_argument("--grid_legend_fontsize", "--grid-legend-fontsize", dest="grid_legend_fontsize", type=float, default=None)
    ap.add_argument("--grid_panel_label_fontsize", "--grid-panel-label-fontsize", dest="grid_panel_label_fontsize", type=float, default=None)
    ap.add_argument("--grid_measurement_lw", "--grid-measurement-lw", dest="grid_measurement_lw", type=float, default=1.0)
    ap.add_argument("--grid_measurement_alpha", "--grid-measurement-alpha", dest="grid_measurement_alpha", type=float, default=0.65)
    ap.add_argument("--grid_recon_lw", "--grid-recon-lw", dest="grid_recon_lw", type=float, default=1.6)
    ap.add_argument("--grid_clean_lw", "--grid-clean-lw", dest="grid_clean_lw", type=float, default=1.0)
    ap.add_argument("--grid_clean_alpha", "--grid-clean-alpha", dest="grid_clean_alpha", type=float, default=0.85)
    ap.add_argument("--grid_glitch_lw", "--grid-glitch-lw", dest="grid_glitch_lw", type=float, default=1.2)
    ap.add_argument("--grid_glitch_alpha", "--grid-glitch-alpha", dest="grid_glitch_alpha", type=float, default=0.90)
    ap.add_argument("--grid_uncertainty_alpha", "--grid-uncertainty-alpha", dest="grid_uncertainty_alpha", type=float, default=0.30)
    ap.add_argument("--xlim_min", type=float, default=-1.0)
    ap.add_argument("--xlim_max", type=float, default=0.05)

    ap.add_argument("--grid_share_x", "--grid-share-x", dest="grid_share_x", action="store_true")
    ap.add_argument("--no_grid_share_x", "--no-grid-share-x", dest="grid_share_x", action="store_false")
    ap.set_defaults(grid_share_x=False)
    ap.add_argument("--grid_uncertainty_band", "--grid-uncertainty-band", dest="grid_uncertainty_band", action="store_true")
    ap.add_argument("--no_grid_uncertainty_band", "--no-grid-uncertainty-band", dest="grid_uncertainty_band", action="store_false")
    ap.set_defaults(grid_uncertainty_band=True)
    ap.add_argument("--grid_plot_glitch_trace", "--grid-plot-glitch-trace", dest="grid_plot_glitch_trace", action="store_true")
    ap.add_argument("--no_grid_plot_glitch_trace", "--no-grid-plot-glitch-trace", dest="grid_plot_glitch_trace", action="store_false")
    ap.set_defaults(grid_plot_glitch_trace=True)

    return parser


# -----------------------------------------------------------------------------
# Paired metric evaluation
# -----------------------------------------------------------------------------

def cmd_run_metrics(args):
    outdir = _resolve_path(args.outdir)
    _ensure_dir(outdir)
    csv_path = _resolve_path(args.csv) if args.csv else os.path.join(outdir, "glitch_metrics_all.csv")
    _log("[setup] outputs")

    done_ids = set()
    if args.resume and os.path.exists(csv_path):
        try:
            with open(csv_path, "r", newline="") as f:
                r = csv.DictReader(f)
                for row in r:
                    try:
                        done_ids.add(int(row["pair_id"]))
                    except Exception:
                        pass
            _log("[resume] found %d completed pair_ids" % len(done_ids), verbose_only=True)
        except Exception as e:
            _log("[resume] failed reading csv: %s" % str(e), verbose_only=True)

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    amp_enabled = bool(args.amp and device.type == "cuda")

    _log("[model] loading checkpoint")
    ckpt = torch.load(args.ckpt, map_location=device)
    model, args_in, meta_dim_ckpt = build_model_from_ckpt(ckpt, device)
    T = int(args_in.get("T", ckpt.get("preproc_contract", {}).get("T", 1000)))
    diffusion = CustomDiffusion(T=T, device=str(device))
    preproc = ckpt.get("preproc_contract", {}) or {}

    meta_dim_train = int(preproc.get("meta_dim", args_in.get("meta_dim", meta_dim_ckpt)))
    if meta_dim_train > 0 and meta_dim_train != 1:
        raise RuntimeError("This script is for f_median-only checkpoints (meta_dim=1). Found meta_dim=%d." % meta_dim_train)

    sca_keys = list(preproc.get("meta_scalar_keys", []))
    meta_mean = None
    meta_std = None
    stats_path = _find_meta_stats_path(args.ckpt, args.meta_stats)
    if meta_dim_train > 0 and stats_path and os.path.exists(stats_path):
        st = np.load(stats_path, allow_pickle=True)
        meta_mean = np.asarray(st["mean"], dtype=np.float32).reshape(-1)
        meta_std = np.asarray(st["std"], dtype=np.float32).reshape(-1)
        if meta_mean.size != meta_dim_train or meta_std.size != meta_dim_train:
            meta_mean = None
            meta_std = None

    if not _pycbc_available():
        raise RuntimeError("PyCBC is required for this script because match score is computed with PyCBC.")

    run_cfg = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "ckpt": os.path.abspath(args.ckpt),
        "data_no": os.path.abspath(args.data_no),
        "data_gl": os.path.abspath(args.data_gl),
        "device": str(device),
        "amp": bool(amp_enabled),
        "steps": int(args.steps),
        "t0": int(args.t0),
        "schedule": str(args.schedule),
        "init": str(args.init),
        "n_avg": int(args.n_avg),
        "selfcond_ema": float(args.selfcond_ema),
        "eta_lowt": float(args.eta_lowt),
        "eta_tcut": int(args.eta_tcut),
        "sigma_mode": str(args.sigma_mode),
        "sigma_fixed": float(args.sigma_fixed),
        "plot_clean_td": str(args.plot_clean_td),
        "match_psd": str(args.match_psd),
        "glitch_win_sigma": float(args.glitch_win_sigma),
        "glitch_thr_frac": float(args.glitch_thr_frac),
        "csv": csv_path,
    }
    with open(os.path.join(outdir, "run_config.json"), "w") as f:
        json.dump(run_cfg, f, indent=2)

    fields = [
        "pair_id",
        "orig_idx",
        "m1",
        "m2",
        "q",
        "chirp_mass",
        "inj_snr",
        "no_global_match_noisy",
        "no_global_match_recon",
        "gl_global_match_noisy",
        "gl_global_match_recon",
        "no_win_mae_noisy",
        "no_win_mae_recon",
        "gl_win_mae_noisy",
        "gl_win_mae_recon",
        "d_global_match_recon",
        "d_win_mae_recon",
        "glitch_count",
        "type_combo_unique",
        "max_glitch_snr",
        "mean_glitch_snr",
        "glitch_union_duration",
        "glitch_window_npts",
        "glitch_overlaps_merger_window",
        "min_abs_t0_to_merger",
        "f0_strongest",
        "f0_nearest_merger",
        "Q_strongest",
        "chirp_rate_strongest",
        "strongest_t0",
        "nearest_t0",
    ]

    idxs_req = _parse_idx_list(args.idx_list)

    t_all0 = time.time()
    _log("[data] opening paired H5 files")
    with h5py.File(args.data_no, "r") as f_no, h5py.File(args.data_gl, "r") as f_gl:
        pairs = _build_pair_mapping(f_no, f_gl)
        if len(pairs) == 0:
            raise RuntimeError("No paired samples found between the two H5 files.")

        if idxs_req is None:
            if args.idx_every is not None and args.idx_max is not None:
                req = set(range(0, int(args.idx_max), int(args.idx_every)))
                pairs = [x for x in pairs if x[1] in req or x[2] in req]
            elif args.idx is not None:
                pairs = [x for x in pairs if x[1] == int(args.idx) or x[2] == int(args.idx)]
        else:
            req = set(int(i) for i in idxs_req)
            pairs = [x for x in pairs if x[1] in req or x[2] in req]

        pending = [x for x in pairs if int(x[0][0]) not in done_ids]
        if len(pending) == 0:
            _log("[done] nothing to do")
            _log("[out] csv: %s" % csv_path)
            return

        _log("[run] paired samples")
        use_tqdm = (tqdm is not None) and (not bool(getattr(args, "no_tqdm", False))) and (not bool(getattr(args, "quiet", False)))
        iterator = tqdm(pending, total=len(pending), desc="glitch_metrics", dynamic_ncols=True) if use_tqdm else pending

        done = 0
        for it, (pair_key, idx_no, idx_gl) in enumerate(iterator):
            t0_wall = time.time()
            pair_id, orig_idx = int(pair_key[0]), int(pair_key[1])

            no_res = evaluate_one(
                f_no, idx_no, model, diffusion, args_in, preproc, device, amp_enabled, args, meta_mean, meta_std, sca_keys
            )
            gl_res = evaluate_one(
                f_gl, idx_gl, model, diffusion, args_in, preproc, device, amp_enabled, args, meta_mean, meta_std, sca_keys
            )

            no_global_match_noisy = _pycbc_match(no_res["clean_td"], no_res["noisy_td"], no_res["P_sl"], no_res["fs"], no_res["f_low"], args.match_psd)
            no_global_match_recon = _pycbc_match(no_res["clean_td"], no_res["recon_td"], no_res["P_sl"], no_res["fs"], no_res["f_low"], args.match_psd)
            gl_global_match_noisy = _pycbc_match(gl_res["clean_td"], gl_res["noisy_td"], gl_res["P_sl"], gl_res["fs"], gl_res["f_low"], args.match_psd)
            gl_global_match_recon = _pycbc_match(gl_res["clean_td"], gl_res["recon_td"], gl_res["P_sl"], gl_res["fs"], gl_res["f_low"], args.match_psd)

            win_mask = _load_glitch_window_mask(
                f_gl,
                idx_gl,
                gl_res["slice"],
                gl_res["times_sl"],
                glitch_win_sigma=float(args.glitch_win_sigma),
                glitch_thr_frac=float(args.glitch_thr_frac),
            )

            if not np.any(win_mask):
                no_win_mae_noisy = float("nan")
                no_win_mae_recon = float("nan")
                gl_win_mae_noisy = float("nan")
                gl_win_mae_recon = float("nan")
            else:
                no_win_mae_noisy = _mae(no_res["clean_td"][win_mask], no_res["noisy_td"][win_mask])
                no_win_mae_recon = _mae(no_res["clean_td"][win_mask], no_res["recon_td"][win_mask])
                gl_win_mae_noisy = _mae(gl_res["clean_td"][win_mask], gl_res["noisy_td"][win_mask])
                gl_win_mae_recon = _mae(gl_res["clean_td"][win_mask], gl_res["recon_td"][win_mask])

            row = {
                "pair_id": int(pair_id),
                "orig_idx": int(orig_idx),
                "m1": float(gl_res["m1"]),
                "m2": float(gl_res["m2"]),
                "q": float(gl_res["q"]),
                "chirp_mass": float(gl_res["chirp_mass"]),
                "inj_snr": float(gl_res["inj_snr"]),
                "no_global_match_noisy": float(no_global_match_noisy),
                "no_global_match_recon": float(no_global_match_recon),
                "gl_global_match_noisy": float(gl_global_match_noisy),
                "gl_global_match_recon": float(gl_global_match_recon),
                "no_win_mae_noisy": float(no_win_mae_noisy),
                "no_win_mae_recon": float(no_win_mae_recon),
                "gl_win_mae_noisy": float(gl_win_mae_noisy),
                "gl_win_mae_recon": float(gl_win_mae_recon),
                "d_global_match_recon": float(gl_global_match_recon - no_global_match_recon) if np.isfinite(gl_global_match_recon) and np.isfinite(no_global_match_recon) else float("nan"),
                "d_win_mae_recon": float(gl_win_mae_recon - no_win_mae_recon) if np.isfinite(gl_win_mae_recon) and np.isfinite(no_win_mae_recon) else float("nan"),
                "glitch_count": _safe_item(f_gl["glitch_count"][idx_gl]) if "glitch_count" in f_gl else float("nan"),
                "type_combo_unique": _decode_h5_str(f_gl["type_combo_unique"][idx_gl]) if "type_combo_unique" in f_gl else "",
                "max_glitch_snr": _safe_item(f_gl["max_glitch_snr"][idx_gl]) if "max_glitch_snr" in f_gl else float("nan"),
                "mean_glitch_snr": _safe_item(f_gl["mean_glitch_snr"][idx_gl]) if "mean_glitch_snr" in f_gl else float("nan"),
                "glitch_union_duration": _safe_item(f_gl["glitch_union_duration"][idx_gl]) if "glitch_union_duration" in f_gl else float("nan"),
                "glitch_window_npts": _safe_item(f_gl["glitch_window_npts"][idx_gl]) if "glitch_window_npts" in f_gl else float(np.sum(win_mask)),
                "glitch_overlaps_merger_window": _safe_item(f_gl["glitch_overlaps_merger_window"][idx_gl]) if "glitch_overlaps_merger_window" in f_gl else float("nan"),
                "min_abs_t0_to_merger": _safe_item(f_gl["min_abs_t0_to_merger"][idx_gl]) if "min_abs_t0_to_merger" in f_gl else float("nan"),
                "f0_strongest": _safe_item(f_gl["f0_strongest"][idx_gl]) if "f0_strongest" in f_gl else float("nan"),
                "f0_nearest_merger": _safe_item(f_gl["f0_nearest_merger"][idx_gl]) if "f0_nearest_merger" in f_gl else float("nan"),
                "Q_strongest": _safe_item(f_gl["Q_strongest"][idx_gl]) if "Q_strongest" in f_gl else float("nan"),
                "chirp_rate_strongest": _safe_item(f_gl["chirp_rate_strongest"][idx_gl]) if "chirp_rate_strongest" in f_gl else float("nan"),
                "strongest_t0": _safe_item(f_gl["strongest_t0"][idx_gl]) if "strongest_t0" in f_gl else float("nan"),
                "nearest_t0": _safe_item(f_gl["nearest_t0"][idx_gl]) if "nearest_t0" in f_gl else float("nan"),
            }
            _append_csv_row(csv_path, fields, row)

            if int(args.print_every) > 0 and ((it % int(args.print_every)) == 0):
                dt = time.time() - t0_wall
                msg = (
                    "[progress] pair_id=%d idx_no=%d idx_gl=%d done in %.2fs | "
                    "no_match_recon=%.4f gl_match_recon=%.4f | no_win_mae_recon=%.4e gl_win_mae_recon=%.4e"
                    % (
                        pair_id,
                        idx_no,
                        idx_gl,
                        dt,
                        no_global_match_recon,
                        gl_global_match_recon,
                        no_win_mae_recon,
                        gl_win_mae_recon,
                    )
                )
                if tqdm is not None and hasattr(iterator, "write"):
                    iterator.write(msg)
                else:
                    _log(msg)

            if tqdm is not None and hasattr(iterator, "set_postfix"):
                iterator.set_postfix(
                    pair_id=int(pair_id),
                    match=float(gl_global_match_recon) if np.isfinite(gl_global_match_recon) else float("nan"),
                    win_mae=float(gl_win_mae_recon) if np.isfinite(gl_win_mae_recon) else float("nan"),
                )

            done += 1

    _log("[done] processed %d paired samples in %.2fs" % (done, time.time() - t_all0))
    _log("[out] csv: %s" % csv_path)
    _log("[out] run_config: %s" % os.path.join(outdir, "run_config.json"))


# -----------------------------------------------------------------------------
# Quantitative plotting workflow
# -----------------------------------------------------------------------------

def cmd_plot(args):
    plot_groups = {
        "all": [
            "match_by_signal_snr",
            "penalty_vs_glitch_snr",
            "match_vs_glitch_properties",
            "match_by_glitch_type",
            "local_mae_change_vs_glitch_snr",
        ],
    }

    plot_aliases = {
        "match_by_signal_snr": "match_by_signal_snr",
        "match_by_snr": "match_by_signal_snr",
        "penalty_vs_glitch_snr": "penalty_vs_glitch_snr",
        "match_vs_glitch_properties": "match_vs_glitch_properties",
        "match_heatmap": "match_vs_glitch_properties",
        "match_by_glitch_type": "match_by_glitch_type",
        "local_mae_change_vs_glitch_snr": "local_mae_change_vs_glitch_snr",
        "mae_change_vs_glitch_snr": "local_mae_change_vs_glitch_snr",
    }

    if args.list_plots:
        list_available_plots(plot_groups, plot_aliases)
        return

    if args.csv is None or args.outdir is None:
        raise ValueError("The plot command requires --csv and --outdir unless --list-plots is used.")

    selected_plots = expand_plot_selection(args.plots, plot_groups, plot_aliases)
    _configure_plot_runtime(args)

    csv_path = Path(_resolve_path(args.csv))
    outdir = Path(_resolve_path(args.outdir))
    summaries_dir = Path(_resolve_path(args.summaries_dir)) if args.summaries_dir else outdir / "summaries"
    _log("[plot] loading csv")
    ensure_dir(outdir)
    ensure_dir(summaries_dir)

    if not csv_path.exists():
        raise FileNotFoundError("Missing plotting CSV: %s" % str(csv_path))

    signal_snr_bins = _parse_float_edges(args.signal_snr_bins, [5, 10, 20, 30])
    glitch_snr_bins = _parse_float_edges(args.glitch_snr_bins, [10, 15, 20, 25, 30])

    df = pd.read_csv(csv_path)
    df = add_plot_columns(
        df,
        signal_snr_bins=signal_snr_bins,
        glitch_snr_bins=glitch_snr_bins,
    )

    type_order = [x.strip() for x in str(args.type_order).split(",") if x.strip()]
    snr_order = _bin_labels_from_edges(signal_snr_bins)

    default_property_bin_count = max(1, int(args.property_bin_count))
    f0_bin_count = max(
        1,
        int(args.property_f0_bin_count)
        if args.property_f0_bin_count is not None
        else default_property_bin_count,
    )
    duration_bin_count = max(
        1,
        int(args.property_duration_bin_count)
        if args.property_duration_bin_count is not None
        else default_property_bin_count,
    )
    derived_color = str(args.derived_color)
    if args.heatmap_label_decimals is not None:
        heatmap_x_decimals = max(0, int(args.heatmap_label_decimals))
        heatmap_y_decimals = max(0, int(args.heatmap_label_decimals))
    else:
        heatmap_x_decimals = max(0, int(args.heatmap_x_label_decimals))
        heatmap_y_decimals = max(0, int(args.heatmap_y_label_decimals))

    if args.property_f0_bins:
        f_bins = _parse_float_edges(args.property_f0_bins, None)
    else:
        f_bins = _auto_edges_from_series(
            df["f0_strongest"].to_numpy(dtype=float),
            f0_bin_count,
            fallback_min=0.0,
            fallback_max=1.0,
        )

    if args.property_duration_bins:
        dur_bins = _parse_float_edges(args.property_duration_bins, None)
    else:
        dur_bins = _auto_edges_from_series(
            df["glitch_union_duration"].to_numpy(dtype=float),
            duration_bin_count,
            fallback_min=0.0,
            fallback_max=1.0,
        )

    penalty_hist_edges = _resolve_histogram_edges(
        df["max_glitch_snr"].to_numpy(dtype=float),
        n_bins=int(args.penalty_hist_bins),
        explicit_edges=args.penalty_hist_edges,
        x_min=args.penalty_trend_x_min,
        x_max=args.penalty_trend_x_max,
    )
    mae_hist_edges = _resolve_histogram_edges(
        df["max_glitch_snr"].to_numpy(dtype=float),
        n_bins=int(args.mae_hist_bins),
        explicit_edges=args.mae_hist_edges,
        x_min=args.mae_trend_x_min,
        x_max=args.mae_trend_x_max,
    )

    plot_settings = {
        "csv": str(csv_path),
        "outdir": str(outdir),
        "summaries_dir": str(summaries_dir),
        "selected_plots": selected_plots,
        "penalty_definition": "no_global_match_recon - gl_global_match_recon",
        "derived_metric_color": derived_color,
        "bar_edge_color": PLOT_EDGE_COLOR,
        "bar_edge_width": float(PLOT_EDGE_WIDTH),
        "penalty_plot_style": str(args.penalty_plot_style),
        "mae_plot_style": str(args.mae_plot_style),
        "penalty_hist_bins": int(args.penalty_hist_bins),
        "mae_hist_bins": int(args.mae_hist_bins),
        "penalty_hist_edges": [float(x) for x in penalty_hist_edges],
        "mae_hist_edges": [float(x) for x in mae_hist_edges],
        "penalty_hist_stat": str(args.penalty_hist_stat),
        "mae_hist_stat": str(args.mae_hist_stat),
        "penalty_hist_min_count": int(args.penalty_hist_min_count),
        "mae_hist_min_count": int(args.mae_hist_min_count),
        "hist_xtick_rotation": float(args.hist_xtick_rotation),
        "hist_x_label_mode": str(args.hist_x_label_mode),
        "hist_label_every": int(args.hist_label_every),
        "property_bin_count": int(default_property_bin_count),
        "property_f0_bin_count": int(f0_bin_count),
        "property_duration_bin_count": int(duration_bin_count),
        "heatmap_x_label_decimals": int(heatmap_x_decimals),
        "heatmap_y_label_decimals": int(heatmap_y_decimals),
        "paper_style": bool(args.paper_style),
        "save_formats": list(_SAVE_FORMATS),
        "hide_titles": bool(args.hide_titles),
        "hist_bar_width_frac": float(args.hist_bar_width_frac),
        "heatmap_cmap": str(args.heatmap_cmap),
        "heatmap_vmin": float(args.heatmap_vmin),
        "heatmap_vmax": float(args.heatmap_vmax),
        "signal_snr_bins": [float(x) for x in signal_snr_bins],
        "glitch_snr_bins": [float(x) for x in glitch_snr_bins],
        "property_f0_bins": [float(x) for x in f_bins],
        "property_duration_bins": [float(x) for x in dur_bins],
        "type_order": type_order,
        "penalty_percentile_range": str(args.penalty_percentile_range),
        "mae_percentile_range": str(args.mae_percentile_range),
        "penalty_plot_frac": float(args.penalty_plot_frac),
        "mae_plot_frac": float(args.mae_plot_frac),
        "plot_random_seed": int(args.plot_random_seed),
        "dpi": int(args.dpi),
        "min_heatmap_count": int(args.min_heatmap_count),
        "signal_snr_xtick_rotation": float(args.signal_snr_xtick_rotation),
        "penalty_trend_method": str(args.penalty_trend_method),
        "mae_trend_method": str(args.mae_trend_method),
        "penalty_trend_step": float(args.penalty_trend_step),
        "mae_trend_step": float(args.mae_trend_step),
        "penalty_window_half_width": float(args.penalty_window_half_width),
        "mae_window_half_width": float(args.mae_window_half_width),
        "penalty_min_window_count": int(args.penalty_min_window_count),
        "mae_min_window_count": int(args.mae_min_window_count),
        "penalty_band_style": str(args.penalty_band_style),
        "mae_band_style": str(args.mae_band_style),
        "penalty_band_percentiles": str(args.penalty_band_percentiles),
        "mae_band_percentiles": str(args.mae_band_percentiles),
        "penalty_error_display": str(args.penalty_error_display),
        "mae_error_display": str(args.mae_error_display),
        "penalty_error_every": int(args.penalty_error_every),
        "mae_error_every": int(args.mae_error_every),
        "trend_band_alpha": float(args.trend_band_alpha),
        "trend_error_alpha": float(args.trend_error_alpha),
        "trend_error_capsize": float(args.trend_error_capsize),
        "penalty_trend_x_min": None if args.penalty_trend_x_min is None else float(args.penalty_trend_x_min),
        "penalty_trend_x_max": None if args.penalty_trend_x_max is None else float(args.penalty_trend_x_max),
        "mae_trend_x_min": None if args.mae_trend_x_min is None else float(args.mae_trend_x_min),
        "mae_trend_x_max": None if args.mae_trend_x_max is None else float(args.mae_trend_x_max),
        "penalty_lowess_frac": float(args.penalty_lowess_frac),
        "mae_lowess_frac": float(args.mae_lowess_frac),
        "penalty_lowess_it": int(args.penalty_lowess_it),
        "mae_lowess_it": int(args.mae_lowess_it),
        "scatter_alpha": float(args.scatter_alpha),
        "scatter_size": float(args.scatter_size),
        "penalty_scatter_clip_mode": str(args.penalty_scatter_clip_mode),
        "mae_scatter_clip_mode": str(args.mae_scatter_clip_mode),
        "penalty_scatter_clip_factor": float(args.penalty_scatter_clip_factor),
        "mae_scatter_clip_factor": float(args.mae_scatter_clip_factor),
        "statsmodels_lowess_available": bool(_HAS_STATSMODELS_LOWESS),
    }
    with open(summaries_dir / "plot_settings.json", "w") as f:
        json.dump(plot_settings, f, indent=2)

    def do_match_by_signal_snr():
        summary = grouped_bar_summary(df, "snr_bin", snr_order, BAR_NO_COL, BAR_GL_COL)
        save_df(summary, summaries_dir / "match_by_signal_snr_summary.csv")
        plot_grouped_bar(
            summary,
            "snr_bin",
            "Match by Signal SNR",
            "Signal SNR bin",
            "Mean match",
            outdir / "01_match_by_signal_snr.png",
            args.dpi,
            y_bounds=(0.0, 1.0),
            x_tick_rotation=float(args.signal_snr_xtick_rotation),
            x_tick_ha="right",
        )

    def do_penalty_vs_glitch_snr():
        if str(args.penalty_plot_style).lower().strip() == "histogram":
            summary = binned_metric_summary(
                df,
                "max_glitch_snr",
                PENALTY_COL,
                penalty_hist_edges,
                stat=str(args.penalty_hist_stat),
                band_style=str(args.penalty_band_style),
                band_percentiles=str(args.penalty_band_percentiles),
                percentile_range=args.penalty_percentile_range,
                min_count=int(args.penalty_hist_min_count),
            )
            save_df(summary, summaries_dir / "penalty_vs_glitch_snr_histogram_summary.csv")
            plot_binned_metric_histogram(
                summary,
                "Match-Score Penalty Against Glitch SNR",
                "Maximum glitch SNR",
                "Mean match-score penalty",
                outdir / "02_penalty_vs_glitch_snr.png",
                args.dpi,
                color=derived_color,
                x_tick_rotation=float(args.hist_xtick_rotation),
                min_count=int(args.penalty_hist_min_count),
                zero_line=True,
                x_label_mode=str(args.hist_x_label_mode),
                label_every=int(args.hist_label_every),
            )
            return

        plot_scatter_with_trend(
            df,
            "max_glitch_snr",
            PENALTY_COL,
            "Match-Score Penalty Against Glitch SNR",
            "Maximum glitch SNR",
            "Match-score penalty",
            outdir / "02_penalty_vs_glitch_snr.png",
            args.dpi,
            bin_edges=glitch_snr_bins,
            line_color=derived_color,
            scatter_color=derived_color,
            scatter_size=float(args.scatter_size),
            scatter_alpha=float(args.scatter_alpha),
            trend_method=str(args.penalty_trend_method),
            trend_stat="median",
            band_style=str(args.penalty_band_style),
            band_percentiles=str(args.penalty_band_percentiles),
            percentile_range=args.penalty_percentile_range,
            plot_frac=float(args.penalty_plot_frac),
            random_seed=int(args.plot_random_seed),
            rolling_window_half_width=float(args.penalty_window_half_width),
            rolling_step=float(args.penalty_trend_step),
            lowess_frac=float(args.penalty_lowess_frac),
            lowess_it=int(args.penalty_lowess_it),
            lowess_band_half_width=float(args.penalty_window_half_width),
            min_count=int(args.penalty_min_window_count),
            trend_x_min=args.penalty_trend_x_min,
            trend_x_max=args.penalty_trend_x_max,
            error_display=str(args.penalty_error_display),
            error_every=int(args.penalty_error_every),
            error_capsize=float(args.trend_error_capsize),
            error_alpha=float(args.trend_error_alpha),
            band_alpha=float(args.trend_band_alpha),
            scatter_clip_mode=str(args.penalty_scatter_clip_mode),
            scatter_clip_factor=float(args.penalty_scatter_clip_factor),
        )

    def do_match_vs_glitch_properties():
        heatmap, counts = make_heatmap_table(
            df,
            "f0_strongest",
            "glitch_union_duration",
            BAR_GL_COL,
            f_bins,
            dur_bins,
            args.min_heatmap_count,
        )
        heatmap.to_csv(summaries_dir / "match_vs_glitch_properties_values.csv")
        counts.to_csv(summaries_dir / "match_vs_glitch_properties_counts.csv")
        plot_heatmap(
            heatmap,
            "Match Against Glitch Properties",
            "Glitch frequency (Hz)",
            "Glitch duration (s)",
            "Median match",
            outdir / "03_match_vs_glitch_properties.png",
            args.dpi,
            x_label_decimals=int(heatmap_x_decimals),
            y_label_decimals=int(heatmap_y_decimals),
        )

    def do_match_by_glitch_type():
        summary = grouped_bar_summary(df, "glitch_type_clean", type_order, BAR_NO_COL, BAR_GL_COL)
        save_df(summary, summaries_dir / "match_by_glitch_type_summary.csv")
        plot_grouped_bar(
            summary,
            "glitch_type_clean",
            "Match by Glitch Type",
            "Glitch type",
            "Mean match",
            outdir / "04_match_by_glitch_type.png",
            args.dpi,
            y_bounds=(0.0, 1.0),
        )

    def do_local_mae_change_vs_glitch_snr():
        if str(args.mae_plot_style).lower().strip() == "histogram":
            summary = binned_metric_summary(
                df,
                "max_glitch_snr",
                MAE_DELTA_COL,
                mae_hist_edges,
                stat=str(args.mae_hist_stat),
                band_style=str(args.mae_band_style),
                band_percentiles=str(args.mae_band_percentiles),
                percentile_range=args.mae_percentile_range,
                min_count=int(args.mae_hist_min_count),
            )
            save_df(summary, summaries_dir / "local_mae_change_vs_glitch_snr_histogram_summary.csv")
            plot_binned_metric_histogram(
                summary,
                "Local MAE Increase Against Glitch SNR",
                "Maximum glitch SNR",
                "Mean local MAE increase",
                outdir / "05_local_mae_change_vs_glitch_snr.png",
                args.dpi,
                scientific_y=True,
                color=derived_color,
                x_tick_rotation=float(args.hist_xtick_rotation),
                min_count=int(args.mae_hist_min_count),
                zero_line=True,
                x_label_mode=str(args.hist_x_label_mode),
                label_every=int(args.hist_label_every),
            )
            return

        plot_scatter_with_trend(
            df,
            "max_glitch_snr",
            MAE_DELTA_COL,
            "Local MAE Increase Against Glitch SNR",
            "Maximum glitch SNR",
            "Local MAE increase",
            outdir / "05_local_mae_change_vs_glitch_snr.png",
            args.dpi,
            bin_edges=glitch_snr_bins,
            line_color=derived_color,
            scatter_color=derived_color,
            scatter_size=float(args.scatter_size),
            scatter_alpha=float(args.scatter_alpha),
            scientific_y=True,
            trend_method=str(args.mae_trend_method),
            trend_stat="median",
            band_style=str(args.mae_band_style),
            band_percentiles=str(args.mae_band_percentiles),
            percentile_range=args.mae_percentile_range,
            plot_frac=float(args.mae_plot_frac),
            random_seed=int(args.plot_random_seed),
            rolling_window_half_width=float(args.mae_window_half_width),
            rolling_step=float(args.mae_trend_step),
            lowess_frac=float(args.mae_lowess_frac),
            lowess_it=int(args.mae_lowess_it),
            lowess_band_half_width=float(args.mae_window_half_width),
            min_count=int(args.mae_min_window_count),
            trend_x_min=args.mae_trend_x_min,
            trend_x_max=args.mae_trend_x_max,
            error_display=str(args.mae_error_display),
            error_every=int(args.mae_error_every),
            error_capsize=float(args.trend_error_capsize),
            error_alpha=float(args.trend_error_alpha),
            band_alpha=float(args.trend_band_alpha),
            scatter_clip_mode=str(args.mae_scatter_clip_mode),
            scatter_clip_factor=float(args.mae_scatter_clip_factor),
        )

    plot_funcs = {
        "match_by_signal_snr": do_match_by_signal_snr,
        "penalty_vs_glitch_snr": do_penalty_vs_glitch_snr,
        "match_vs_glitch_properties": do_match_vs_glitch_properties,
        "match_by_glitch_type": do_match_by_glitch_type,
        "local_mae_change_vs_glitch_snr": do_local_mae_change_vs_glitch_snr,
    }

    _log("[plot] generating figures")
    for plot_key in selected_plots:
        plot_funcs[plot_key]()
        _log("[plot] saved %s" % plot_key, verbose_only=True)

    _log("[done] plots: %s" % outdir)
    _log("[out] summaries: %s" % summaries_dir)

# -----------------------------------------------------------------------------
# Entry point
# -----------------------------------------------------------------------------

def main():
    parser = build_parser()
    args = parser.parse_args()
    _set_log_flags(args)

    for name in ("ckpt", "data_no", "data_gl", "outdir", "csv", "meta_stats", "summaries_dir"):
        if hasattr(args, name) and getattr(args, name) is not None:
            setattr(args, name, _resolve_path(getattr(args, name)))

    if args.command == "run_metrics":
        cmd_run_metrics(args)
    elif args.command == "plot":
        cmd_plot(args)
    elif args.command == "plot_grid2x3":
        cmd_plot_grid2x3(args)
    else:
        raise ValueError("Unknown command: %s" % str(args.command))


if __name__ == "__main__":
    main()

