# Gravitational-wave dataset generation for diffusion-model training and evaluation.
# Supports aLIGO and ET-B detector noise, controlled ET-B noise transfer,
# glitch injection, fixed-length snapshots, and crash-safe checkpointing.

# -----------------------------------------------------------------------------
# Imports
# -----------------------------------------------------------------------------
import argparse
import time
from collections import Counter
import hashlib
import re
import shutil
import json
import os
from contextlib import contextmanager, redirect_stderr
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import h5py
import numpy as np
from scipy import signal

from pycbc.detector import Detector
from pycbc.filter import sigma
from pycbc.noise import noise_from_psd
from pycbc.psd import aLIGOZeroDetHighPower, from_txt
from pycbc.types import FrequencySeries, TimeSeries
from pycbc.waveform import get_td_waveform

try:
    from tqdm import tqdm
    HAS_TQDM = True
except Exception:
    HAS_TQDM = False


# -----------------------------------------------------------------------------
# Shared configuration and utilities
# -----------------------------------------------------------------------------


PSD_CACHE: Dict[str, Any] = {}
ET_TABLE_CACHE: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
ET_PSD_CACHE: Dict[str, Any] = {}


CHECKPOINT_SCHEMA_VERSION = 1
_CHECKPOINT_CHUNK_RE = re.compile(r"^chunk_(\d{9})_(\d{9})\.h5$")


_APPROXIMANT_ALIASES = {
    "phenomd": "IMRPhenomD",
    "imrphenomd": "IMRPhenomD",
    "seobnrv4": "SEOBNRv4",
}


def normalize_approximant(name: str) -> str:
    value = str(name).strip()
    if value == "":
        raise ValueError("approximant cannot be empty")
    return _APPROXIMANT_ALIASES.get(value.lower(), value)


def resolve_path(path: str) -> str:
    return str(Path(path).expanduser().resolve())


def log(message: str) -> None:
    print(message, flush=True)


@contextmanager
def quiet_external_errors(enabled: bool):
    if not enabled:
        yield
        return
    with open(os.devnull, "w") as devnull, redirect_stderr(devnull):
        yield


@dataclass
class GlitchConfig:
    enabled: bool = True

    glitch_type: str = "hybrid"
    hybrid_p_chirplet: float = 0.5

    overlap_mode: str = "auto"
    overlap_probability: float = 0.5
    inside_window: float = 0.4
    t_margin_outside: float = 1.5
    premerger_only: bool = False
    premerger_frac_min: Optional[float] = None
    premerger_frac_max: Optional[float] = None

    no_overlap: bool = False
    min_sep_sigma: float = 6.0
    max_time_tries: int = 50

    snr_mode: str = "fixed"
    snr_min: float = 10.0
    snr_max: float = 30.0
    snr_mean: float = 20.0
    snr_std: float = 5.0
    SNR_glitch: float = 20.0

    f0_mode: str = "fixed"
    f0: float = 120.0
    f0_min: float = 80.0
    f0_max: float = 300.0

    Q_mode: str = "fixed"
    Q: float = 12.0
    Q_min: float = 4.0
    Q_max: float = 40.0

    chirp_rate_mode: str = "fixed"
    chirp_rate: float = 0.0
    chirp_rate_min: float = -300.0
    chirp_rate_max: float = 300.0

    phase: float = 0.0
    randomize_phase: bool = True
    jitter_f0_frac: float = 0.05
    jitter_Q_frac: float = 0.10

    window_sigma: float = 6.0
    merger_window_left: float = -0.10
    merger_window_right: float = 0.05


@dataclass
class ETConfig:
    psd_file: str = "src/ETB_PSD/ETB_PSD.txt"
    psd_input: str = "asd"
    label: str = "ET-B"



def ensure_dir(path: str) -> None:
    if path:
        Path(path).expanduser().mkdir(parents=True, exist_ok=True)


def maybe_tqdm(iterable, total=None, desc=None, use_tqdm: bool = True):
    if use_tqdm and HAS_TQDM:
        return tqdm(iterable, total=total, desc=desc, dynamic_ncols=True)
    return iterable


# -----------------------------------------------------------------------------
# Glitch generation
# -----------------------------------------------------------------------------

def compute_sigma_from_f0_Q(f0: float, Q: float) -> float:
    return float(Q) / (np.sqrt(2.0) * np.pi * float(f0))


def sine_gaussian_waveform(
    t: np.ndarray,
    t0: float,
    f0: float,
    sigma_t: float,
    phase: float = 0.0,
) -> np.ndarray:
    env = np.exp(-((t - t0) ** 2) / (2.0 * sigma_t ** 2))
    return env * np.cos(2.0 * np.pi * f0 * (t - t0) + phase)


def chirplet_waveform(
    t: np.ndarray,
    t0: float,
    f0: float,
    sigma_t: float,
    chirp_rate: float,
    phase: float = 0.0,
) -> np.ndarray:
    tau = t - t0
    env = np.exp(-(tau ** 2) / (2.0 * sigma_t ** 2))
    phase_inst = 2.0 * np.pi * (f0 * tau + 0.5 * chirp_rate * tau ** 2) + phase
    return env * np.cos(phase_inst)


def _loguniform(rng: np.random.Generator, a: float, b: float) -> float:
    a = max(float(a), 1e-12)
    b = max(float(b), a * 1.000001)
    return float(np.exp(rng.uniform(np.log(a), np.log(b))))


def _truncnorm(
    rng: np.random.Generator,
    mean: float,
    std: float,
    a: float,
    b: float,
    max_tries: int = 200,
) -> float:
    mean = float(mean)
    std = float(max(std, 1e-12))
    a = float(a)
    b = float(b)
    for _ in range(int(max_tries)):
        x = float(rng.normal(mean, std))
        if a <= x <= b:
            return x
    return float(np.clip(mean, a, b))


def sample_param(
    rng: np.random.Generator,
    mode: str,
    fixed: float,
    vmin: float,
    vmax: float,
    mean: Optional[float] = None,
    std: Optional[float] = None,
) -> float:
    mode = str(mode).lower()
    if mode == "fixed":
        return float(fixed)
    if mode == "uniform":
        return float(rng.uniform(float(vmin), float(vmax)))
    if mode == "loguniform":
        return _loguniform(rng, vmin, vmax)
    if mode == "truncnorm":
        if mean is None or std is None:
            raise ValueError("truncnorm mode requires mean and std")
        return _truncnorm(rng, mean, std, vmin, vmax)
    raise ValueError("Unknown sampling mode '%s'" % mode)


def resolve_glitch_type(rng: np.random.Generator, cfg: GlitchConfig) -> str:
    gt = str(cfg.glitch_type).lower()
    if gt == "hybrid":
        return "chirplet" if float(rng.random()) < float(cfg.hybrid_p_chirplet) else "sine_gaussian"
    return gt


def draw_glitch_count_from_probs(
    rng: np.random.Generator,
    p0: float,
    p1: float,
    p2: float,
) -> int:
    probs = np.asarray([float(p0), float(p1), float(p2)], dtype=np.float64)
    probs = np.clip(probs, 0.0, None)
    if float(probs.sum()) <= 0.0:
        raise ValueError("At least one of p0, p1, p2 must be positive")
    probs = probs / probs.sum()
    return int(rng.choice(np.array([0, 1, 2], dtype=np.int64), p=probs))


def _pick_t0(
    rng: np.random.Generator,
    time_rel: np.ndarray,
    cfg: GlitchConfig,
    merger_time: float = 0.0,
    mode_resolved: Optional[str] = None,
) -> float:
    mode = str(mode_resolved or cfg.overlap_mode).lower()
    if mode == "auto":
        mode = "inside" if float(rng.random()) < float(cfg.overlap_probability) else "outside"

    if mode == "inside":
        if bool(cfg.premerger_only):
            if cfg.premerger_frac_min is not None and cfg.premerger_frac_max is not None:
                pre_avail = max(float(merger_time - time_rel[0]), 0.0)
                lo = float(np.clip(cfg.premerger_frac_min, 0.0, 1.0))
                hi = float(np.clip(cfg.premerger_frac_max, 0.0, 1.0))
                if hi < lo:
                    lo, hi = hi, lo
                frac = float(rng.uniform(lo, hi))
                return float(merger_time - frac * pre_avail)

            half_w = float(cfg.inside_window) / 2.0
            pre_avail = max(float(merger_time - time_rel[0]), 0.0)
            half_w_eff = min(half_w, pre_avail)
            return float(rng.uniform(merger_time - half_w_eff, merger_time))

        half_w = float(cfg.inside_window) / 2.0
        return float(rng.uniform(merger_time - half_w, merger_time + half_w))

    for _ in range(int(cfg.max_time_tries)):
        cand = float(rng.uniform(time_rel[0], time_rel[-1]))
        if abs(cand - float(merger_time)) > float(cfg.t_margin_outside):
            return cand

    return float(time_rel[0] + 0.9 * (time_rel[-1] - time_rel[0]))


def _pick_t0_nonoverlap(
    rng: np.random.Generator,
    time_rel: np.ndarray,
    cfg: GlitchConfig,
    sigma_t: float,
    existing: Sequence[Tuple[float, float]],
    merger_time: float = 0.0,
) -> float:
    if (not bool(cfg.no_overlap)) or len(existing) == 0:
        return _pick_t0(rng, time_rel, cfg, merger_time=merger_time)

    best_t0 = None
    best_minsep = -1.0

    for _ in range(int(cfg.max_time_tries) * 5):
        t0 = _pick_t0(rng, time_rel, cfg, merger_time=merger_time)
        ok = True
        minsep = 1e30
        for t_prev, sigma_prev in existing:
            req = float(cfg.min_sep_sigma) * (float(sigma_t) + float(sigma_prev))
            sep = abs(float(t0) - float(t_prev))
            minsep = min(minsep, sep)
            if sep <= req:
                ok = False
                break
        if ok:
            return float(t0)
        if minsep > best_minsep:
            best_minsep = float(minsep)
            best_t0 = float(t0)

    if best_t0 is not None:
        return float(best_t0)
    return _pick_t0(rng, time_rel, cfg, merger_time=merger_time)


def compute_glitch_bounds(
    time_rel: np.ndarray,
    t0: float,
    sigma_t: float,
    window_sigma: float,
) -> Dict[str, Any]:
    lo = float(t0 - float(window_sigma) * float(sigma_t))
    hi = float(t0 + float(window_sigma) * float(sigma_t))
    lo = max(lo, float(time_rel[0]))
    hi = min(hi, float(time_rel[-1]))
    if hi < lo:
        lo, hi = hi, lo

    idx = np.where((time_rel >= lo) & (time_rel <= hi))[0]
    if idx.size == 0:
        idx_start = 0
        idx_end = -1
    else:
        idx_start = int(idx[0])
        idx_end = int(idx[-1])

    return {
        "t_start": float(lo),
        "t_end": float(hi),
        "idx_start": int(idx_start),
        "idx_end": int(idx_end),
        "npts": int(max(idx.size, 0)),
    }


def build_glitch(
    rng: np.random.Generator,
    time_rel: np.ndarray,
    glitch_cfg: GlitchConfig,
    psd,
    delta_t: float,
    f_lower: float,
    merger_time: float = 0.0,
    t0_override: Optional[float] = None,
    type_override: Optional[str] = None,
    snr_override: Optional[float] = None,
    f0_override: Optional[float] = None,
    Q_override: Optional[float] = None,
    chirp_rate_override: Optional[float] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    gtype = str(type_override or glitch_cfg.glitch_type).lower()
    if gtype == "hybrid":
        gtype = "chirplet" if float(rng.random()) < float(glitch_cfg.hybrid_p_chirplet) else "sine_gaussian"

    f0_base = float(f0_override if f0_override is not None else glitch_cfg.f0)
    Q_base = float(Q_override if Q_override is not None else glitch_cfg.Q)

    f0 = f0_base * (1.0 + float(glitch_cfg.jitter_f0_frac) * (2.0 * float(rng.random()) - 1.0))
    Q = Q_base * (1.0 + float(glitch_cfg.jitter_Q_frac) * (2.0 * float(rng.random()) - 1.0))
    sigma_t = compute_sigma_from_f0_Q(f0, Q)

    if glitch_cfg.randomize_phase:
        phase = float(2.0 * np.pi * rng.random())
    else:
        phase = float(glitch_cfg.phase)

    target_snr = float(snr_override if snr_override is not None else glitch_cfg.SNR_glitch)

    if t0_override is None:
        mode_used = str(glitch_cfg.overlap_mode).lower()
        if mode_used == "auto":
            mode_used = "inside" if float(rng.random()) < float(glitch_cfg.overlap_probability) else "outside"
        t0 = _pick_t0(rng, time_rel, glitch_cfg, merger_time=merger_time, mode_resolved=mode_used)
        mode_resolved = mode_used
    else:
        t0 = float(t0_override)
        mode_resolved = "forced"

    if gtype == "sine_gaussian":
        raw = sine_gaussian_waveform(time_rel, t0=t0, f0=f0, sigma_t=sigma_t, phase=phase)
        chirp_rate_used = 0.0
    elif gtype == "chirplet":
        chirp_rate_used = float(chirp_rate_override if chirp_rate_override is not None else glitch_cfg.chirp_rate)
        raw = chirplet_waveform(
            time_rel,
            t0=t0,
            f0=f0,
            sigma_t=sigma_t,
            chirp_rate=chirp_rate_used,
            phase=phase,
        )
    else:
        raise ValueError("Unsupported glitch type '%s'" % gtype)

    raw_ts = TimeSeries(np.asarray(raw, dtype=np.float64), delta_t=delta_t)
    current_norm = float(sigma(raw_ts, psd=psd, low_frequency_cutoff=f_lower))
    if current_norm <= 0.0:
        scale = 0.0
    else:
        scale = float(target_snr) / float(current_norm)

    glitch = np.asarray(raw * scale, dtype=np.float32)
    glitch_ts = TimeSeries(np.asarray(glitch, dtype=np.float64), delta_t=delta_t)
    bounds = compute_glitch_bounds(time_rel, t0, sigma_t, glitch_cfg.window_sigma)

    meta = {
        "final_f0": float(f0),
        "final_Q": float(Q),
        "sigma_t": float(sigma_t),
        "t0": float(t0),
        "phase_used": float(phase),
        "scale_factor": float(scale),
        "target_SNR": float(target_snr),
        "achieved_SNR": float(sigma(glitch_ts, psd=psd, low_frequency_cutoff=f_lower)),
        "glitch_type": str(gtype),
        "overlap_mode_resolved": str(mode_resolved),
        "chirp_rate_used": float(chirp_rate_used),
        "t_start": float(bounds["t_start"]),
        "t_end": float(bounds["t_end"]),
        "idx_start": int(bounds["idx_start"]),
        "idx_end": int(bounds["idx_end"]),
        "npts": int(bounds["npts"]),
    }
    return glitch, meta


def union_mask_from_meta(length: int, meta_list: Sequence[Dict[str, Any]]) -> np.ndarray:
    mask = np.zeros(int(length), dtype=np.uint8)
    for m in meta_list:
        i0 = int(m.get("idx_start", 0))
        i1 = int(m.get("idx_end", -1))
        if i1 >= i0 and i0 < int(length):
            i0 = max(i0, 0)
            i1 = min(i1, int(length) - 1)
            mask[i0:i1 + 1] = 1
    return mask


def pretty_glitch_type(glitch_type: str) -> str:
    s = str(glitch_type).strip().lower()
    if s in ("sine_gaussian", "sine-gaussian", "sine gaussian"):
        return "Sine Gaussian"
    if s == "chirplet":
        return "Chirplet"
    if s == "":
        return "None"
    return s.replace("_", " ").title()


def summarize_glitch_meta(meta_list: Sequence[Dict[str, Any]], cfg: GlitchConfig) -> Dict[str, Any]:
    if len(meta_list) == 0:
        return {
            "glitch_enabled": 0.0,
            "glitch_count": 0.0,
            "glitch_type_id": 0.0,
            "glitch_t0": 0.0,
            "glitch_f0": 0.0,
            "glitch_Q": 0.0,
            "glitch_sigma_t": 0.0,
            "glitch_phase": 0.0,
            "glitch_scale": 0.0,
            "glitch_snr_target": 0.0,
            "glitch_snr_achieved": 0.0,
            "glitch_chirp_rate": 0.0,
            "glitch_union_t_start": 0.0,
            "glitch_union_t_end": 0.0,
            "glitch_union_duration": 0.0,
            "glitch_window_npts": 0.0,
            "glitch_overlaps_merger_window": 0.0,
            "min_abs_t0_to_merger": 0.0,
            "f0_strongest": 0.0,
            "f0_nearest_merger": 0.0,
            "strongest_t0": 0.0,
            "nearest_t0": 0.0,
            "max_glitch_snr": 0.0,
            "sum_glitch_snr": 0.0,
            "mean_glitch_snr": 0.0,
            "max_sigma_t": 0.0,
            "sum_sigma_t": 0.0,
            "mean_sigma_t": 0.0,
            "Q_strongest": 0.0,
            "chirp_rate_strongest": 0.0,
            "type_combo": "None",
            "type_combo_unique": "None",
            "dominant_meta": {},
        }

    snrs = np.asarray([float(m.get("achieved_SNR", 0.0)) for m in meta_list], dtype=np.float64)
    sigma_ts = np.asarray([float(m.get("sigma_t", 0.0)) for m in meta_list], dtype=np.float64)
    t0s = np.asarray([float(m.get("t0", 0.0)) for m in meta_list], dtype=np.float64)
    f0s = np.asarray([float(m.get("final_f0", 0.0)) for m in meta_list], dtype=np.float64)

    dom_idx = int(np.argmax(snrs))
    dom = dict(meta_list[dom_idx])

    near_idx = int(np.argmin(np.abs(t0s)))

    types_all = [pretty_glitch_type(str(m.get("glitch_type", ""))) for m in meta_list]
    type_combo = " + ".join(types_all)

    types_unique: List[str] = []
    for t in types_all:
        if t not in types_unique:
            types_unique.append(t)
    type_combo_unique = " + ".join(types_unique)

    starts = [float(m.get("t_start", 0.0)) for m in meta_list]
    ends = [float(m.get("t_end", 0.0)) for m in meta_list]
    union_t_start = float(min(starts))
    union_t_end = float(max(ends))
    union_duration = float(max(union_t_end - union_t_start, 0.0))
    overlap_merger = 1.0 if (union_t_end >= float(cfg.merger_window_left) and union_t_start <= float(cfg.merger_window_right)) else 0.0

    return {
        "glitch_enabled": 1.0,
        "glitch_count": float(len(meta_list)),
        "glitch_type_id": 0.0 if str(dom.get("glitch_type", "sine_gaussian")) == "sine_gaussian" else 1.0,
        "glitch_t0": float(dom.get("t0", 0.0)),
        "glitch_f0": float(dom.get("final_f0", 0.0)),
        "glitch_Q": float(dom.get("final_Q", 0.0)),
        "glitch_sigma_t": float(dom.get("sigma_t", 0.0)),
        "glitch_phase": float(dom.get("phase_used", 0.0)),
        "glitch_scale": float(dom.get("scale_factor", 0.0)),
        "glitch_snr_target": float(dom.get("target_SNR", 0.0)),
        "glitch_snr_achieved": float(dom.get("achieved_SNR", 0.0)),
        "glitch_chirp_rate": float(dom.get("chirp_rate_used", 0.0)),
        "glitch_union_t_start": float(union_t_start),
        "glitch_union_t_end": float(union_t_end),
        "glitch_union_duration": float(union_duration),
        "glitch_window_npts": float(sum(int(m.get("npts", 0)) for m in meta_list)),
        "glitch_overlaps_merger_window": float(overlap_merger),
        "min_abs_t0_to_merger": float(np.min(np.abs(t0s))),
        "f0_strongest": float(f0s[dom_idx]),
        "f0_nearest_merger": float(f0s[near_idx]),
        "strongest_t0": float(t0s[dom_idx]),
        "nearest_t0": float(t0s[near_idx]),
        "max_glitch_snr": float(np.max(snrs)),
        "sum_glitch_snr": float(np.sum(snrs)),
        "mean_glitch_snr": float(np.mean(snrs)),
        "max_sigma_t": float(np.max(sigma_ts)),
        "sum_sigma_t": float(np.sum(sigma_ts)),
        "mean_sigma_t": float(np.mean(sigma_ts)),
        "Q_strongest": float(dom.get("final_Q", 0.0)),
        "chirp_rate_strongest": float(dom.get("chirp_rate_used", 0.0)),
        "type_combo": str(type_combo),
        "type_combo_unique": str(type_combo_unique),
        "dominant_meta": dom,
    }


# -----------------------------------------------------------------------------
# Frequency-domain conditioning features
# -----------------------------------------------------------------------------

def _pycbc_psd_values_for_freqs(freqs, psd_name="aLIGOZeroDetHighPower", low_freq_cutoff=20.0):
    from pycbc import psd as pycbc_psd

    freqs = np.asarray(freqs, dtype=np.float64)
    if freqs.size < 2:
        raise ValueError("Need at least two frequency bins to construct a PSD grid")

    positive = np.where(freqs > 0)[0]
    if positive.size > 1:
        df = float(np.min(np.diff(freqs[positive])))
    else:
        df = float(max(freqs[1] - freqs[0], 1e-6))
    df = max(df, 1e-6)
    fmax = float(freqs.max())
    n = int(np.floor(fmax / df)) + 1

    name = str(psd_name).lower()
    if name == "aligozerodethighpower":
        psd_series = pycbc_psd.aLIGOZeroDetHighPower(n, df, low_freq_cutoff)
    else:
        raise ValueError("Unsupported psd_name '%s'" % psd_name)

    fgrid = np.arange(n, dtype=np.float64) * df
    psd_vals = psd_series.numpy()
    return np.interp(freqs, fgrid, psd_vals)


def _psd_override_values_for_freqs(
    freqs: np.ndarray,
    psd_override: Any,
    sample_rate: float,
    waveform_length: int,
) -> np.ndarray:
    """Interpolate a supplied one-sided PSD onto arbitrary frequency bins."""
    freqs = np.asarray(freqs, dtype=np.float64).reshape(-1)
    if hasattr(psd_override, "numpy"):
        p = np.asarray(psd_override.numpy(), dtype=np.float64).reshape(-1)
    else:
        p = np.asarray(psd_override, dtype=np.float64).reshape(-1)
    if p.size < 2:
        raise ValueError("PSD override must contain at least two bins")

    delta_f = getattr(psd_override, "delta_f", None)
    try:
        delta_f = float(delta_f)
    except Exception:
        delta_f = float(sample_rate) / float(max(int(waveform_length), 1))
    if not np.isfinite(delta_f) or delta_f <= 0.0:
        delta_f = float(sample_rate) / float(max(int(waveform_length), 1))

    fgrid = np.arange(p.size, dtype=np.float64) * float(delta_f)
    finite = np.isfinite(p) & (p > 0.0)
    if not np.any(finite):
        raise ValueError("PSD override has no finite positive bins")
    floor = max(float(np.min(p[finite])) * 1.0e-12, np.finfo(np.float64).tiny)
    p = np.nan_to_num(p, nan=floor, posinf=float(np.max(p[finite])), neginf=floor)
    p = np.maximum(p, floor)
    return np.interp(freqs, fgrid, p, left=p[0], right=p[-1])


def extract_freq_features_with_pycbc(
    waveform: np.ndarray,
    sample_rate: float,
    psd_name: str = "aLIGOZeroDetHighPower",
    low_freq_cutoff: float = 20.0,
    fmin: float = 20.0,
    fmax: float = 512.0,
    smooth_hz: float = 5.0,
    prominence_win_hz: float = 20.0,
    split_hz: float = 120.0,
    psd_override: Optional[Any] = None,
) -> Tuple[np.ndarray, Dict[str, float]]:
    x = np.asarray(waveform, dtype=np.float64)
    n = int(x.size)
    if n < 1024:
        features = {
            "f_peak": np.nan,
            "f_median": np.nan,
            "f_mean": np.nan,
            "f_std": np.nan,
            "f_iqr": np.nan,
            "bandwidth": np.nan,
            "f_05": np.nan,
            "f_95": np.nan,
            "signal_concentration": np.nan,
            "peak_prominence": np.nan,
            "freq_asymmetry": np.nan,
        }
        return np.full(9, np.nan, dtype=np.float64), features

    nperseg = min(max(1024, n // 4), 4096)
    noverlap = nperseg // 2
    freqs, psd_vals = signal.welch(
        x,
        fs=sample_rate,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        detrend="constant",
        scaling="density",
    )

    if psd_override is None:
        Sn = _pycbc_psd_values_for_freqs(
            freqs, psd_name=psd_name, low_freq_cutoff=low_freq_cutoff
        )
        # Retain the aLIGO feature calculation used by existing checkpoints and
        # Case A. The stored f_median normalisation statistics depend on this
        # numerical convention.
        P = psd_vals / (Sn + 1e-20)
    else:
        Sn = _psd_override_values_for_freqs(
            freqs, psd_override, sample_rate=sample_rate, waveform_length=n
        )
        # Case B uses a newly trained ET model, so use a PSD-relative positive
        # floor. The legacy absolute 1e-20 floor is much larger than detector PSD
        # values and would suppress the intended detector weighting.
        pos = Sn[np.isfinite(Sn) & (Sn > 0.0)]
        if pos.size == 0:
            raise ValueError("detector PSD has no finite positive values for FFT features")
        psd_floor = max(float(np.min(pos)) * 1.0e-12, np.finfo(np.float64).tiny)
        P = psd_vals / np.maximum(Sn, psd_floor)

    band = (freqs >= float(fmin)) & (freqs <= float(fmax))
    if not np.any(band):
        features = {
            "f_peak": np.nan,
            "f_median": np.nan,
            "f_mean": np.nan,
            "f_std": np.nan,
            "f_iqr": np.nan,
            "bandwidth": np.nan,
            "f_05": np.nan,
            "f_95": np.nan,
            "signal_concentration": np.nan,
            "peak_prominence": np.nan,
            "freq_asymmetry": np.nan,
        }
        return np.full(9, np.nan, dtype=np.float64), features

    f = freqs[band]
    P = P[band]
    if f.size < 2:
        features = {
            "f_peak": np.nan,
            "f_median": np.nan,
            "f_mean": np.nan,
            "f_std": np.nan,
            "f_iqr": np.nan,
            "bandwidth": np.nan,
            "f_05": np.nan,
            "f_95": np.nan,
            "signal_concentration": np.nan,
            "peak_prominence": np.nan,
            "freq_asymmetry": np.nan,
        }
        return np.full(9, np.nan, dtype=np.float64), features

    df = float(f[1] - f[0])
    win_bins = max(int(round(float(smooth_hz) / max(df, 1e-12))), 3)
    if win_bins % 2 == 0:
        win_bins += 1
    kernel = np.ones(win_bins, dtype=np.float64) / float(win_bins)
    P_smooth = np.convolve(P, kernel, mode="same")

    wsum = float(P_smooth.sum())
    if wsum <= 0.0:
        wsum = 1e-20
    w = P_smooth / wsum

    peak_idx = int(np.argmax(P_smooth))
    f_peak = float(f[peak_idx])
    f_mean = float(np.sum(f * w))
    f_std = float(np.sqrt(max(np.sum(((f - f_mean) ** 2) * w), 0.0)))

    cdf = np.cumsum(w)
    cdf /= float(cdf[-1] + 1e-20)

    def q(p):
        return float(np.interp(float(p), cdf, f))

    f_05 = q(0.05)
    f_25 = q(0.25)
    f_50 = q(0.50)
    f_75 = q(0.75)
    f_95 = q(0.95)

    f_iqr = float(f_75 - f_25)
    bandwidth = float(f_95 - f_05)

    eps = 1e-20
    spectral_flatness = float(np.exp(np.mean(np.log(P_smooth + eps))) / (np.mean(P_smooth) + eps))
    signal_concentration = float(1.0 - spectral_flatness)

    prom_bins = max(int(round(float(prominence_win_hz) / max(df, 1e-12))), 3)
    lo = max(0, peak_idx - prom_bins)
    hi = min(P_smooth.size, peak_idx + prom_bins + 1)
    bg = float(np.median(P_smooth[lo:hi])) if hi > lo else float(np.median(P_smooth))
    peak_prominence = float((P_smooth[peak_idx] - bg) / (bg + eps))

    split = float(np.clip(float(split_hz), float(fmin), float(fmax)))
    low_power = float(P_smooth[f <= split].sum())
    high_power = float(P_smooth[f > split].sum())
    freq_asymmetry = float(np.log10((low_power + eps) / (high_power + eps)))

    features = {
        "f_peak": float(f_peak),
        "f_median": float(f_50),
        "f_mean": float(f_mean),
        "f_std": float(f_std),
        "f_iqr": float(f_iqr),
        "bandwidth": float(bandwidth),
        "f_05": float(f_05),
        "f_95": float(f_95),
        "signal_concentration": float(signal_concentration),
        "peak_prominence": float(peak_prominence),
        "freq_asymmetry": float(freq_asymmetry),
    }

    feature_array = np.array(
        [
            f_peak,
            f_50,
            f_mean,
            f_std,
            f_iqr,
            bandwidth,
            signal_concentration,
            peak_prominence,
            freq_asymmetry,
        ],
        dtype=np.float64,
    )
    return feature_array, features



# -----------------------------------------------------------------------------
# aLIGO waveform generation
# -----------------------------------------------------------------------------

def generate_ligo_waveform(
    mass1: float,
    mass2: float,
    target_snr: float,
    spin1z: float = 0.0,
    spin2z: float = 0.0,
    distance: float = 410.0,
    f_lower: float = 20.0,
    sampling_rate: int = 4096,
    detector: str = "H1",
    ra: float = 0.0,
    dec: float = 0.0,
    polarization: float = 0.0,
    random_seed: int = 42,
    snr_f_lower: Optional[float] = None,
    approximant: str = "SEOBNRv4",
) -> Dict[str, Any]:
    delta_t = 1.0 / float(sampling_rate)
    analysis_f_lower = float(f_lower if snr_f_lower is None else snr_f_lower)
    approximant = normalize_approximant(approximant)

    hp, hc = get_td_waveform(
        approximant=approximant,
        mass1=mass1,
        mass2=mass2,
        spin1z=spin1z,
        spin2z=spin2z,
        distance=distance,
        delta_t=delta_t,
        f_lower=f_lower,
    )

    det = Detector(detector)
    signal_td = det.project_wave(hp, hc, ra, dec, polarization)
    waveform_epoch = signal_td._epoch

    psd_key = "%s_%s_%s_%s" % (detector, sampling_rate, len(signal_td), analysis_f_lower)
    if psd_key in PSD_CACHE:
        psd = PSD_CACHE[psd_key]
    else:
        df = 1.0 / (len(signal_td) * delta_t)
        psd = aLIGOZeroDetHighPower(len(signal_td) // 2 + 1, df, analysis_f_lower)
        PSD_CACHE[psd_key] = psd

    current_snr = float(sigma(signal_td, psd=psd, low_frequency_cutoff=analysis_f_lower))
    if not np.isfinite(current_snr) or current_snr <= 0.0:
        raise RuntimeError("invalid aLIGO waveform SNR %.6g" % current_snr)

    signal_scale_factor = float(target_snr) / float(current_snr)
    scaled_signal = signal_td * signal_scale_factor
    achieved_snr = float(sigma(scaled_signal, psd=psd, low_frequency_cutoff=analysis_f_lower))
    snr_error_fraction = (achieved_snr - float(target_snr)) / float(target_snr)

    noise = noise_from_psd(len(signal_td), delta_t, psd, seed=random_seed)
    noise._epoch = waveform_epoch
    noisy_signal = scaled_signal + noise

    start_time = float(waveform_epoch)
    times_abs = np.arange(len(signal_td)) * delta_t + start_time

    return {
        "signal": scaled_signal,
        "noise": noise,
        "noisy_signal": noisy_signal,
        "times": times_abs,
        "snr": float(target_snr),
        "detector": detector,
        "epoch": waveform_epoch,
        "waveform_f_lower": float(f_lower),
        "analysis_f_lower": float(analysis_f_lower),
        "approximant": str(approximant),
        "raw_snr": float(current_snr),
        "achieved_snr": float(achieved_snr),
        "snr_target_error_fraction": float(snr_error_fraction),
        "signal_scale_factor": float(signal_scale_factor),
        "reference_distance_mpc": float(distance),
        "effective_distance_mpc": float(distance) / float(signal_scale_factor),
        "clean_rms_before_scaling_full": _rms_value(signal_td.numpy()),
        "clean_rms_after_scaling_full": _rms_value(scaled_signal.numpy()),
        "psd": psd,
        "psd_model_kind": "aLIGOZeroDetHighPower",
        "psd_source": "model",
        "detector_mode": "ligo",
    }



def call_generate_ligo_waveform(args: Optional[argparse.Namespace] = None, **kwargs) -> Dict[str, Any]:
    quiet = True if args is None else not bool(getattr(args, "verbose", False))
    with quiet_external_errors(quiet):
        return generate_ligo_waveform(**kwargs)



# -----------------------------------------------------------------------------
# ET-B PSD construction and waveform generation
# -----------------------------------------------------------------------------

def make_et_config(args: argparse.Namespace) -> ETConfig:
    return ETConfig(
        psd_file=str(getattr(args, "et_psd_file", "src/ETB_PSD/ETB_PSD.txt")),
        psd_input=str(getattr(args, "et_psd_input", "asd")),
        label=str(getattr(args, "et_psd_label", "ET-B")),
    )


def load_et_psd_table(et_cfg: ETConfig) -> Tuple[np.ndarray, np.ndarray]:
    psd_path = resolve_path(et_cfg.psd_file)
    psd_input = str(et_cfg.psd_input).lower().strip()
    cache_key = "%s_%s" % (psd_path, psd_input)
    if cache_key in ET_TABLE_CACHE:
        return ET_TABLE_CACHE[cache_key]

    data = np.loadtxt(psd_path)
    data = np.asarray(data, dtype=np.float64)
    if data.ndim != 2 or data.shape[1] < 2:
        raise ValueError("ET PSD file must have at least two columns: frequency and ASD/PSD")

    freqs = np.asarray(data[:, 0], dtype=np.float64).reshape(-1)
    values = np.asarray(data[:, 1], dtype=np.float64).reshape(-1)
    valid = np.isfinite(freqs) & np.isfinite(values) & (freqs > 0.0) & (values > 0.0)
    freqs = freqs[valid]
    values = values[valid]
    if freqs.size < 2:
        raise ValueError("ET PSD file has fewer than two valid positive frequency bins")

    order = np.argsort(freqs)
    freqs = freqs[order]
    values = values[order]
    unique, unique_idx = np.unique(freqs, return_index=True)
    freqs = unique
    values = values[unique_idx]

    if psd_input == "asd":
        psd_values = values ** 2
    elif psd_input == "psd":
        psd_values = values
    else:
        raise ValueError("et_psd_input must be 'asd' or 'psd'")

    psd_values = np.asarray(psd_values, dtype=np.float64)
    valid_psd = np.isfinite(psd_values) & (psd_values > 0.0)
    freqs = freqs[valid_psd]
    psd_values = psd_values[valid_psd]
    if freqs.size < 2:
        raise ValueError("ET PSD file has fewer than two valid positive PSD bins")

    ET_TABLE_CACHE[cache_key] = (freqs, psd_values)
    return freqs, psd_values


def build_et_psd_for_length(
    length: int,
    delta_t: float,
    f_lower: float,
    et_cfg: ETConfig,
):
    """Build the ET PSD exactly through PyCBC's ``from_txt`` helper.

    This mirrors the supervisor-provided implementation: the tabulated ET file
    is passed to ``from_txt`` with ``is_asd_file=True`` when ``psd_input`` is
    ``asd`` (the repository ET-B table is an ASD table).  PyCBC therefore
    performs the ASD -> PSD conversion once and constructs the PSD on the exact
    FFT grid used by ``sigma`` and ``noise_from_psd``.
    """
    n = int(length) // 2 + 1
    df = 1.0 / (float(length) * float(delta_t))
    psd_path = resolve_path(et_cfg.psd_file)
    psd_input = str(et_cfg.psd_input).lower().strip()
    cache_key = "pycbc_from_txt_%s_%s_%s_%s_%s" % (
        psd_path, psd_input, int(length), float(delta_t), float(f_lower)
    )
    if cache_key in ET_PSD_CACHE:
        return ET_PSD_CACHE[cache_key]

    if psd_input not in ("asd", "psd"):
        raise ValueError("et_psd_input must be 'asd' or 'psd'")

    psd = from_txt(
        psd_path,
        n,
        df,
        float(f_lower),
        is_asd_file=(psd_input == "asd"),
    )
    ET_PSD_CACHE[cache_key] = psd
    return psd


def build_et_noise_swap_psd_for_length(
    length: int,
    delta_t: float,
    f_lower: float,
    et_cfg: ETConfig,
):
    """Build the historical snapshot-grid ET PSD used by Case A.

    This intentionally does *not* replace ``build_et_psd_for_length``.  The
    latter is the supervisor-style PyCBC ``from_txt`` construction used by
    physical Case B.  Case A reproduces the earlier controlled noise-colour
    transfer experiment: interpolate the ET-B table on the model-window FFT
    grid and suppress sub-analysis-band bins before drawing the fresh noise.
    """
    n = int(length) // 2 + 1
    df = 1.0 / (float(length) * float(delta_t))
    psd_path = resolve_path(et_cfg.psd_file)
    cache_key = "caseA_snapshot_%s_%s_%s_%s_%s" % (
        psd_path, str(et_cfg.psd_input), int(length), float(delta_t), float(f_lower)
    )
    if cache_key in ET_PSD_CACHE:
        return ET_PSD_CACHE[cache_key]

    table_freqs, table_psd = load_et_psd_table(et_cfg)
    freqs = np.arange(n, dtype=np.float64) * float(df)
    psd_np = np.zeros(n, dtype=np.float64)

    log_table_freqs = np.log10(table_freqs)
    log_table_psd = np.log10(table_psd)
    valid = freqs > 0.0
    if np.any(valid):
        psd_np[valid] = 10.0 ** np.interp(
            np.log10(freqs[valid]),
            log_table_freqs,
            log_table_psd,
            left=log_table_psd[0],
            right=log_table_psd[-1],
        )
    if n > 1:
        psd_np[0] = psd_np[1]

    finite_positive = psd_np[np.isfinite(psd_np) & (psd_np > 0.0)]
    if finite_positive.size == 0:
        raise ValueError("Case-A ET PSD interpolation produced no finite positive values")
    floor = float(np.min(finite_positive)) * 1.0e-6
    psd_np = np.nan_to_num(
        psd_np, nan=floor, posinf=float(np.max(finite_positive)), neginf=floor
    )
    psd_np = np.maximum(psd_np, floor)

    # Case A keeps the source/aLIGO analysis band. Bins below the cutoff are set
    # to a small positive value rather than retaining the ET-B low-frequency
    # power. This preserves the controlled noise-colour transfer used for Case A
    # without affecting the physical ET construction used for Case B.
    band = freqs >= float(f_lower)
    if np.any(band) and np.any(psd_np[band] > 0.0):
        low_freq_psd = float(np.nanmin(psd_np[band][psd_np[band] > 0.0])) * 1.0e-6
    else:
        low_freq_psd = float(np.nanmin(psd_np[psd_np > 0.0])) * 1.0e-6
    psd_np[freqs < float(f_lower)] = max(
        low_freq_psd, np.finfo(np.float64).tiny
    )

    psd = FrequencySeries(psd_np, delta_f=float(df))
    ET_PSD_CACHE[cache_key] = psd
    return psd


def build_aligo_psd_for_length(
    length: int,
    delta_t: float,
    f_lower: float,
):
    """Build aLIGOZeroDetHighPower on the exact waveform FFT grid.

    This is used only for ET-to-aLIGO SNR metadata. It does not modify the ET
    waveform, ET PSD, ET target-SNR scaling, or ET noise generation.
    """
    cache_key = "aligo_equiv_%s_%s_%s" % (int(length), float(delta_t), float(f_lower))
    if cache_key in PSD_CACHE:
        return PSD_CACHE[cache_key]

    df = 1.0 / (float(length) * float(delta_t))
    psd = aLIGOZeroDetHighPower(int(length) // 2 + 1, df, float(f_lower))
    PSD_CACHE[cache_key] = psd
    return psd


def compute_aligo_equivalent_snr(
    waveform,
    *,
    delta_t: float,
    f_lower: float,
) -> float:
    """Optimal aLIGO SNR of the same, unmodified physical waveform."""
    if isinstance(waveform, TimeSeries):
        ts = waveform
    else:
        ts = TimeSeries(np.asarray(waveform, dtype=np.float64), delta_t=float(delta_t))

    psd = build_aligo_psd_for_length(len(ts), float(delta_t), float(f_lower))
    rho = float(sigma(ts, psd=psd, low_frequency_cutoff=float(f_lower)))
    if not np.isfinite(rho) or rho < 0.0:
        raise RuntimeError("invalid aLIGO-equivalent waveform SNR %.6g" % rho)
    return rho


def generate_et_waveform(
    mass1: float,
    mass2: float,
    target_snr: float,
    spin1z: float = 0.0,
    spin2z: float = 0.0,
    distance: float = 410.0,
    f_lower: float = 20.0,
    sampling_rate: int = 4096,
    detector: str = "H1",
    ra: float = 0.0,
    dec: float = 0.0,
    polarization: float = 0.0,
    random_seed: int = 42,
    snr_f_lower: Optional[float] = None,
    approximant: str = "SEOBNRv4",
    et_cfg: Optional[ETConfig] = None,
    snr_validation_rtol: float = 1.0e-4,
    aligo_equivalent_f_lower: Optional[float] = None,
    min_post_peak_samples: int = 0,
) -> Dict[str, Any]:
    """Generate a self-consistent ET observation using one unmodified ET PSD.

    The same ET PSD is used to calculate the clean waveform SNR, scale the
    waveform to ``target_snr``, and generate the Gaussian detector noise. No
    time-domain RMS rescaling or copied aLIGO arrays are permitted in this path.
    """
    delta_t = 1.0 / float(sampling_rate)
    analysis_f_lower = float(f_lower if snr_f_lower is None else snr_f_lower)
    aligo_equivalent_f_lower_used = float(
        analysis_f_lower if aligo_equivalent_f_lower is None else aligo_equivalent_f_lower
    )
    approximant = normalize_approximant(approximant)
    if et_cfg is None:
        et_cfg = ETConfig()

    hp, hc = get_td_waveform(
        approximant=approximant,
        mass1=mass1,
        mass2=mass2,
        spin1z=spin1z,
        spin2z=spin2z,
        distance=distance,
        delta_t=delta_t,
        f_lower=f_lower,
    )

    # Keep the same detector projection convention as the aLIGO training data so
    # the detector PSD and noise distribution remain the controlled domain change.
    det = Detector(detector)
    signal_td = det.project_wave(hp, hc, ra, dec, polarization)
    waveform_epoch = signal_td._epoch

    # Some SEOBNRv4 waveforms end slightly before the requested post-merger
    # window. Case B requires the saved model window to remain a literal crop of
    # one full ET observation, so any required zero padding is added to the clean
    # waveform before constructing the ET PSD, scaling the SNR, and drawing
    # detector noise. The appended samples represent detector time after the
    # waveform has ended and therefore contain ordinary ET-B noise in the final
    # observation.
    min_post_peak_samples = max(int(min_post_peak_samples), 0)
    signal_np_unscaled = np.asarray(signal_td.numpy(), dtype=np.float64).reshape(-1)
    peak_idx_unscaled = _peak_index(signal_np_unscaled)
    post_peak_samples_before_pad = int(
        max(signal_np_unscaled.size - 1 - peak_idx_unscaled, 0)
    )
    post_peak_zero_pad_samples = int(
        max(min_post_peak_samples - post_peak_samples_before_pad, 0)
    )
    if post_peak_zero_pad_samples > 0:
        signal_np_unscaled = np.pad(
            signal_np_unscaled,
            (0, post_peak_zero_pad_samples),
            mode="constant",
            constant_values=0.0,
        )
        signal_td = TimeSeries(
            signal_np_unscaled,
            delta_t=delta_t,
            epoch=waveform_epoch,
        )

    psd = build_et_psd_for_length(len(signal_td), delta_t, analysis_f_lower, et_cfg)

    current_snr = float(sigma(signal_td, psd=psd, low_frequency_cutoff=analysis_f_lower))
    if not np.isfinite(current_snr) or current_snr <= 0.0:
        raise RuntimeError("invalid ET waveform SNR %.6g" % current_snr)

    # Map the ET target SNR to an aLIGO-equivalent SNR using the ratio of the
    # unscaled waveform SNRs under the two detector PSDs. The ET reference uses
    # the ET PSD and cutoff; the aLIGO reference uses aLIGOZeroDetHighPower and
    # its own cutoff. Since SNR scales linearly with waveform amplitude,
    # target_snr * (rho_LIGO_unit / rho_ET_unit) gives the equivalent aLIGO SNR.
    snr_ref_aligo_full = compute_aligo_equivalent_snr(
        signal_td,
        delta_t=delta_t,
        f_lower=aligo_equivalent_f_lower_used,
    )
    snr_et_to_aligo_ratio_full = _safe_ratio(snr_ref_aligo_full, current_snr)

    signal_scale_factor = float(target_snr) / float(current_snr)
    scaled_signal = signal_td * signal_scale_factor
    achieved_snr = float(sigma(scaled_signal, psd=psd, low_frequency_cutoff=analysis_f_lower))
    snr_aligo_equivalent_full = float(target_snr) * float(snr_et_to_aligo_ratio_full)

    # Check the ratio-based mapping directly on the scaled physical waveform
    # under the aLIGO PSD. The two values should agree up to numerical precision.
    snr_aligo_direct = compute_aligo_equivalent_snr(
        scaled_signal,
        delta_t=delta_t,
        f_lower=aligo_equivalent_f_lower_used,
    )
    aligo_mapping_scale = max(abs(float(snr_aligo_direct)), abs(float(snr_aligo_equivalent_full)), 1.0e-30)
    aligo_mapping_relerr = abs(float(snr_aligo_direct) - float(snr_aligo_equivalent_full)) / aligo_mapping_scale
    if (not np.isfinite(aligo_mapping_relerr)) or aligo_mapping_relerr > 1.0e-8:
        raise RuntimeError(
            "aLIGO-equivalent SNR ratio/direct check failed: ratio=%.8g direct=%.8g relerr=%.3g"
            % (float(snr_aligo_equivalent_full), float(snr_aligo_direct), float(aligo_mapping_relerr))
        )
    snr_error_fraction = (achieved_snr - float(target_snr)) / float(target_snr)
    if not np.isfinite(snr_error_fraction) or abs(snr_error_fraction) > float(snr_validation_rtol):
        raise RuntimeError(
            "ET target-SNR validation failed: target=%.8g achieved=%.8g fractional_error=%.3g tolerance=%.3g"
            % (float(target_snr), achieved_snr, snr_error_fraction, float(snr_validation_rtol))
        )

    # Draw ET noise on the same full-duration FFT grid and ET PSD used for the
    # SNR calculation, then form the full measurement before cropping to the
    # model window.
    noise = noise_from_psd(len(signal_td), delta_t, psd, seed=random_seed)
    noise._epoch = waveform_epoch
    noisy_signal = scaled_signal + noise

    # Verify d = h + n for the full observation before any snapshot is extracted
    # so accidental rescaling or inconsistent array construction is detected.
    full_signal_np = np.asarray(scaled_signal.numpy(), dtype=np.float64)
    full_noise_np = np.asarray(noise.numpy(), dtype=np.float64)
    full_noisy_np = np.asarray(noisy_signal.numpy(), dtype=np.float64)
    full_measurement_closure_max_abs = float(
        np.max(np.abs(full_noisy_np - full_signal_np - full_noise_np))
    )
    full_closure_scale = max(
        _max_abs_value(full_noisy_np),
        _max_abs_value(full_signal_np),
        _max_abs_value(full_noise_np),
        1.0e-30,
    )
    if (not np.isfinite(full_measurement_closure_max_abs)) or (
        full_measurement_closure_max_abs / full_closure_scale > 1.0e-6
    ):
        raise RuntimeError(
            "ET full-observation closure failed: max|d-h-n|=%.6g relative=%.6g"
            % (
                full_measurement_closure_max_abs,
                full_measurement_closure_max_abs / full_closure_scale,
            )
        )

    start_time = float(waveform_epoch)
    times_abs = np.arange(len(signal_td)) * delta_t + start_time

    return {
        "signal": scaled_signal,
        "noise": noise,
        "noisy_signal": noisy_signal,
        "times": times_abs,
        "snr": float(target_snr),
        "detector": detector,
        "epoch": waveform_epoch,
        "waveform_f_lower": float(f_lower),
        "analysis_f_lower": float(analysis_f_lower),
        "approximant": str(approximant),
        "raw_snr": float(current_snr),
        "achieved_snr": float(achieved_snr),
        "snr_target_error_fraction": float(snr_error_fraction),
        "snr_ref_et_full": float(current_snr),
        "snr_ref_aligo_full": float(snr_ref_aligo_full),
        "snr_et_to_aligo_ratio_full": float(snr_et_to_aligo_ratio_full),
        "snr_aligo_equivalent_full": float(snr_aligo_equivalent_full),
        "aligo_equivalent_f_lower_used": float(aligo_equivalent_f_lower_used),
        "signal_scale_factor": float(signal_scale_factor),
        "reference_distance_mpc": float(distance),
        "effective_distance_mpc": float(distance) / float(signal_scale_factor),
        "clean_rms_before_scaling_full": _rms_value(signal_td.numpy()),
        "clean_rms_after_scaling_full": _rms_value(scaled_signal.numpy()),
        "full_noise_rms_before_crop": _rms_value(noise.numpy()),
        "full_measurement_rms_before_crop": _rms_value(noisy_signal.numpy()),
        "full_measurement_closure_max_abs": float(full_measurement_closure_max_abs),
        "post_peak_samples_before_pad": float(post_peak_samples_before_pad),
        "post_peak_zero_pad_samples": float(post_peak_zero_pad_samples),
        "post_peak_samples_after_pad": float(
            max(len(signal_td) - 1 - _peak_index(signal_td.numpy()), 0)
        ),
        "psd": psd,
        "psd_model_kind": str(et_cfg.label),
        "psd_source": "file",
        "detector_mode": "et",
        "et_psd_file": resolve_path(et_cfg.psd_file),
        "et_psd_input": str(et_cfg.psd_input),
    }



def call_generate_et_waveform(args: Optional[argparse.Namespace] = None, **kwargs) -> Dict[str, Any]:
    quiet = True if args is None else not bool(getattr(args, "verbose", False))
    with quiet_external_errors(quiet):
        return generate_et_waveform(**kwargs)


# -----------------------------------------------------------------------------
# Snapshot construction
# -----------------------------------------------------------------------------

def _snapshot_sample_counts(left_s: float, right_s: float, sampling_rate: int) -> Tuple[int, int, int]:
    if float(left_s) > 0.0:
        raise ValueError("snapshot_left should be <= 0.0, got %.6g" % float(left_s))
    if float(right_s) < 0.0:
        raise ValueError("snapshot_right should be >= 0.0, got %.6g" % float(right_s))
    fs = int(sampling_rate)
    left_n = int(round(abs(float(left_s)) * float(fs)))
    right_n = int(round(float(right_s) * float(fs)))
    total_n = int(left_n + right_n + 1)
    if total_n < 8:
        raise ValueError("snapshot window is too short: total_n=%d" % total_n)
    return left_n, right_n, total_n


def _peak_index(signal_np: np.ndarray) -> int:
    x = np.asarray(signal_np).reshape(-1)
    if x.size == 0:
        return 0
    return int(np.argmax(np.abs(x)))


def _format_float_list(vals: Sequence[float]) -> str:
    out = []
    for v in vals:
        try:
            out.append("%.6g" % float(v))
        except Exception:
            pass
    return ",".join(out)


def generate_ligo_waveform_guarded(
    spec: Dict[str, Any],
    args: argparse.Namespace,
    random_seed: int,
) -> Tuple[Dict[str, Any], float, Dict[str, Any]]:
    """Generate a waveform and check snapshot support."""
    f_lower_requested = float(spec.get("f_lower", getattr(args, "f_lower", 20.0)))
    f_lower_min = float(getattr(args, "snapshot_f_lower_min", f_lower_requested))
    f_lower_factor = float(getattr(args, "snapshot_f_lower_factor", 0.8))
    auto_lower = (str(getattr(args, "waveform_mode", "full")) == "snapshot") and (
        not bool(getattr(args, "no_snapshot_auto_f_lower", False))
    )

    if f_lower_min <= 0.0:
        raise ValueError("snapshot_f_lower_min must be positive")
    if not (0.0 < f_lower_factor < 1.0):
        raise ValueError("snapshot_f_lower_factor must be in (0, 1)")

    fs = int(spec.get("sampling_rate", getattr(args, "sampling_rate", 4096)))
    left_n, right_n, _ = _snapshot_sample_counts(
        float(getattr(args, "snapshot_left", -1.0)),
        float(getattr(args, "snapshot_right", 0.05)),
        fs,
    )
    need_left_s = float(left_n) / float(fs)
    need_right_s = float(right_n) / float(fs)

    tried_f: List[float] = []
    tried_pre: List[float] = []
    tried_post: List[float] = []
    tried_len: List[int] = []
    tried_ok: List[int] = []

    f_try = float(f_lower_requested)
    last_error = None

    while True:
        spec_try = dict(spec)
        spec_try["f_lower"] = float(f_try)
        try:
            res = call_generate_ligo_waveform(
                args,
                mass1=float(spec_try["mass1"]),
                mass2=float(spec_try["mass2"]),
                target_snr=float(spec_try["target_snr"]),
                spin1z=float(spec_try["spin1z"]),
                spin2z=float(spec_try["spin2z"]),
                distance=float(spec_try.get("distance", 410.0)),
                f_lower=float(spec_try["f_lower"]),
                sampling_rate=fs,
                detector=str(spec_try.get("detector", "H1")),
                ra=float(spec_try.get("ra", 0.0)),
                dec=float(spec_try.get("dec", 0.0)),
                polarization=float(spec_try.get("polarization", 0.0)),
                random_seed=int(random_seed),
                snr_f_lower=float(f_lower_requested),
                approximant=str(spec_try.get("approximant", getattr(args, "approximant", "SEOBNRv4"))),
            )
            signal_np = np.asarray(res["signal"].numpy(), dtype=np.float32).reshape(-1)
            pk = _peak_index(signal_np)
            pre_avail_s = float(pk) / float(fs)
            post_avail_s = float(max(signal_np.size - 1 - pk, 0)) / float(fs)
            pre_ok = pre_avail_s + 0.5 / float(fs) >= need_left_s
            post_ok = post_avail_s + 0.5 / float(fs) >= need_right_s
            ok = bool(pre_ok)
            tried_f.append(float(f_try))
            tried_pre.append(float(pre_avail_s))
            tried_post.append(float(post_avail_s))
            tried_len.append(int(signal_np.size))
            tried_ok.append(1 if ok else 0)

            if ok or (not auto_lower) or (f_try <= f_lower_min + 1e-12):
                guard = {
                    "f_lower_requested": float(f_lower_requested),
                    "f_lower_used": float(f_lower_requested),
                    "f_lower_was_lowered": 1.0 if float(f_try) < float(f_lower_requested) - 1e-12 else 0.0,
                    "f_lower_attempts": float(len(tried_f)),
                    "raw_pre_avail_s": float(pre_avail_s),
                    "raw_post_avail_s": float(post_avail_s),
                    "raw_n_samples": float(signal_np.size),
                    "raw_peak_idx": float(pk),
                    "analysis_f_lower": float(f_lower_requested),
                    "waveform_f_lower_used": float(f_try),
                    "raw_pre_support_ok": 1.0 if pre_ok else 0.0,
                    "raw_post_support_ok": 1.0 if post_ok else 0.0,
                    "f_lower_tried": _format_float_list(tried_f),
                    "raw_pre_tried": _format_float_list(tried_pre),
                    "raw_post_tried": _format_float_list(tried_post),
                    "raw_len_tried": _format_float_list(tried_len),
                    "raw_support_ok": 1.0 if ok else 0.0,
                }
                return res, float(f_try), guard

        except Exception as e:
            last_error = e
            tried_f.append(float(f_try))
            tried_pre.append(float("nan"))
            tried_post.append(float("nan"))
            tried_len.append(0)
            tried_ok.append(0)

        if (not auto_lower) or (f_try <= f_lower_min + 1e-12):
            if last_error is not None:
                raise last_error
            raise RuntimeError("failed to generate waveform")

        f_next = max(float(f_lower_min), float(f_try) * float(f_lower_factor))
        if abs(f_next - f_try) < 1e-12:
            if last_error is not None:
                raise last_error
            raise RuntimeError("snapshot f_lower guard stalled at %.6g" % float(f_try))
        f_try = float(f_next)


def generate_et_waveform_guarded(
    spec: Dict[str, Any],
    args: argparse.Namespace,
    random_seed: int,
) -> Tuple[Dict[str, Any], float, Dict[str, Any]]:
    """Generate an ET waveform and check snapshot support."""
    # ET uses its own detector cutoff rather than the cutoff stored in a source
    # aLIGO dataset.
    f_lower_requested = float(getattr(args, "et_f_lower", 5.0))
    f_lower_min = min(float(getattr(args, "snapshot_f_lower_min", f_lower_requested)), f_lower_requested)
    f_lower_factor = float(getattr(args, "snapshot_f_lower_factor", 0.8))
    auto_lower = (str(getattr(args, "waveform_mode", "full")) == "snapshot") and (
        not bool(getattr(args, "no_snapshot_auto_f_lower", False))
    )

    if f_lower_min <= 0.0:
        raise ValueError("snapshot_f_lower_min must be positive")
    if not (0.0 < f_lower_factor < 1.0):
        raise ValueError("snapshot_f_lower_factor must be in (0, 1)")

    fs = int(spec.get("sampling_rate", getattr(args, "sampling_rate", 4096)))
    left_n, right_n, _ = _snapshot_sample_counts(
        float(getattr(args, "snapshot_left", -1.0)),
        float(getattr(args, "snapshot_right", 0.05)),
        fs,
    )
    need_left_s = float(left_n) / float(fs)
    need_right_s = float(right_n) / float(fs)

    tried_f: List[float] = []
    tried_pre: List[float] = []
    tried_post: List[float] = []
    tried_len: List[int] = []
    tried_ok: List[int] = []

    f_try = float(f_lower_requested)
    last_error = None

    while True:
        spec_try = dict(spec)
        spec_try["f_lower"] = float(f_try)
        try:
            res = call_generate_et_waveform(
                args,
                mass1=float(spec_try["mass1"]),
                mass2=float(spec_try["mass2"]),
                target_snr=float(spec_try["target_snr"]),
                spin1z=float(spec_try["spin1z"]),
                spin2z=float(spec_try["spin2z"]),
                distance=float(spec_try.get("distance", 410.0)),
                f_lower=float(spec_try["f_lower"]),
                sampling_rate=fs,
                detector=str(spec_try.get("detector", "H1")),
                ra=float(spec_try.get("ra", 0.0)),
                dec=float(spec_try.get("dec", 0.0)),
                polarization=float(spec_try.get("polarization", 0.0)),
                random_seed=int(random_seed),
                snr_f_lower=float(f_lower_requested),
                approximant=str(spec_try.get("approximant", getattr(args, "approximant", "SEOBNRv4"))),
                et_cfg=make_et_config(args),
                snr_validation_rtol=float(getattr(args, "snr_validation_rtol", 1.0e-4)),
                aligo_equivalent_f_lower=getattr(args, "aligo_equivalent_f_lower", None),
                min_post_peak_samples=int(right_n),
            )
            signal_np = np.asarray(res["signal"].numpy(), dtype=np.float32).reshape(-1)
            pk = _peak_index(signal_np)
            pre_avail_s = float(pk) / float(fs)
            post_avail_s = float(max(signal_np.size - 1 - pk, 0)) / float(fs)
            pre_ok = pre_avail_s + 0.5 / float(fs) >= need_left_s
            post_ok = post_avail_s + 0.5 / float(fs) >= need_right_s
            ok = bool(pre_ok and post_ok)
            tried_f.append(float(f_try))
            tried_pre.append(float(pre_avail_s))
            tried_post.append(float(post_avail_s))
            tried_len.append(int(signal_np.size))
            tried_ok.append(1 if ok else 0)

            if ok:
                guard = {
                    "f_lower_requested": float(f_lower_requested),
                    "f_lower_used": float(f_lower_requested),
                    "f_lower_was_lowered": 1.0 if float(f_try) < float(f_lower_requested) - 1e-12 else 0.0,
                    "f_lower_attempts": float(len(tried_f)),
                    "raw_pre_avail_s": float(pre_avail_s),
                    "raw_post_avail_s": float(post_avail_s),
                    "raw_n_samples": float(signal_np.size),
                    "raw_peak_idx": float(pk),
                    "analysis_f_lower": float(f_lower_requested),
                    "waveform_f_lower_used": float(f_try),
                    "raw_pre_support_ok": 1.0 if pre_ok else 0.0,
                    "raw_post_support_ok": 1.0 if post_ok else 0.0,
                    "f_lower_tried": _format_float_list(tried_f),
                    "raw_pre_tried": _format_float_list(tried_pre),
                    "raw_post_tried": _format_float_list(tried_post),
                    "raw_len_tried": _format_float_list(tried_len),
                    "raw_support_ok": 1.0,
                }
                return res, float(f_try), guard

            if not auto_lower:
                raise RuntimeError(
                    "ET waveform does not fully support the requested snapshot: "
                    "pre_ok=%s post_ok=%s pre=%.6gs post=%.6gs required_pre=%.6gs required_post=%.6gs"
                    % (
                        bool(pre_ok), bool(post_ok),
                        float(pre_avail_s), float(post_avail_s),
                        float(need_left_s), float(need_right_s),
                    )
                )

            if f_try <= f_lower_min + 1e-12:
                raise RuntimeError(
                    "ET waveform still does not fully support the requested snapshot "
                    "after reaching snapshot_f_lower_min=%.6g Hz: "
                    "pre_ok=%s post_ok=%s pre=%.6gs post=%.6gs"
                    % (
                        float(f_lower_min), bool(pre_ok), bool(post_ok),
                        float(pre_avail_s), float(post_avail_s),
                    )
                )

        except Exception as e:
            last_error = e
            tried_f.append(float(f_try))
            tried_pre.append(float("nan"))
            tried_post.append(float("nan"))
            tried_len.append(0)
            tried_ok.append(0)

        if (not auto_lower) or (f_try <= f_lower_min + 1e-12):
            if last_error is not None:
                raise last_error
            raise RuntimeError("failed to generate waveform")

        f_next = max(float(f_lower_min), float(f_try) * float(f_lower_factor))
        if abs(f_next - f_try) < 1e-12:
            if last_error is not None:
                raise last_error
            raise RuntimeError("snapshot f_lower guard stalled at %.6g" % float(f_try))
        f_try = float(f_next)



def make_snapshot_arrays(
    res: Dict[str, Any],
    *,
    f_lower_used: float,
    analysis_f_lower: float,
    sampling_rate: int,
    snapshot_left: float,
    snapshot_right: float,
    noise_seed: int,
    max_left_pad_frac: float,
    allow_right_pad: bool,
    guard_info: Dict[str, Any],
    target_snr: float,
    snr_scaling: str = "raw",
    noise_override: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Make a fixed merger-centred aLIGO snapshot."""
    fs = int(sampling_rate)
    dt = 1.0 / float(fs)
    left_n, right_n, total_n = _snapshot_sample_counts(snapshot_left, snapshot_right, fs)

    signal_raw = np.asarray(res["signal"].numpy(), dtype=np.float32).reshape(-1)
    times_raw = np.asarray(res["times"], dtype=np.float64).reshape(-1)
    n_raw = int(signal_raw.size)
    if n_raw < 8:
        raise RuntimeError("raw waveform is too short: n_raw=%d" % n_raw)

    pk_raw = _peak_index(signal_raw)
    start_raw = int(pk_raw - left_n)
    stop_raw = int(pk_raw + right_n + 1)
    src0 = max(start_raw, 0)
    src1 = min(stop_raw, n_raw)
    dst0 = src0 - start_raw
    dst1 = dst0 + max(src1 - src0, 0)

    signal_np = np.zeros(total_n, dtype=np.float32)
    waveform_mask = np.zeros(total_n, dtype=np.uint8)
    if src1 > src0:
        signal_np[dst0:dst1] = signal_raw[src0:src1]
        waveform_mask[dst0:dst1] = 1

    df = 1.0 / (float(total_n) * dt)
    psd = aLIGOZeroDetHighPower(total_n // 2 + 1, df, float(analysis_f_lower))

    signal_ts_before = TimeSeries(np.asarray(signal_np, dtype=np.float64), delta_t=dt)
    snapshot_snr_before = float(sigma(signal_ts_before, psd=psd, low_frequency_cutoff=float(analysis_f_lower)))
    snr_scaling = str(snr_scaling).lower().strip()
    if snr_scaling not in ("raw", "cropped"):
        raise ValueError("snr_scaling must be 'raw' or 'cropped'")

    snapshot_snr_scale_factor = 1.0
    if snr_scaling == "cropped":
        if not np.isfinite(snapshot_snr_before) or snapshot_snr_before <= 0.0:
            raise RuntimeError("cannot rescale cropped snapshot with invalid SNR %.6g" % snapshot_snr_before)
        snapshot_snr_scale_factor = float(target_snr) / float(snapshot_snr_before)
        signal_np = np.asarray(signal_np * snapshot_snr_scale_factor, dtype=np.float32)

    signal_ts_after = TimeSeries(np.asarray(signal_np, dtype=np.float64), delta_t=dt)
    snapshot_snr_after = float(sigma(signal_ts_after, psd=psd, low_frequency_cutoff=float(analysis_f_lower)))

    if noise_override is None:
        noise_ts = noise_from_psd(total_n, dt, psd, seed=int(noise_seed))
        noise_np = np.asarray(noise_ts.numpy(), dtype=np.float32).reshape(-1)
        noise_source = "generated"
        noise_copied = 0.0
    else:
        noise_np = np.asarray(noise_override, dtype=np.float32).reshape(-1)
        if noise_np.size != total_n:
            raise ValueError(
                "copied source noise has %d samples, expected %d for snapshot [%.6g, %.6g] s"
                % (noise_np.size, total_n, float(snapshot_left), float(snapshot_right))
            )
        noise_source = "source_h5"
        noise_copied = 1.0

    noisy_clean = np.asarray(signal_np + noise_np, dtype=np.float32)
    t_merger_abs = float(times_raw[pk_raw]) if times_raw.size == n_raw else float(res.get("epoch", 0.0)) + float(pk_raw) * dt
    time_rel = (np.arange(total_n, dtype=np.float64) - float(left_n)) * dt
    times_abs = t_merger_abs + time_rel

    left_pad = int(max(0, -start_raw))
    right_pad = int(max(0, stop_raw - n_raw))
    crop_left = int(max(0, start_raw))
    crop_right = int(max(0, n_raw - stop_raw))
    pre_real = int(max(left_n - left_pad, 0))
    post_real = int(max(right_n - right_pad, 0))

    left_pad_frac = float(left_pad) / float(max(left_n, 1))
    if np.isfinite(float(max_left_pad_frac)) and left_pad_frac > float(max_left_pad_frac) + 1e-12:
        raise RuntimeError(
            "snapshot left padding fraction %.3f is above limit %.3f. "
            "Lower --snapshot-f-lower-min or increase --snapshot-max-left-pad-frac. "
            "waveform_f_lower_used=%.6g, raw_pre_avail_s=%.6g"
            % (left_pad_frac, float(max_left_pad_frac), float(f_lower_used), float(guard_info.get("raw_pre_avail_s", float("nan"))))
        )
    if right_pad > 0 and not bool(allow_right_pad):
        raise RuntimeError(
            "snapshot needed right padding (%d samples). This is unexpected for the +%.6g s post-merger window. "
            "Use --snapshot-allow-right-pad if you really want to allow it."
            % (right_pad, float(snapshot_right))
        )

    snapshot_info = dict(guard_info or {})
    snapshot_info.update(
        {
            "snapshot_enabled": 1.0,
            "f_lower_used": float(analysis_f_lower),
            "analysis_f_lower": float(analysis_f_lower),
            "waveform_f_lower_used": float(f_lower_used),
            "snapshot_left_s": float(snapshot_left),
            "snapshot_right_s": float(snapshot_right),
            "snapshot_n_samples": float(total_n),
            "snapshot_peak_idx": float(left_n),
            "snapshot_start_idx_raw": float(start_raw),
            "snapshot_stop_idx_raw_exclusive": float(stop_raw),
            "snapshot_src_start_idx_raw": float(src0),
            "snapshot_src_stop_idx_raw_exclusive": float(src1),
            "snapshot_left_pad": float(left_pad),
            "snapshot_right_pad": float(right_pad),
            "snapshot_crop_left": float(crop_left),
            "snapshot_crop_right": float(crop_right),
            "snapshot_left_pad_frac": float(left_pad_frac),
            "snapshot_right_pad_frac": float(right_pad) / float(max(right_n, 1)),
            "snapshot_signal_real_frac": float(waveform_mask.mean()) if waveform_mask.size > 0 else 0.0,
            "snapshot_pre_real_frac": float(pre_real) / float(max(left_n, 1)),
            "snapshot_post_real_frac": float(post_real) / float(max(right_n, 1)),
            "snapshot_snr_target": float(target_snr),
            "snapshot_snr_before": float(snapshot_snr_before),
            "snapshot_snr_after": float(snapshot_snr_after),
            "snapshot_snr_scale_factor": float(snapshot_snr_scale_factor),
            "noise_copied": float(noise_copied),
            "snapshot_snr_scaling": str(snr_scaling),
            "noise_source": str(noise_source),
            "signal_source": "generated",
            "snr_target_full": float(target_snr),
            "snr_achieved_full": float(res.get("achieved_snr", target_snr)),
            "snr_achieved_snapshot": float(snapshot_snr_after),
            "snr_target_error_fraction": float(res.get("snr_target_error_fraction", 0.0)),
            "signal_scale_factor": float(res.get("signal_scale_factor", 1.0)) * float(snapshot_snr_scale_factor),
            "reference_distance_mpc": float(res.get("reference_distance_mpc", 410.0)),
            "effective_distance_mpc": float(res.get("effective_distance_mpc", 410.0)) / float(snapshot_snr_scale_factor),
            "clean_rms_before_scaling_full": float(res.get("clean_rms_before_scaling_full", 0.0)),
            "clean_rms_after_scaling_full": float(res.get("clean_rms_after_scaling_full", 0.0)),
        }
    )
    snapshot_info.update(amplitude_diagnostics(signal_np, noise_np, noisy_clean))

    return {
        "signal_np": signal_np,
        "noise_np": noise_np,
        "noisy_clean": noisy_clean,
        "times_abs": times_abs.astype(np.float64),
        "time_rel": time_rel.astype(np.float64),
        "waveform_mask": waveform_mask,
        "snapshot_info": snapshot_info,
        "psd": psd,
    }




def make_et_snapshot_arrays(
    res: Dict[str, Any],
    *,
    f_lower_used: float,
    analysis_f_lower: float,
    sampling_rate: int,
    snapshot_left: float,
    snapshot_right: float,
    noise_seed: int,
    max_left_pad_frac: float,
    allow_right_pad: bool,
    guard_info: Dict[str, Any],
    target_snr: float,
    snr_scaling: str = "raw",
    et_cfg: Optional[ETConfig] = None,
) -> Dict[str, Any]:
    """Crop a supervisor-style full ET observation to the model window.

    The ET noise is NOT regenerated on the short snapshot FFT grid.  The full
    signal, full ET-PSD noise realisation, and their full measurement are first
    constructed together in ``generate_et_waveform``.  This function then uses
    one identical merger-centred crop for all three arrays.

    A snapshot-length ET PSD is still constructed for snapshot SNR diagnostics
    and downstream whitening, but it is not used to draw a second noise series.
    """
    _ = noise_seed  # Retained for interface compatibility; noise is already stored in res.
    _ = max_left_pad_frac
    _ = allow_right_pad

    fs = int(sampling_rate)
    dt = 1.0 / float(fs)
    left_n, right_n, total_n = _snapshot_sample_counts(
        snapshot_left, snapshot_right, fs
    )

    signal_raw = np.asarray(res["signal"].numpy(), dtype=np.float32).reshape(-1)
    noise_raw = np.asarray(res["noise"].numpy(), dtype=np.float32).reshape(-1)
    noisy_raw = np.asarray(res["noisy_signal"].numpy(), dtype=np.float32).reshape(-1)
    times_raw = np.asarray(res["times"], dtype=np.float64).reshape(-1)

    n_raw = int(signal_raw.size)
    if n_raw < 8:
        raise RuntimeError("raw ET waveform is too short: n_raw=%d" % n_raw)
    if noise_raw.size != n_raw or noisy_raw.size != n_raw:
        raise RuntimeError(
            "full ET array length mismatch: signal=%d noise=%d measurement=%d"
            % (n_raw, noise_raw.size, noisy_raw.size)
        )

    pk_raw = _peak_index(signal_raw)
    start_raw = int(pk_raw - left_n)
    stop_raw = int(pk_raw + right_n + 1)

    # Require the model window to be a literal crop of the full ET observation.
    # No signal padding or new noise samples are introduced at this stage.
    if start_raw < 0 or stop_raw > n_raw:
        raise RuntimeError(
            "ET snapshot [%d:%d] is not fully contained in the full observation "
            "(n=%d, peak=%d). Generate a longer waveform / lower the waveform "
            "start frequency rather than padding the ET observation."
            % (start_raw, stop_raw, n_raw, pk_raw)
        )

    signal_np = np.asarray(signal_raw[start_raw:stop_raw], dtype=np.float32)
    noise_np = np.asarray(noise_raw[start_raw:stop_raw], dtype=np.float32)
    noisy_clean = np.asarray(noisy_raw[start_raw:stop_raw], dtype=np.float32)

    if signal_np.size != total_n or noise_np.size != total_n or noisy_clean.size != total_n:
        raise RuntimeError(
            "ET crop length mismatch: expected=%d signal=%d noise=%d measurement=%d"
            % (total_n, signal_np.size, noise_np.size, noisy_clean.size)
        )

    waveform_mask = np.ones(total_n, dtype=np.uint8)

    # Confirm that the saved snapshot is the exact full-observation crop and
    # still satisfies d = h + n.
    measurement_closure_max_abs = float(
        np.max(
            np.abs(
                np.asarray(noisy_clean, dtype=np.float64)
                - np.asarray(signal_np, dtype=np.float64)
                - np.asarray(noise_np, dtype=np.float64)
            )
        )
    )
    closure_scale = max(
        _max_abs_value(noisy_clean),
        _max_abs_value(signal_np),
        _max_abs_value(noise_np),
        1.0e-30,
    )
    if (not np.isfinite(measurement_closure_max_abs)) or (
        measurement_closure_max_abs / closure_scale > 1.0e-6
    ):
        raise RuntimeError(
            "ET snapshot closure failed: max|d-h-n|=%.6g relative=%.6g"
            % (
                measurement_closure_max_abs,
                measurement_closure_max_abs / closure_scale,
            )
        )

    # Build the same ET-B detector PSD on the retained FFT grid for snapshot SNR
    # diagnostics and downstream whitening. Noise has already been drawn from
    # the full-duration ET PSD and is not regenerated here.
    if et_cfg is None:
        et_cfg = ETConfig()
    psd = build_et_psd_for_length(
        total_n, dt, float(analysis_f_lower), et_cfg
    )

    signal_ts_before = TimeSeries(
        np.asarray(signal_np, dtype=np.float64), delta_t=dt
    )
    snapshot_snr_before = float(
        sigma(
            signal_ts_before,
            psd=psd,
            low_frequency_cutoff=float(analysis_f_lower),
        )
    )

    snr_scaling = str(snr_scaling).lower().strip()
    if snr_scaling not in ("raw", "cropped"):
        raise ValueError("snr_scaling must be 'raw' or 'cropped'")

    # Rescaling after cropping would break the full-observation construction.
    # ET snapshot mode therefore uses only the raw full-waveform SNR convention.
    if snr_scaling != "raw":
        raise ValueError(
            "ET full-observation cropping requires --snapshot-snr-scaling raw; "
            "cropped rescaling would alter the supervisor-style measurement."
        )
    snapshot_snr_scale_factor = 1.0

    signal_ts_after = signal_ts_before
    snapshot_snr_after = snapshot_snr_before

    # Compute the aLIGO-equivalent SNR of the exact clean waveform retained in
    # the model input. This is diagnostic metadata; the primary mapping remains
    # the full-waveform value computed in generate_et_waveform().
    aligo_equivalent_f_lower_used = float(
        res.get("aligo_equivalent_f_lower_used", analysis_f_lower)
    )
    snr_aligo_equivalent_snapshot = compute_aligo_equivalent_snr(
        signal_ts_after,
        delta_t=dt,
        f_lower=aligo_equivalent_f_lower_used,
    )
    snr_et_to_aligo_ratio_snapshot = _safe_ratio(
        snr_aligo_equivalent_snapshot, snapshot_snr_after
    )

    t_merger_abs = (
        float(times_raw[pk_raw])
        if times_raw.size == n_raw
        else float(res.get("epoch", 0.0)) + float(pk_raw) * dt
    )
    time_rel = (np.arange(total_n, dtype=np.float64) - float(left_n)) * dt
    times_abs = t_merger_abs + time_rel

    # The ET snapshot is a literal crop and therefore contains no padding.
    left_pad = 0
    right_pad = 0
    crop_left = int(start_raw)
    crop_right = int(n_raw - stop_raw)

    snapshot_info = dict(guard_info or {})
    snapshot_info.update(
        {
            "snapshot_enabled": 1.0,
            "f_lower_used": float(analysis_f_lower),
            "analysis_f_lower": float(analysis_f_lower),
            "waveform_f_lower_used": float(f_lower_used),
            "snapshot_left_s": float(snapshot_left),
            "snapshot_right_s": float(snapshot_right),
            "snapshot_n_samples": float(total_n),
            "snapshot_peak_idx": float(left_n),
            "snapshot_start_idx_raw": float(start_raw),
            "snapshot_stop_idx_raw_exclusive": float(stop_raw),
            "snapshot_src_start_idx_raw": float(start_raw),
            "snapshot_src_stop_idx_raw_exclusive": float(stop_raw),
            "snapshot_left_pad": float(left_pad),
            "snapshot_right_pad": float(right_pad),
            "snapshot_crop_left": float(crop_left),
            "snapshot_crop_right": float(crop_right),
            "snapshot_left_pad_frac": 0.0,
            "snapshot_right_pad_frac": 0.0,
            "snapshot_signal_real_frac": 1.0,
            "snapshot_pre_real_frac": 1.0,
            "snapshot_post_real_frac": 1.0,
            "snapshot_snr_target": float(target_snr),
            "snapshot_snr_before": float(snapshot_snr_before),
            "snapshot_snr_after": float(snapshot_snr_after),
            "snapshot_snr_scale_factor": float(snapshot_snr_scale_factor),
            "noise_copied": 0.0,
            "snapshot_snr_scaling": str(snr_scaling),
            "noise_source": "generated_full_et_psd_cropped",
            "signal_source": "generated_full_et_then_cropped",
            "snr_target_full": float(target_snr),
            "snr_achieved_full": float(res.get("achieved_snr", target_snr)),
            "snr_achieved_snapshot": float(snapshot_snr_after),
            "snr_target_error_fraction": float(
                res.get("snr_target_error_fraction", 0.0)
            ),
            "snr_ref_et_full": float(res.get("snr_ref_et_full", float("nan"))),
            "snr_ref_aligo_full": float(
                res.get("snr_ref_aligo_full", float("nan"))
            ),
            "snr_et_to_aligo_ratio_full": float(
                res.get("snr_et_to_aligo_ratio_full", float("nan"))
            ),
            "snr_aligo_equivalent_full": float(
                res.get("snr_aligo_equivalent_full", float("nan"))
            ),
            "snr_aligo_equivalent_snapshot": float(
                snr_aligo_equivalent_snapshot
            ),
            "snr_et_to_aligo_ratio_snapshot": float(
                snr_et_to_aligo_ratio_snapshot
            ),
            "aligo_equivalent_f_lower_used": float(
                aligo_equivalent_f_lower_used
            ),
            "signal_scale_factor": float(
                res.get("signal_scale_factor", 1.0)
            ),
            "reference_distance_mpc": float(
                res.get("reference_distance_mpc", 410.0)
            ),
            "effective_distance_mpc": float(
                res.get("effective_distance_mpc", 410.0)
            ),
            "clean_rms_before_scaling_full": float(
                res.get("clean_rms_before_scaling_full", 0.0)
            ),
            "clean_rms_after_scaling_full": float(
                res.get("clean_rms_after_scaling_full", 0.0)
            ),
            "full_noise_rms_before_crop": float(
                res.get("full_noise_rms_before_crop", float("nan"))
            ),
            "full_measurement_rms_before_crop": float(
                res.get("full_measurement_rms_before_crop", float("nan"))
            ),
            "full_measurement_closure_max_abs": float(
                res.get("full_measurement_closure_max_abs", float("nan"))
            ),
            "post_peak_samples_before_pad": float(
                res.get("post_peak_samples_before_pad", 0.0)
            ),
            "post_peak_zero_pad_samples": float(
                res.get("post_peak_zero_pad_samples", 0.0)
            ),
            "post_peak_samples_after_pad": float(
                res.get("post_peak_samples_after_pad", float("nan"))
            ),
            "measurement_closure_max_abs": float(
                measurement_closure_max_abs
            ),
            "measurement_is_full_crop": 1.0,
        }
    )
    snapshot_info.update(
        amplitude_diagnostics(signal_np, noise_np, noisy_clean)
    )

    return {
        "signal_np": signal_np,
        "noise_np": noise_np,
        "noisy_clean": noisy_clean,
        "times_abs": times_abs.astype(np.float64),
        "time_rel": time_rel.astype(np.float64),
        "waveform_mask": waveform_mask,
        "snapshot_info": snapshot_info,
        "psd": psd,
    }




# -----------------------------------------------------------------------------
# Waveform preparation and diagnostics
# -----------------------------------------------------------------------------

def prepare_ligo_waveform_arrays_for_spec(
    spec: Dict[str, Any],
    args: argparse.Namespace,
    waveform_seed: int,
    noise_seed: int,
) -> Tuple[Dict[str, Any], Dict[str, Any], float]:
    sampling_rate = int(spec.get("sampling_rate", getattr(args, "sampling_rate", 4096)))
    f_lower_requested = float(spec.get("f_lower", getattr(args, "f_lower", 20.0)))

    if str(getattr(args, "waveform_mode", "full")) == "snapshot":
        res, waveform_f_lower_used, guard_info = generate_ligo_waveform_guarded(spec, args, random_seed=int(waveform_seed))
        spec["f_lower_requested"] = float(f_lower_requested)
        spec["waveform_f_lower_used"] = float(waveform_f_lower_used)
        spec["f_lower"] = float(f_lower_requested)
        arrays = make_snapshot_arrays(
            res,
            f_lower_used=float(waveform_f_lower_used),
            analysis_f_lower=float(f_lower_requested),
            sampling_rate=sampling_rate,
            snapshot_left=float(getattr(args, "snapshot_left", -1.0)),
            snapshot_right=float(getattr(args, "snapshot_right", 0.05)),
            noise_seed=int(noise_seed),
            max_left_pad_frac=float(getattr(args, "snapshot_max_left_pad_frac", 1.0)),
            allow_right_pad=bool(getattr(args, "snapshot_allow_right_pad", False)),
            guard_info=guard_info,
            target_snr=float(spec["target_snr"]),
            snr_scaling=str(getattr(args, "snapshot_snr_scaling", "raw")),
            noise_override=spec.get("source_noise", None),
        )
        res["psd"] = arrays.get("psd", res.get("psd"))
        return res, arrays, float(f_lower_requested)

    # In full mode, the generator receives the final noise seed directly.
    res = call_generate_ligo_waveform(
        args,
        mass1=float(spec["mass1"]),
        mass2=float(spec["mass2"]),
        target_snr=float(spec["target_snr"]),
        spin1z=float(spec["spin1z"]),
        spin2z=float(spec["spin2z"]),
        distance=float(spec.get("distance", 410.0)),
        f_lower=float(f_lower_requested),
        sampling_rate=sampling_rate,
        detector=str(spec.get("detector", "H1")),
        ra=float(spec.get("ra", 0.0)),
        dec=float(spec.get("dec", 0.0)),
        polarization=float(spec.get("polarization", 0.0)),
        random_seed=int(noise_seed),
        approximant=str(spec.get("approximant", getattr(args, "approximant", "SEOBNRv4"))),
    )
    signal_np = np.asarray(res["signal"].numpy(), dtype=np.float32)
    if spec.get("source_noise", None) is None:
        noise_np = np.asarray(res["noise"].numpy(), dtype=np.float32)
        noise_source = "generated"
        noise_copied = 0.0
    else:
        noise_np = np.asarray(spec["source_noise"], dtype=np.float32).reshape(-1)
        if noise_np.size != signal_np.size:
            raise ValueError("copied source noise has %d samples, expected %d" % (noise_np.size, signal_np.size))
        noise_source = "source_h5"
        noise_copied = 1.0
    noisy_clean = np.asarray(signal_np + noise_np, dtype=np.float32)
    times_abs = np.asarray(res["times"], dtype=np.float64)
    pk = _peak_index(signal_np)
    time_rel = (np.arange(signal_np.size) - pk) * (1.0 / float(sampling_rate))
    arrays = {
        "signal_np": signal_np,
        "noise_np": noise_np,
        "noisy_clean": noisy_clean,
        "times_abs": times_abs,
        "time_rel": time_rel,
        "waveform_mask": np.ones(signal_np.size, dtype=np.uint8),
        "snapshot_info": full_mode_record_info(
            res,
            signal_np,
            noise_np,
            float(spec["target_snr"]),
            sampling_rate,
            f_lower_requested,
            noise_source,
            noise_copied,
        ),
        "psd": res.get("psd", None),
    }
    return res, arrays, float(f_lower_requested)





def prepare_et_waveform_arrays_for_spec(
    spec: Dict[str, Any],
    args: argparse.Namespace,
    waveform_seed: int,
    noise_seed: int,
) -> Tuple[Dict[str, Any], Dict[str, Any], float]:
    """Prepare a fully generated ET signal, ET noise, and ET measurement."""
    if spec.get("source_noise", None) is not None or spec.get("source_signal", None) is not None:
        raise ValueError("--detector-mode et does not accept copied source signal or noise arrays")

    sampling_rate = int(spec.get("sampling_rate", getattr(args, "sampling_rate", 4096)))
    # A source HDF5 file may store the aLIGO training cutoff, typically 20 Hz.
    # Physical ET generation instead uses the ET detector cutoff, default 5 Hz.
    f_lower_requested = float(getattr(args, "et_f_lower", 5.0))
    et_cfg = make_et_config(args)
    et_spec = dict(spec)
    et_spec["f_lower"] = float(f_lower_requested)

    if str(getattr(args, "waveform_mode", "full")) == "snapshot":
        # Generate the full ET observation once, including its detector-noise
        # draw, using the final noise seed before any downstream cropping.
        res, waveform_f_lower_used, guard_info = generate_et_waveform_guarded(
            et_spec, args, random_seed=int(noise_seed)
        )
        spec["f_lower_requested"] = float(f_lower_requested)
        spec["waveform_f_lower_used"] = float(waveform_f_lower_used)
        # Record the ET analysis cutoff explicitly in the generated metadata.
        spec["f_lower"] = float(f_lower_requested)
        arrays = make_et_snapshot_arrays(
            res,
            f_lower_used=float(waveform_f_lower_used),
            analysis_f_lower=float(f_lower_requested),
            sampling_rate=sampling_rate,
            snapshot_left=float(getattr(args, "snapshot_left", -1.0)),
            snapshot_right=float(getattr(args, "snapshot_right", 0.05)),
            noise_seed=int(noise_seed),
            max_left_pad_frac=float(getattr(args, "snapshot_max_left_pad_frac", 1.0)),
            allow_right_pad=bool(getattr(args, "snapshot_allow_right_pad", False)),
            guard_info=guard_info,
            target_snr=float(spec["target_snr"]),
            snr_scaling=str(getattr(args, "snapshot_snr_scaling", "raw")),
            et_cfg=et_cfg,
        )
        res["psd"] = arrays.get("psd", res.get("psd"))
        return res, arrays, float(f_lower_requested)

    res = call_generate_et_waveform(
        args,
        mass1=float(spec["mass1"]),
        mass2=float(spec["mass2"]),
        target_snr=float(spec["target_snr"]),
        spin1z=float(spec["spin1z"]),
        spin2z=float(spec["spin2z"]),
        distance=float(spec.get("distance", 410.0)),
        f_lower=float(f_lower_requested),
        sampling_rate=sampling_rate,
        detector=str(spec.get("detector", "H1")),
        ra=float(spec.get("ra", 0.0)),
        dec=float(spec.get("dec", 0.0)),
        polarization=float(spec.get("polarization", 0.0)),
        random_seed=int(noise_seed),
        approximant=str(spec.get("approximant", getattr(args, "approximant", "SEOBNRv4"))),
        et_cfg=et_cfg,
        snr_validation_rtol=float(getattr(args, "snr_validation_rtol", 1.0e-4)),
        aligo_equivalent_f_lower=getattr(args, "aligo_equivalent_f_lower", None),
    )
    signal_np = np.asarray(res["signal"].numpy(), dtype=np.float32)
    noise_np = np.asarray(res["noise"].numpy(), dtype=np.float32)
    noisy_clean = np.asarray(signal_np + noise_np, dtype=np.float32)
    times_abs = np.asarray(res["times"], dtype=np.float64)
    pk = _peak_index(signal_np)
    time_rel = (np.arange(signal_np.size) - pk) * (1.0 / float(sampling_rate))
    arrays = {
        "signal_np": signal_np,
        "noise_np": noise_np,
        "noisy_clean": noisy_clean,
        "times_abs": times_abs,
        "time_rel": time_rel,
        "waveform_mask": np.ones(signal_np.size, dtype=np.uint8),
        "psd": res.get("psd", None),
        "snapshot_info": full_mode_record_info(
            res,
            signal_np,
            noise_np,
            float(spec["target_snr"]),
            sampling_rate,
            f_lower_requested,
            "generated_et_psd",
            0.0,
        ),
    }
    return res, arrays, float(f_lower_requested)





def _rms_value(x: np.ndarray) -> float:
    arr = np.asarray(x, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(arr * arr)))


def _max_abs_value(x: np.ndarray) -> float:
    arr = np.asarray(x, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        return 0.0
    return float(np.max(np.abs(arr)))


def _safe_ratio(numerator: float, denominator: float) -> float:
    numerator = float(numerator)
    denominator = float(denominator)
    if not np.isfinite(numerator) or not np.isfinite(denominator) or denominator <= 0.0:
        return float("nan")
    return float(numerator / denominator)


def amplitude_diagnostics(
    signal_np: np.ndarray,
    noise_np: np.ndarray,
    measurement_np: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    signal_np = np.asarray(signal_np, dtype=np.float64).reshape(-1)
    noise_np = np.asarray(noise_np, dtype=np.float64).reshape(-1)
    if measurement_np is None:
        measurement_np = signal_np + noise_np
    measurement_np = np.asarray(measurement_np, dtype=np.float64).reshape(-1)

    clean_rms = _rms_value(signal_np)
    noise_rms = _rms_value(noise_np)
    clean_peak = _max_abs_value(signal_np)
    noise_peak = _max_abs_value(noise_np)
    return {
        "clean_rms": float(clean_rms),
        "noise_rms": float(noise_rms),
        "measurement_rms": float(_rms_value(measurement_np)),
        "clean_peak_abs": float(clean_peak),
        "noise_peak_abs": float(noise_peak),
        "clean_to_noise_rms_ratio": _safe_ratio(clean_rms, noise_rms),
        "clean_peak_to_noise_rms_ratio": _safe_ratio(clean_peak, noise_rms),
    }


def full_mode_record_info(
    res: Dict[str, Any],
    signal_np: np.ndarray,
    noise_np: np.ndarray,
    target_snr: float,
    sampling_rate: int,
    f_lower: float,
    noise_source: str,
    noise_copied: float,
) -> Dict[str, Any]:
    signal_np = np.asarray(signal_np, dtype=np.float32).reshape(-1)
    noise_np = np.asarray(noise_np, dtype=np.float32).reshape(-1)
    measurement_np = np.asarray(signal_np + noise_np, dtype=np.float32)
    pk = _peak_index(signal_np)
    info: Dict[str, Any] = {
        "snapshot_enabled": 0.0,
        "snapshot_left_s": 0.0,
        "snapshot_right_s": 0.0,
        "snapshot_n_samples": float(signal_np.size),
        "snapshot_peak_idx": float(pk),
        "snapshot_start_idx_raw": 0.0,
        "snapshot_stop_idx_raw_exclusive": float(signal_np.size),
        "snapshot_src_start_idx_raw": 0.0,
        "snapshot_src_stop_idx_raw_exclusive": float(signal_np.size),
        "snapshot_left_pad": 0.0,
        "snapshot_right_pad": 0.0,
        "snapshot_crop_left": 0.0,
        "snapshot_crop_right": 0.0,
        "snapshot_left_pad_frac": 0.0,
        "snapshot_right_pad_frac": 0.0,
        "snapshot_signal_real_frac": 1.0,
        "snapshot_pre_real_frac": 1.0,
        "snapshot_post_real_frac": 1.0,
        "f_lower_requested": float(f_lower),
        "f_lower_used": float(f_lower),
        "analysis_f_lower": float(f_lower),
        "waveform_f_lower_used": float(f_lower),
        "f_lower_was_lowered": 0.0,
        "f_lower_attempts": 1.0,
        "raw_pre_avail_s": float(pk) / float(sampling_rate),
        "raw_post_avail_s": float(max(signal_np.size - 1 - pk, 0)) / float(sampling_rate),
        "raw_n_samples": float(signal_np.size),
        "raw_peak_idx": float(pk),
        "raw_pre_support_ok": 1.0,
        "raw_post_support_ok": 1.0,
        "raw_support_ok": 1.0,
        "f_lower_tried": "%.6g" % float(f_lower),
        "raw_pre_tried": "%.6g" % (float(pk) / float(sampling_rate)),
        "raw_post_tried": "%.6g" % (float(max(signal_np.size - 1 - pk, 0)) / float(sampling_rate)),
        "raw_len_tried": "%d" % int(signal_np.size),
        "snapshot_snr_target": float(target_snr),
        "snapshot_snr_before": float(res.get("achieved_snr", target_snr)),
        "snapshot_snr_after": float(res.get("achieved_snr", target_snr)),
        "snapshot_snr_scale_factor": 1.0,
        "noise_copied": float(noise_copied),
        "snapshot_snr_scaling": "raw",
        "noise_source": str(noise_source),
        "signal_source": "generated",
        "snr_target_full": float(target_snr),
        "snr_achieved_full": float(res.get("achieved_snr", target_snr)),
        "snr_achieved_snapshot": float(res.get("achieved_snr", target_snr)),
        "snr_target_error_fraction": float(res.get("snr_target_error_fraction", 0.0)),
        "snr_ref_et_full": float(res.get("snr_ref_et_full", float("nan"))),
        "snr_ref_aligo_full": float(res.get("snr_ref_aligo_full", float("nan"))),
        "snr_et_to_aligo_ratio_full": float(res.get("snr_et_to_aligo_ratio_full", float("nan"))),
        "snr_aligo_equivalent_full": float(res.get("snr_aligo_equivalent_full", float("nan"))),
        "snr_aligo_equivalent_snapshot": float(res.get("snr_aligo_equivalent_full", float("nan"))),
        "snr_et_to_aligo_ratio_snapshot": float(res.get("snr_et_to_aligo_ratio_full", float("nan"))),
        "aligo_equivalent_f_lower_used": float(res.get("aligo_equivalent_f_lower_used", float("nan"))),
        "signal_scale_factor": float(res.get("signal_scale_factor", 1.0)),
        "reference_distance_mpc": float(res.get("reference_distance_mpc", 410.0)),
        "effective_distance_mpc": float(res.get("effective_distance_mpc", 410.0)),
        "clean_rms_before_scaling_full": float(res.get("clean_rms_before_scaling_full", 0.0)),
        "clean_rms_after_scaling_full": float(res.get("clean_rms_after_scaling_full", _rms_value(signal_np))),
    }
    info.update(amplitude_diagnostics(signal_np, noise_np, measurement_np))
    return info








def prepare_et_noise_swap_arrays_for_spec(
    spec: Dict[str, Any],
    args: argparse.Namespace,
    waveform_seed: int,
    noise_seed: int,
) -> Tuple[Dict[str, Any], Dict[str, Any], float]:
    """Case A: copy a source aLIGO snapshot and replace only its noise colour.

    This deliberately follows the earlier successful ET-B source-RMS swap:
    the source clean waveform is copied unchanged, fresh ET-B-coloured Gaussian
    noise is drawn on the same snapshot grid, that noise is rescaled to the RMS
    of the copied source-noise realisation, and the saved ET PSD is multiplied
    by the square of the same scale factor.
    """
    _ = waveform_seed  # The clean waveform is copied from the source dataset.
    if "source_signal" not in spec or "source_noise" not in spec:
        raise ValueError(
            "Case A / et_noise_swap requires source_signal and source_noise from --specs-from-h5"
        )

    if str(getattr(args, "waveform_mode", "snapshot")) != "snapshot":
        raise ValueError("Case A currently requires --waveform-mode snapshot")

    sampling_rate = int(spec.get("sampling_rate", getattr(args, "sampling_rate", 4096)))
    # Case A retains the source/aLIGO analysis band rather than the 5 Hz cutoff
    # used by the physical ET construction in Case B.
    f_lower_requested = float(spec.get("f_lower", getattr(args, "f_lower", 20.0)))
    et_cfg = make_et_config(args)
    dt = 1.0 / float(sampling_rate)

    signal_np = np.asarray(spec["source_signal"], dtype=np.float32).reshape(-1)
    source_noise_np = np.asarray(spec["source_noise"], dtype=np.float32).reshape(-1)
    if signal_np.size < 8:
        raise RuntimeError("Case-A source signal is too short: n=%d" % int(signal_np.size))
    if source_noise_np.size != signal_np.size:
        raise ValueError(
            "Case-A source noise has %d samples, expected %d"
            % (source_noise_np.size, signal_np.size)
        )

    total_n = int(signal_np.size)
    psd_raw = build_et_noise_swap_psd_for_length(
        total_n, dt, float(f_lower_requested), et_cfg
    )

    quiet = not bool(getattr(args, "verbose", False))
    with quiet_external_errors(quiet):
        raw_noise_ts = noise_from_psd(total_n, dt, psd_raw, seed=int(noise_seed))
    et_noise_raw = np.asarray(raw_noise_ts.numpy(), dtype=np.float64).reshape(-1)

    source_rms = _rms_value(source_noise_np)
    raw_rms = _rms_value(et_noise_raw)
    if not np.isfinite(source_rms) or source_rms <= 0.0:
        raise RuntimeError(
            "cannot source-RMS scale Case-A ET noise because source noise RMS is %.6g"
            % source_rms
        )
    if not np.isfinite(raw_rms) or raw_rms <= 0.0:
        raise RuntimeError(
            "cannot source-RMS scale Case-A ET noise because raw ET noise RMS is %.6g"
            % raw_rms
        )

    scale_mode = str(getattr(args, "noise_scale_mode", "source-rms")).lower().strip()
    if scale_mode != "source-rms":
        raise ValueError(
            "Case A is defined as the controlled source-RMS swap; use --noise-scale-mode source-rms"
        )

    noise_scale = float(source_rms) / float(raw_rms)
    noise_np = np.asarray(et_noise_raw * noise_scale, dtype=np.float32)
    noisy_clean = np.asarray(signal_np + noise_np, dtype=np.float32)

    psd_np = np.asarray(psd_raw.numpy(), dtype=np.float64).reshape(-1)
    psd_np = psd_np * float(noise_scale) ** 2
    scaled_psd = FrequencySeries(psd_np, delta_f=float(psd_raw.delta_f))

    scaled_rms = _rms_value(noise_np)
    rms_match_relerr = abs(float(scaled_rms) - float(source_rms)) / max(
        abs(float(source_rms)), 1.0e-300
    )
    if (not np.isfinite(rms_match_relerr)) or rms_match_relerr > 1.0e-5:
        raise RuntimeError(
            "Case-A source-RMS closure failed: source=%.6g scaled_ET=%.6g relerr=%.3g"
            % (source_rms, scaled_rms, rms_match_relerr)
        )

    measurement_closure_max_abs = float(
        np.max(
            np.abs(
                np.asarray(noisy_clean, dtype=np.float64)
                - np.asarray(signal_np, dtype=np.float64)
                - np.asarray(noise_np, dtype=np.float64)
            )
        )
    )
    closure_scale = max(
        _max_abs_value(noisy_clean),
        _max_abs_value(signal_np),
        _max_abs_value(noise_np),
        1.0e-30,
    )
    if measurement_closure_max_abs / closure_scale > 1.0e-6:
        raise RuntimeError(
            "Case-A measurement closure failed: max|d-h-n|=%.6g relative=%.6g"
            % (measurement_closure_max_abs, measurement_closure_max_abs / closure_scale)
        )

    signal_ts = TimeSeries(np.asarray(signal_np, dtype=np.float64), delta_t=dt)
    try:
        raw_clean_snr_et = float(
            sigma(signal_ts, psd=psd_raw, low_frequency_cutoff=float(f_lower_requested))
        )
    except Exception:
        raw_clean_snr_et = float("nan")
    try:
        clean_snr_scaled_et = float(
            sigma(signal_ts, psd=scaled_psd, low_frequency_cutoff=float(f_lower_requested))
        )
    except Exception:
        clean_snr_scaled_et = float("nan")

    source_times = spec.get("source_times", None)
    times_abs = None
    if source_times is not None:
        ttmp = np.asarray(source_times, dtype=np.float64).reshape(-1)
        if ttmp.size == total_n:
            times_abs = ttmp

    pk = _peak_index(signal_np)
    if times_abs is None:
        time_rel = (np.arange(total_n, dtype=np.float64) - float(pk)) * dt
        times_abs = time_rel.copy()
    else:
        t_merger = float(times_abs[pk]) if 0 <= pk < times_abs.size else 0.0
        time_rel = times_abs - t_merger

    waveform_mask = spec.get("source_waveform_mask", None)
    if waveform_mask is None:
        waveform_mask = np.ones(total_n, dtype=np.uint8)
    else:
        waveform_mask = np.asarray(waveform_mask, dtype=np.uint8).reshape(-1)
        if waveform_mask.size != total_n:
            waveform_mask = np.ones(total_n, dtype=np.uint8)

    left_n = int(pk)
    right_n = int(max(total_n - 1 - pk, 0))
    snapshot_info: Dict[str, Any] = {
        "snapshot_enabled": 1.0,
        "f_lower_requested": float(f_lower_requested),
        "f_lower_used": float(f_lower_requested),
        "analysis_f_lower": float(f_lower_requested),
        "waveform_f_lower_used": float(f_lower_requested),
        "f_lower_was_lowered": 0.0,
        "f_lower_attempts": 1.0,
        "raw_pre_avail_s": float(left_n) / float(sampling_rate),
        "raw_post_avail_s": float(right_n) / float(sampling_rate),
        "raw_n_samples": float(total_n),
        "raw_peak_idx": float(pk),
        "raw_pre_support_ok": 1.0,
        "raw_post_support_ok": 1.0,
        "raw_support_ok": 1.0,
        "f_lower_tried": "%.6g" % float(f_lower_requested),
        "raw_pre_tried": "%.6g" % (float(left_n) / float(sampling_rate)),
        "raw_post_tried": "%.6g" % (float(right_n) / float(sampling_rate)),
        "raw_len_tried": "%d" % int(total_n),
        "snapshot_left_s": -float(left_n) / float(sampling_rate),
        "snapshot_right_s": float(right_n) / float(sampling_rate),
        "snapshot_n_samples": float(total_n),
        "snapshot_peak_idx": float(pk),
        "snapshot_start_idx_raw": 0.0,
        "snapshot_stop_idx_raw_exclusive": float(total_n),
        "snapshot_src_start_idx_raw": 0.0,
        "snapshot_src_stop_idx_raw_exclusive": float(total_n),
        "snapshot_left_pad": 0.0,
        "snapshot_right_pad": 0.0,
        "snapshot_crop_left": 0.0,
        "snapshot_crop_right": 0.0,
        "snapshot_left_pad_frac": 0.0,
        "snapshot_right_pad_frac": 0.0,
        "snapshot_signal_real_frac": float(waveform_mask.mean()) if waveform_mask.size else 1.0,
        "snapshot_pre_real_frac": 1.0,
        "snapshot_post_real_frac": 1.0,
        # In Case A this field retains the source/aLIGO SNR semantics rather than
        # a physical ET SNR.
        "snapshot_snr_target": float(spec["target_snr"]),
        "snapshot_snr_before": float(raw_clean_snr_et),
        "snapshot_snr_after": float(clean_snr_scaled_et),
        "snapshot_snr_scale_factor": 1.0,
        "noise_copied": 0.0,
        "snapshot_snr_scaling": "source-clean-fixed",
        "noise_source": "generated_et_b_source_rms_scaled",
        "signal_source": "copied_source_h5",
        "snr_target_full": float(spec["target_snr"]),
        "snr_achieved_full": float(spec["target_snr"]),
        "snr_achieved_snapshot": float(spec["target_snr"]),
        "snr_target_error_fraction": 0.0,
        "signal_scale_factor": 1.0,
        "reference_distance_mpc": float(spec.get("distance", 410.0)),
        "effective_distance_mpc": float(spec.get("distance", 410.0)),
        "measurement_closure_max_abs": float(measurement_closure_max_abs),
        "measurement_is_full_crop": 0.0,
        "et_noise_swap_scale": float(noise_scale),
        "source_noise_rms": float(source_rms),
        "et_noise_raw_rms": float(raw_rms),
        "et_noise_scaled_rms": float(scaled_rms),
        "et_noise_rms_match_relerr": float(rms_match_relerr),
        "et_noise_swap_clean_snr": float(clean_snr_scaled_et),
        "et_noise_swap_raw_clean_snr": float(raw_clean_snr_et),
        "noise_scale_mode": "source-rms",
    }
    snapshot_info.update(amplitude_diagnostics(signal_np, noise_np, noisy_clean))

    res = {
        "signal": TimeSeries(np.asarray(signal_np, dtype=np.float64), delta_t=dt),
        "noise": TimeSeries(np.asarray(noise_np, dtype=np.float64), delta_t=dt),
        "noisy_signal": TimeSeries(np.asarray(noisy_clean, dtype=np.float64), delta_t=dt),
        "times": times_abs.astype(np.float64),
        "snr": float(spec["target_snr"]),
        "detector": "ET-B-noise-swap",
        "epoch": 0.0,
        "waveform_f_lower": float(f_lower_requested),
        "analysis_f_lower": float(f_lower_requested),
        "approximant": str(
            spec.get(
                "source_approximant",
                spec.get("approximant", getattr(args, "approximant", "SEOBNRv4")),
            )
        ),
        "raw_snr": float(spec["target_snr"]),
        "achieved_snr": float(spec["target_snr"]),
        "psd": scaled_psd,
        "psd_model_kind": "%s source-RMS scaled" % str(et_cfg.label),
        "psd_source": "file_scaled_source_rms",
        "detector_mode": "et_noise_swap",
        "et_case": "A",
        "et_experiment": "controlled_noise_colour_transfer_source_rms_matched",
        "snr_semantics": "source_aligo_reference_snr",
        "et_psd_file": resolve_path(et_cfg.psd_file),
        "et_psd_input": str(et_cfg.psd_input),
    }

    arrays = {
        "signal_np": signal_np,
        "noise_np": noise_np,
        "noisy_clean": noisy_clean,
        "times_abs": times_abs.astype(np.float64),
        "time_rel": time_rel.astype(np.float64),
        "waveform_mask": waveform_mask,
        "snapshot_info": snapshot_info,
        "psd": scaled_psd,
    }
    return res, arrays, float(f_lower_requested)


def prepare_waveform_arrays_for_spec(
    spec: Dict[str, Any],
    args: argparse.Namespace,
    waveform_seed: int,
    noise_seed: int,
) -> Tuple[Dict[str, Any], Dict[str, Any], float]:
    detector_mode = str(getattr(args, "detector_mode", "ligo")).lower()
    if detector_mode == "et_noise_swap":
        return prepare_et_noise_swap_arrays_for_spec(spec, args, waveform_seed, noise_seed)
    if detector_mode == "et":
        return prepare_et_waveform_arrays_for_spec(spec, args, waveform_seed, noise_seed)
    return prepare_ligo_waveform_arrays_for_spec(spec, args, waveform_seed, noise_seed)




# -----------------------------------------------------------------------------
# Dataset storage
# -----------------------------------------------------------------------------

def build_empty_store() -> Dict[str, Any]:
    numeric_keys = [
        "pair_id",
        "orig_idx",
        "source_idx",
        "source_orig_idx",
        "source_config_id",
        "sweep_group_id",
        "noise_realisation",
        "snr_level_index",
        "waveform_seed",
        "noise_seed",
        "mass1",
        "mass2",
        "snr",
        "spin1z",
        "spin2z",
        "label_m1",
        "label_m2",
        "label_s1",
        "label_s2",
        "q",
        "chirp_mass",
        "epoch",
        "psd_len",
        "psd_df",
        "psd_f_lower",
        "f_lower_requested",
        "f_lower_used",
        "analysis_f_lower",
        "waveform_f_lower_used",
        "f_lower_was_lowered",
        "f_lower_attempts",
        "raw_pre_avail_s",
        "raw_post_avail_s",
        "raw_n_samples",
        "raw_peak_idx",
        "raw_pre_support_ok",
        "raw_post_support_ok",
        "raw_support_ok",
        "snapshot_enabled",
        "snapshot_n_samples",
        "snapshot_left_s",
        "snapshot_right_s",
        "snapshot_peak_idx",
        "snapshot_start_idx_raw",
        "snapshot_stop_idx_raw_exclusive",
        "snapshot_src_start_idx_raw",
        "snapshot_src_stop_idx_raw_exclusive",
        "snapshot_left_pad",
        "snapshot_right_pad",
        "snapshot_crop_left",
        "snapshot_crop_right",
        "snapshot_left_pad_frac",
        "snapshot_right_pad_frac",
        "snapshot_signal_real_frac",
        "snapshot_pre_real_frac",
        "snapshot_post_real_frac",
        "snapshot_snr_target",
        "snapshot_snr_before",
        "snapshot_snr_after",
        "snapshot_snr_scale_factor",
        "noise_copied",
        "snr_target_full",
        "snr_achieved_full",
        "snr_achieved_snapshot",
        "snr_target_error_fraction",
        "snr_ref_et_full",
        "snr_ref_aligo_full",
        "snr_et_to_aligo_ratio_full",
        "snr_aligo_equivalent_full",
        "snr_aligo_equivalent_snapshot",
        "snr_et_to_aligo_ratio_snapshot",
        "aligo_equivalent_f_lower_used",
        "signal_scale_factor",
        "reference_distance_mpc",
        "effective_distance_mpc",
        "clean_rms_before_scaling_full",
        "clean_rms_after_scaling_full",
        "full_noise_rms_before_crop",
        "full_measurement_rms_before_crop",
        "full_measurement_closure_max_abs",
        "post_peak_samples_before_pad",
        "post_peak_zero_pad_samples",
        "post_peak_samples_after_pad",
        "measurement_closure_max_abs",
        "measurement_is_full_crop",
        "et_noise_swap_scale",
        "source_noise_rms",
        "et_noise_raw_rms",
        "et_noise_scaled_rms",
        "et_noise_rms_match_relerr",
        "et_noise_swap_clean_snr",
        "et_noise_swap_raw_clean_snr",
        "clean_rms",
        "noise_rms",
        "measurement_rms",
        "clean_peak_abs",
        "noise_peak_abs",
        "clean_to_noise_rms_ratio",
        "clean_peak_to_noise_rms_ratio",
        "glitch_enabled",
        "glitch_count",
        "glitch_type_id",
        "glitch_t0",
        "glitch_f0",
        "glitch_Q",
        "glitch_sigma_t",
        "glitch_phase",
        "glitch_scale",
        "glitch_snr_target",
        "glitch_snr_achieved",
        "glitch_chirp_rate",
        "glitch_union_t_start",
        "glitch_union_t_end",
        "glitch_union_duration",
        "glitch_window_npts",
        "glitch_overlaps_merger_window",
        "min_abs_t0_to_merger",
        "f0_strongest",
        "f0_nearest_merger",
        "strongest_t0",
        "nearest_t0",
        "max_glitch_snr",
        "sum_glitch_snr",
        "mean_glitch_snr",
        "max_sigma_t",
        "sum_sigma_t",
        "mean_sigma_t",
        "Q_strongest",
        "chirp_rate_strongest",
        "f_peak",
        "f_median",
        "f_mean",
        "f_std",
        "f_iqr",
        "bandwidth",
        "f_05",
        "f_95",
        "signal_concentration",
        "peak_prominence",
        "freq_asymmetry",
    ]
    string_keys = [
        "type_combo",
        "type_combo_unique",
        "f_lower_tried",
        "raw_pre_tried",
        "raw_post_tried",
        "raw_len_tried",
        "approximant",
        "snapshot_snr_scaling",
        "noise_source",
        "signal_source",
        "noise_scale_mode",
    ]
    return {
        "signal": [],
        "noise": [],
        "noisy": [],
        "glitch": [],
        "glitch_mask": [],
        "waveform_mask": [],
        "times": [],
        "glitch_meta_json": [],
        "meta_num": {k: [] for k in numeric_keys},
        "meta_str": {k: [] for k in string_keys},
        "detectors": [],
        "full_psd": [],
    }




def append_record(
    store: Dict[str, Any],
    *,
    signal_np: np.ndarray,
    noise_np: np.ndarray,
    noisy_np: np.ndarray,
    glitch_np: np.ndarray,
    glitch_mask: np.ndarray,
    times_abs: np.ndarray,
    glitch_meta_list: Sequence[Dict[str, Any]],
    summary: Dict[str, Any],
    spec: Dict[str, Any],
    res: Dict[str, Any],
    detector: str,
    f_lower: float,
    sampling_rate: int,
    save_psd: bool,
    pair_id: int,
    orig_idx: int,
    waveform_mask: Optional[np.ndarray] = None,
    snapshot_info: Optional[Dict[str, Any]] = None,
) -> None:
    signal_np = np.asarray(signal_np, dtype=np.float32)
    noise_np = np.asarray(noise_np, dtype=np.float32)
    noisy_np = np.asarray(noisy_np, dtype=np.float32)
    glitch_np = np.asarray(glitch_np, dtype=np.float32)
    glitch_mask = np.asarray(glitch_mask, dtype=np.uint8)
    if waveform_mask is None:
        waveform_mask = np.ones(signal_np.size, dtype=np.uint8)
    waveform_mask = np.asarray(waveform_mask, dtype=np.uint8).reshape(-1)
    if waveform_mask.size != signal_np.size:
        raise ValueError("waveform_mask length mismatch: %d vs %d" % (waveform_mask.size, signal_np.size))
    if snapshot_info is None:
        snapshot_info = {}
    times_abs = np.asarray(times_abs, dtype=np.float64)

    N = int(signal_np.size)
    delta_t = 1.0 / float(sampling_rate)
    pk = int(np.argmax(np.abs(signal_np))) if N > 0 else 0
    t_merger = float(times_abs[pk]) if N > 0 else float(times_abs[0])
    times_rel = times_abs - t_merger

    m1_hi = float(max(spec["mass1"], spec["mass2"]))
    m2_lo = float(min(spec["mass1"], spec["mass2"]))
    q = float(m1_hi / m2_lo)
    total_mass = float(m1_hi + m2_lo)
    eta = float((m1_hi * m2_lo) / (total_mass * total_mass))
    chirp_mass = float((eta ** (3.0 / 5.0)) * total_mass)

    store["signal"].append(signal_np)
    store["noise"].append(noise_np)
    store["noisy"].append(noisy_np)
    store["glitch"].append(glitch_np)
    store["glitch_mask"].append(glitch_mask)
    store["waveform_mask"].append(waveform_mask)
    store["times"].append(times_rel)
    store["glitch_meta_json"].append(json.dumps(list(glitch_meta_list)))

    meta_num = store["meta_num"]
    meta_str = store["meta_str"]

    identifiers = {
        "pair_id": float(pair_id),
        "orig_idx": float(orig_idx),
        "source_idx": float(spec.get("source_idx", -1)),
        "source_orig_idx": float(spec.get("source_orig_idx", -1)),
        "source_config_id": float(spec.get("source_config_id", pair_id)),
        "sweep_group_id": float(spec.get("sweep_group_id", pair_id)),
        "noise_realisation": float(spec.get("noise_realisation", 0)),
        "snr_level_index": float(spec.get("snr_level_index", 0)),
        "waveform_seed": float(spec.get("waveform_seed", -1)),
        "noise_seed": float(spec.get("noise_seed", -1)),
    }
    for key, value in identifiers.items():
        meta_num[key].append(float(value))

    meta_num["mass1"].append(m1_hi)
    meta_num["mass2"].append(m2_lo)
    meta_num["snr"].append(float(spec["target_snr"]))
    meta_num["spin1z"].append(float(spec["spin1z"]))
    meta_num["spin2z"].append(float(spec["spin2z"]))
    meta_num["label_m1"].append(float(spec.get("label_m1", spec["mass1"])))
    meta_num["label_m2"].append(float(spec.get("label_m2", spec["mass2"])))
    meta_num["label_s1"].append(float(spec.get("label_s1", spec["spin1z"])))
    meta_num["label_s2"].append(float(spec.get("label_s2", spec["spin2z"])))
    meta_num["q"].append(q)
    meta_num["chirp_mass"].append(chirp_mass)
    meta_num["epoch"].append(float(res["epoch"]))
    df = 1.0 / (N * delta_t)
    meta_num["psd_len"].append(float(N // 2 + 1))
    meta_num["psd_df"].append(float(df))
    meta_num["psd_f_lower"].append(float(f_lower))

    snapshot_numeric_keys = [
        "f_lower_requested",
        "f_lower_used",
        "analysis_f_lower",
        "waveform_f_lower_used",
        "f_lower_was_lowered",
        "f_lower_attempts",
        "raw_pre_avail_s",
        "raw_post_avail_s",
        "raw_n_samples",
        "raw_peak_idx",
        "raw_pre_support_ok",
        "raw_post_support_ok",
        "raw_support_ok",
        "snapshot_enabled",
        "snapshot_n_samples",
        "snapshot_left_s",
        "snapshot_right_s",
        "snapshot_peak_idx",
        "snapshot_start_idx_raw",
        "snapshot_stop_idx_raw_exclusive",
        "snapshot_src_start_idx_raw",
        "snapshot_src_stop_idx_raw_exclusive",
        "snapshot_left_pad",
        "snapshot_right_pad",
        "snapshot_crop_left",
        "snapshot_crop_right",
        "snapshot_left_pad_frac",
        "snapshot_right_pad_frac",
        "snapshot_signal_real_frac",
        "snapshot_pre_real_frac",
        "snapshot_post_real_frac",
        "snapshot_snr_target",
        "snapshot_snr_before",
        "snapshot_snr_after",
        "snapshot_snr_scale_factor",
        "noise_copied",
        "snr_target_full",
        "snr_achieved_full",
        "snr_achieved_snapshot",
        "snr_target_error_fraction",
        "snr_ref_et_full",
        "snr_ref_aligo_full",
        "snr_et_to_aligo_ratio_full",
        "snr_aligo_equivalent_full",
        "snr_aligo_equivalent_snapshot",
        "snr_et_to_aligo_ratio_snapshot",
        "aligo_equivalent_f_lower_used",
        "signal_scale_factor",
        "reference_distance_mpc",
        "effective_distance_mpc",
        "clean_rms_before_scaling_full",
        "clean_rms_after_scaling_full",
        "full_noise_rms_before_crop",
        "full_measurement_rms_before_crop",
        "full_measurement_closure_max_abs",
        "post_peak_samples_before_pad",
        "post_peak_zero_pad_samples",
        "post_peak_samples_after_pad",
        "measurement_closure_max_abs",
        "measurement_is_full_crop",
        "et_noise_swap_scale",
        "source_noise_rms",
        "et_noise_raw_rms",
        "et_noise_scaled_rms",
        "et_noise_rms_match_relerr",
        "et_noise_swap_clean_snr",
        "et_noise_swap_raw_clean_snr",
        "clean_rms",
        "noise_rms",
        "measurement_rms",
        "clean_peak_abs",
        "noise_peak_abs",
        "clean_to_noise_rms_ratio",
        "clean_peak_to_noise_rms_ratio",
    ]
    for key in snapshot_numeric_keys:
        meta_num[key].append(float(snapshot_info.get(key, float("nan"))))

    glitch_numeric_keys = [
        "glitch_enabled", "glitch_count", "glitch_type_id", "glitch_t0",
        "glitch_f0", "glitch_Q", "glitch_sigma_t", "glitch_phase",
        "glitch_scale", "glitch_snr_target", "glitch_snr_achieved",
        "glitch_chirp_rate", "glitch_union_t_start", "glitch_union_t_end",
        "glitch_union_duration", "glitch_window_npts",
        "glitch_overlaps_merger_window", "min_abs_t0_to_merger",
        "f0_strongest", "f0_nearest_merger", "strongest_t0", "nearest_t0",
        "max_glitch_snr", "sum_glitch_snr", "mean_glitch_snr",
        "max_sigma_t", "sum_sigma_t", "mean_sigma_t", "Q_strongest",
        "chirp_rate_strongest",
    ]
    for key in glitch_numeric_keys:
        meta_num[key].append(float(summary[key]))

    meta_str["type_combo"].append(str(summary["type_combo"]))
    meta_str["type_combo_unique"].append(str(summary["type_combo_unique"]))
    for key in ["f_lower_tried", "raw_pre_tried", "raw_post_tried", "raw_len_tried"]:
        meta_str[key].append(str(snapshot_info.get(key, "")))
    meta_str["approximant"].append(str(res.get("approximant", spec.get("approximant", "SEOBNRv4"))))
    meta_str["snapshot_snr_scaling"].append(str(snapshot_info.get("snapshot_snr_scaling", "raw")))
    meta_str["noise_source"].append(str(snapshot_info.get("noise_source", "generated")))
    meta_str["signal_source"].append(str(snapshot_info.get("signal_source", "generated")))
    meta_str["noise_scale_mode"].append(str(snapshot_info.get("noise_scale_mode", "")))

    try:
        feature_detector_mode = str(res.get("detector_mode", "ligo")).lower()
        if feature_detector_mode == "et":
            # Case B is trained directly in the physical ET domain, so the
            # conditioning feature uses the exact ET PSD stored for the record
            # and includes the ET analysis band.
            _, features = extract_freq_features_with_pycbc(
                waveform=noisy_np,
                sample_rate=sampling_rate,
                low_freq_cutoff=f_lower,
                fmin=max(float(f_lower), 0.0),
                fmax=min(512.0, 0.5 * float(sampling_rate)),
                psd_override=res.get("psd", None),
            )
        else:
            # Retain the original aLIGO feature definition for aLIGO data and
            # Case A. Case A is evaluated by the existing aLIGO-trained model,
            # so changing the f_median definition would add a second domain
            # shift beyond the intended noise-colour transfer.
            _, features = extract_freq_features_with_pycbc(
                waveform=noisy_np,
                sample_rate=sampling_rate,
                psd_name="aLIGOZeroDetHighPower",
                low_freq_cutoff=f_lower,
                fmin=max(20.0, float(f_lower)),
                fmax=min(512.0, 0.5 * float(sampling_rate)),
            )
    except Exception:
        features = {
            "f_peak": np.nan, "f_median": np.nan, "f_mean": np.nan,
            "f_std": np.nan, "f_iqr": np.nan, "bandwidth": np.nan,
            "f_05": np.nan, "f_95": np.nan, "signal_concentration": np.nan,
            "peak_prominence": np.nan, "freq_asymmetry": np.nan,
        }

    for key in [
        "f_peak", "f_median", "f_mean", "f_std", "f_iqr", "bandwidth",
        "f_05", "f_95", "signal_concentration", "peak_prominence",
        "freq_asymmetry",
    ]:
        meta_num[key].append(float(features[key]))

    store["detectors"].append(str(detector))
    if save_psd:
        psd_obj = res.get("psd", None)
        detector_mode = str(res.get("detector_mode", "ligo")).lower()
        expected = N // 2 + 1
        if psd_obj is None:
            if detector_mode in ("et", "et_noise_swap"):
                raise RuntimeError("ET record is missing the PSD used for generation/whitening")
            psd_vec = aLIGOZeroDetHighPower(expected, df, f_lower).numpy().astype(np.float64)
        else:
            psd_vec = np.asarray(psd_obj.numpy(), dtype=np.float64).reshape(-1)
            if psd_vec.size != expected:
                if detector_mode in ("et", "et_noise_swap"):
                    raise RuntimeError(
                        "ET PSD length mismatch: saved=%d expected=%d" % (psd_vec.size, expected)
                    )
                psd_vec = aLIGOZeroDetHighPower(expected, df, f_lower).numpy().astype(np.float64)
        store["full_psd"].append(psd_vec)



def to_vlen_object(arr_list: Sequence[np.ndarray], dtype) -> np.ndarray:
    obj = np.empty(len(arr_list), dtype=object)
    for i, arr in enumerate(arr_list):
        a = np.asarray(arr, dtype=dtype)
        if a.ndim == 0:
            a = a.reshape(1)
        elif a.ndim > 1:
            a = a.reshape(-1)
        obj[i] = a
    return obj


def _write_store_h5(
    output_path: str,
    store: Dict[str, Any],
    sampling_rate: int,
    attrs_extra: Optional[Dict[str, Any]] = None,
) -> None:
    """Write one complete in-memory store to HDF5 using the legacy layout."""
    ensure_dir(os.path.dirname(output_path))
    validate_store_consistency(store)

    sig_obj = to_vlen_object(store["signal"], np.float32)
    noise_obj = to_vlen_object(store["noise"], np.float32)
    noisy_obj = to_vlen_object(store["noisy"], np.float32)
    glitch_obj = to_vlen_object(store["glitch"], np.float32)
    mask_obj = to_vlen_object(store["glitch_mask"], np.uint8)
    waveform_mask_obj = to_vlen_object(store["waveform_mask"], np.uint8)
    times_obj = to_vlen_object(store["times"], np.float64)
    lengths = np.asarray([len(x) for x in store["signal"]], dtype=np.int32)

    vlen_f32 = h5py.vlen_dtype(np.dtype("float32"))
    vlen_f64 = h5py.vlen_dtype(np.dtype("float64"))
    vlen_u8 = h5py.vlen_dtype(np.dtype("uint8"))
    vlen_str = h5py.string_dtype(encoding="utf-8")

    with h5py.File(output_path, "w") as f:
        f.create_dataset("signal", data=sig_obj, dtype=vlen_f32)
        f.create_dataset("noise", data=noise_obj, dtype=vlen_f32)
        f.create_dataset("noisy", data=noisy_obj, dtype=vlen_f32)
        f.create_dataset("glitch", data=glitch_obj, dtype=vlen_f32)
        f.create_dataset("glitch_mask", data=mask_obj, dtype=vlen_u8)
        f.create_dataset("waveform_mask", data=waveform_mask_obj, dtype=vlen_u8)
        f.create_dataset("times", data=times_obj, dtype=vlen_f64)
        f.create_dataset("lengths", data=lengths)

        f.create_dataset(
            "glitch_meta_json",
            data=np.asarray(store["glitch_meta_json"], dtype=object),
            dtype=vlen_str,
        )

        for k, arr in store["meta_num"].items():
            f.create_dataset(k, data=np.asarray(arr, dtype=np.float32))
        for k, arr in store["meta_str"].items():
            f.create_dataset(k, data=np.asarray(arr, dtype=object), dtype=vlen_str)

        f.create_dataset(
            "psd_detector",
            data=np.asarray(store["detectors"], dtype=object),
            dtype=vlen_str,
        )

        if len(store["full_psd"]) > 0:
            psd_obj = to_vlen_object(store["full_psd"], np.float64)
            f.create_dataset("psd", data=psd_obj, dtype=vlen_f64)
            f.create_dataset("psd_model", data=psd_obj, dtype=vlen_f64)

        f.attrs["padding"] = "none"
        f.attrs["sampling_rate"] = float(sampling_rate)
        f.attrs["delta_t"] = float(1.0 / float(sampling_rate))
        f.attrs["time_axis"] = "seconds-rel-peak"
        f.attrs["psd_saved"] = bool(len(store["full_psd"]) > 0)
        f.attrs["psd_model_kind"] = "aLIGOZeroDetHighPower"
        f.attrs["psd_source"] = "model"

        if attrs_extra is not None:
            for k, v in attrs_extra.items():
                f.attrs[k] = v
        f.flush()


def store_sample_count(store: Dict[str, Any]) -> int:
    return int(len(store.get("signal", [])))


def clear_large_psd_caches_after_checkpoint() -> None:
    """Bound long-run memory without changing any PSD construction semantics."""
    ET_PSD_CACHE.clear()
    PSD_CACHE.clear()


def validate_store_consistency(store: Dict[str, Any]) -> int:
    """Fail before committing if any per-sample field has drifted out of sync."""
    n = store_sample_count(store)
    for key in [
        "noise", "noisy", "glitch", "glitch_mask", "waveform_mask", "times",
        "glitch_meta_json", "detectors",
    ]:
        if len(store.get(key, [])) != n:
            raise RuntimeError(
                "Store consistency failure: %s has %d entries, expected %d"
                % (key, len(store.get(key, [])), n)
            )
    for group_name in ["meta_num", "meta_str"]:
        group = store.get(group_name, {})
        for key, arr in group.items():
            if len(arr) != n:
                raise RuntimeError(
                    "Store consistency failure: %s/%s has %d entries, expected %d"
                    % (group_name, key, len(arr), n)
                )
    n_psd = len(store.get("full_psd", []))
    if n_psd not in (0, n):
        raise RuntimeError(
            "Store consistency failure: full_psd has %d entries, expected 0 or %d"
            % (n_psd, n)
        )
    return n


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _sha256_file(path: Optional[str]) -> Optional[str]:
    if path is None or not os.path.isfile(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(1024 * 1024)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


# -----------------------------------------------------------------------------
# Checkpointing and resume support
# -----------------------------------------------------------------------------

def build_generation_signature(
    args: argparse.Namespace,
    output_kind: str,
    target: int,
    base_seed: int,
    count_probs: Tuple[float, float, float],
    save_psd: bool,
) -> Tuple[str, str]:
    """Hash scientific/run-defining settings while ignoring progress UI controls."""
    excluded = {
        "use_tqdm", "progress_every", "verbose", "checkpoint_every", "resume",
        "output_dir",
    }
    config = {
        k: _json_safe(v)
        for k, v in sorted(vars(args).items())
        if k not in excluded
    }
    config.update(
        {
            "checkpoint_schema_version": int(CHECKPOINT_SCHEMA_VERSION),
            "output_kind": str(output_kind),
            "target_samples": int(target),
            "branch_base_seed": int(base_seed),
            "branch_count_probs": [float(x) for x in count_probs],
            "branch_save_psd": bool(save_psd),
        }
    )
    if str(getattr(args, "detector_mode", "")).lower() in ("et", "et_noise_swap"):
        config["et_psd_sha256"] = _sha256_file(getattr(args, "et_psd_file", None))
    config_json = json.dumps(config, sort_keys=True, separators=(",", ":"), allow_nan=False)
    signature = hashlib.sha256(config_json.encode("utf-8")).hexdigest()
    return signature, config_json


def _atomic_write_json(path: str, payload: Dict[str, Any]) -> None:
    ensure_dir(os.path.dirname(path))
    tmp = path + ".tmp"
    with open(tmp, "w") as handle:
        json.dump(_json_safe(payload), handle, indent=2, sort_keys=True)
        handle.flush()
        try:
            os.fsync(handle.fileno())
        except OSError:
            pass
    os.replace(tmp, path)
    _fsync_directory(os.path.dirname(path))


def _fsync_file(path: str) -> None:
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _fsync_directory(path: str) -> None:
    if not path:
        return
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _checkpoint_output_path(args: argparse.Namespace, output_kind: str) -> str:
    if str(output_kind).startswith("train_"):
        name = str(args.train_output_name)
    elif str(output_kind) == "test_no_glitch":
        name = str(args.test_no_glitch_name)
    elif str(output_kind) == "test_with_glitch":
        name = str(args.test_with_glitch_name)
    else:
        raise ValueError("No final output filename mapping for branch %r" % output_kind)
    return os.path.join(args.output_dir, name)


def _checkpoint_dir_for(args: argparse.Namespace, output_kind: str) -> str:
    final_name = os.path.basename(_checkpoint_output_path(args, output_kind))
    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", final_name)
    return os.path.join(args.output_dir, ".checkpoints", "%s__%s" % (output_kind, safe_name))


def _validate_h5_sample_layout(path: str, expected_count: Optional[int] = None) -> int:
    with h5py.File(path, "r") as f:
        if "signal" not in f:
            raise RuntimeError("Checkpoint/final H5 is missing required dataset 'signal': %s" % path)
        n = int(f["signal"].shape[0])
        if expected_count is not None and n != int(expected_count):
            raise RuntimeError(
                "H5 sample-count mismatch for %s: found %d expected %d"
                % (path, n, int(expected_count))
            )
        for key, obj in f.items():
            if not isinstance(obj, h5py.Dataset):
                raise RuntimeError("Unexpected H5 group %r in %s" % (key, path))
            if obj.ndim < 1 or int(obj.shape[0]) != n:
                raise RuntimeError(
                    "H5 first-dimension mismatch in %s dataset %s: shape=%s expected first dim %d"
                    % (path, key, str(obj.shape), n)
                )
        return n


def _read_checkpoint_manifest(checkpoint_dir: str) -> Optional[Dict[str, Any]]:
    path = os.path.join(checkpoint_dir, "manifest.json")
    if not os.path.exists(path):
        return None
    with open(path, "r") as handle:
        return json.load(handle)


def _write_checkpoint_manifest(
    checkpoint_dir: str,
    *,
    signature: str,
    config_json: str,
    output_kind: str,
    target: int,
    completed: int,
) -> None:
    payload = {
        "checkpoint_schema_version": int(CHECKPOINT_SCHEMA_VERSION),
        "generation_signature": str(signature),
        "generation_config_json": str(config_json),
        "output_kind": str(output_kind),
        "target_samples": int(target),
        "completed_samples": int(completed),
    }
    _atomic_write_json(os.path.join(checkpoint_dir, "manifest.json"), payload)


def _validate_manifest_or_create(
    checkpoint_dir: str,
    *,
    signature: str,
    config_json: str,
    output_kind: str,
    target: int,
) -> None:
    ensure_dir(checkpoint_dir)
    manifest = _read_checkpoint_manifest(checkpoint_dir)
    if manifest is None:
        _write_checkpoint_manifest(
            checkpoint_dir,
            signature=signature,
            config_json=config_json,
            output_kind=output_kind,
            target=target,
            completed=0,
        )
        return
    if str(manifest.get("generation_signature", "")) != str(signature):
        raise RuntimeError(
            "Checkpoint configuration mismatch in %s. Refusing to mix scientific runs."
            % checkpoint_dir
        )
    if int(manifest.get("target_samples", -1)) != int(target):
        raise RuntimeError(
            "Checkpoint target mismatch in %s: found %s expected %d"
            % (checkpoint_dir, manifest.get("target_samples"), int(target))
        )
    if str(manifest.get("output_kind", "")) != str(output_kind):
        raise RuntimeError("Checkpoint branch mismatch in %s" % checkpoint_dir)


def _checkpoint_chunk_files(checkpoint_dir: str) -> List[str]:
    if not os.path.isdir(checkpoint_dir):
        return []
    out = []
    for name in os.listdir(checkpoint_dir):
        match = _CHECKPOINT_CHUNK_RE.match(name)
        if match:
            out.append(os.path.join(checkpoint_dir, name))
    out.sort(key=lambda path: int(_CHECKPOINT_CHUNK_RE.match(os.path.basename(path)).group(1)))
    return out


def scan_checkpoint_chunks(
    checkpoint_dir: str,
    *,
    signature: str,
    output_kind: str,
    target: int,
) -> Dict[str, Any]:
    completed = 0
    replacement_draws = 0
    rejected_total = 0
    rejection_reasons: Dict[str, int] = {}
    retry_rng_state = None
    files = _checkpoint_chunk_files(checkpoint_dir)

    for path in files:
        name = os.path.basename(path)
        match = _CHECKPOINT_CHUNK_RE.match(name)
        start = int(match.group(1))
        stop_inclusive = int(match.group(2))
        expected_n = stop_inclusive - start + 1
        if start != completed:
            raise RuntimeError(
                "Non-contiguous checkpoint sequence in %s: next chunk starts at %d, expected %d"
                % (checkpoint_dir, start, completed)
            )
        n = _validate_h5_sample_layout(path, expected_count=expected_n)
        with h5py.File(path, "r") as f:
            if str(f.attrs.get("generation_signature", "")) != str(signature):
                raise RuntimeError("Checkpoint signature mismatch: %s" % path)
            if str(f.attrs.get("checkpoint_output_kind", "")) != str(output_kind):
                raise RuntimeError("Checkpoint branch mismatch: %s" % path)
            if int(f.attrs.get("checkpoint_target", -1)) != int(target):
                raise RuntimeError("Checkpoint target mismatch: %s" % path)
            if int(f.attrs.get("checkpoint_start", -1)) != int(start):
                raise RuntimeError("Checkpoint start metadata mismatch: %s" % path)
            if int(f.attrs.get("checkpoint_stop_exclusive", -1)) != int(start + n):
                raise RuntimeError("Checkpoint stop metadata mismatch: %s" % path)
            replacement_draws = int(f.attrs.get("replacement_draws", 0))
            rejected_total = int(f.attrs.get("rejected_total", 0))
            reasons_json = str(f.attrs.get("rejection_reasons_json", "{}"))
            rejection_reasons = {str(k): int(v) for k, v in json.loads(reasons_json).items()}
            retry_state_json = str(f.attrs.get("retry_rng_state_json", ""))
            retry_rng_state = json.loads(retry_state_json) if retry_state_json else None
        completed += n
        if completed > int(target):
            raise RuntimeError("Checkpoint sample count exceeds target in %s" % checkpoint_dir)

    return {
        "completed": int(completed),
        "replacement_draws": int(replacement_draws),
        "rejected_total": int(rejected_total),
        "rejection_reasons": rejection_reasons,
        "retry_rng_state": retry_rng_state,
        "files": files,
    }


def write_checkpoint_chunk(
    checkpoint_dir: str,
    *,
    store: Dict[str, Any],
    start: int,
    target: int,
    sampling_rate: int,
    signature: str,
    config_json: str,
    output_kind: str,
    retry_rng_state: Dict[str, Any],
    replacement_draws: int,
    rejected_total: int,
    rejection_reasons: Counter,
) -> str:
    n = validate_store_consistency(store)
    if n <= 0:
        raise ValueError("Refusing to write an empty checkpoint chunk")
    stop_exclusive = int(start) + int(n)
    if stop_exclusive > int(target):
        raise RuntimeError("Checkpoint chunk would exceed target")

    final_name = "chunk_%09d_%09d.h5" % (int(start), int(stop_exclusive - 1))
    final_path = os.path.join(checkpoint_dir, final_name)
    temp_path = final_path + ".tmp"
    if os.path.exists(final_path):
        raise RuntimeError("Refusing to overwrite an existing committed checkpoint: %s" % final_path)
    if os.path.exists(temp_path):
        os.remove(temp_path)

    attrs = {
        "checkpoint_schema_version": int(CHECKPOINT_SCHEMA_VERSION),
        "generation_signature": str(signature),
        "generation_config_json": str(config_json),
        "checkpoint_output_kind": str(output_kind),
        "checkpoint_start": int(start),
        "checkpoint_stop_exclusive": int(stop_exclusive),
        "checkpoint_target": int(target),
        "replacement_draws": int(replacement_draws),
        "rejected_total": int(rejected_total),
        "rejection_reasons_json": json.dumps(dict(rejection_reasons), sort_keys=True),
        "retry_rng_state_json": json.dumps(_json_safe(retry_rng_state), sort_keys=True),
    }
    _write_store_h5(temp_path, store, sampling_rate=sampling_rate, attrs_extra=attrs)
    _validate_h5_sample_layout(temp_path, expected_count=n)
    _fsync_file(temp_path)
    os.replace(temp_path, final_path)
    _fsync_directory(checkpoint_dir)
    return final_path


def _existing_final_status(
    output_path: str,
    *,
    signature: str,
    output_kind: str,
    target: int,
) -> Optional[int]:
    if not os.path.exists(output_path):
        return None
    n = _validate_h5_sample_layout(output_path)
    with h5py.File(output_path, "r") as f:
        sig_found = str(f.attrs.get("generation_signature", ""))
        kind_found = str(f.attrs.get("checkpoint_output_kind", ""))
        target_found = int(f.attrs.get("checkpoint_target", -1))
        complete_found = bool(f.attrs.get("checkpoint_complete", False))
    if sig_found != str(signature):
        raise RuntimeError(
            "Existing final dataset has a different or missing generation signature: %s. "
            "Refusing to overwrite or append."
            % output_path
        )
    if kind_found != str(output_kind) or target_found != int(target):
        raise RuntimeError("Existing final dataset metadata does not match this branch: %s" % output_path)
    if n != int(target) or not complete_found:
        raise RuntimeError("Existing final dataset is not a complete matching run: %s" % output_path)
    return n


def _copy_dataset_slice(dst: h5py.Dataset, start: int, src: h5py.Dataset) -> None:
    n = int(src.shape[0])
    try:
        dst[start:start + n] = src[:]
    except (TypeError, ValueError):
        for j in range(n):
            dst[start + j] = src[j]


def merge_checkpoint_chunks_to_final(
    output_path: str,
    *,
    checkpoint_dir: str,
    signature: str,
    config_json: str,
    output_kind: str,
    target: int,
    sampling_rate: int,
    attrs_extra: Optional[Dict[str, Any]] = None,
) -> None:
    status = _existing_final_status(
        output_path,
        signature=signature,
        output_kind=output_kind,
        target=target,
    )
    if status is not None:
        log("[resume] %s already complete: %d/%d" % (output_kind, status, target))
        return

    scan = scan_checkpoint_chunks(
        checkpoint_dir,
        signature=signature,
        output_kind=output_kind,
        target=target,
    )
    if int(scan["completed"]) != int(target):
        raise RuntimeError(
            "Cannot finalize %s: committed checkpoints contain %d/%d samples"
            % (output_kind, int(scan["completed"]), int(target))
        )
    files = list(scan["files"])
    if not files:
        raise RuntimeError("Cannot finalize without checkpoint chunks")

    ensure_dir(os.path.dirname(output_path))
    temp_path = output_path + ".tmp-checkpoint-merge"
    if os.path.exists(temp_path):
        os.remove(temp_path)

    with h5py.File(files[0], "r") as first, h5py.File(temp_path, "w") as out:
        dataset_names = list(first.keys())
        for name in dataset_names:
            src = first[name]
            shape = (int(target),) + tuple(src.shape[1:])
            out.create_dataset(name, shape=shape, dtype=src.dtype)

        offset = 0
        for chunk_path in files:
            with h5py.File(chunk_path, "r") as chunk:
                names = list(chunk.keys())
                if names != dataset_names:
                    if set(names) != set(dataset_names):
                        raise RuntimeError("Checkpoint dataset schema mismatch: %s" % chunk_path)
                n = int(chunk["signal"].shape[0])
                for name in dataset_names:
                    _copy_dataset_slice(out[name], offset, chunk[name])
                offset += n

        if offset != int(target):
            raise RuntimeError("Final merge copied %d samples, expected %d" % (offset, int(target)))

        for key, value in first.attrs.items():
            if not str(key).startswith("checkpoint_") and str(key) not in {
                "generation_signature", "generation_config_json", "retry_rng_state_json",
                "replacement_draws", "rejected_total", "rejection_reasons_json",
            }:
                out.attrs[key] = value

        out.attrs["sampling_rate"] = float(sampling_rate)
        out.attrs["delta_t"] = float(1.0 / float(sampling_rate))
        out.attrs["generation_signature"] = str(signature)
        out.attrs["generation_config_json"] = str(config_json)
        out.attrs["checkpoint_schema_version"] = int(CHECKPOINT_SCHEMA_VERSION)
        out.attrs["checkpoint_output_kind"] = str(output_kind)
        out.attrs["checkpoint_target"] = int(target)
        out.attrs["checkpoint_complete"] = True
        out.attrs["checkpointing_used"] = True
        out.attrs["replacement_draws"] = int(scan["replacement_draws"])
        out.attrs["rejected_total"] = int(scan["rejected_total"])
        out.attrs["rejection_reasons_json"] = json.dumps(
            dict(scan["rejection_reasons"]), sort_keys=True
        )
        if scan["retry_rng_state"] is not None:
            out.attrs["retry_rng_state_json"] = json.dumps(
                _json_safe(scan["retry_rng_state"]), sort_keys=True
            )
        if attrs_extra is not None:
            for key, value in attrs_extra.items():
                out.attrs[key] = value
        out.flush()

    _validate_h5_sample_layout(temp_path, expected_count=target)
    _fsync_file(temp_path)
    os.replace(temp_path, output_path)
    _fsync_directory(os.path.dirname(output_path))
    log("[write] committed final dataset %s (%d samples)" % (output_path, int(target)))

    # The final dataset is now the durable copy, so remove duplicate checkpoint chunks.
    try:
        shutil.rmtree(checkpoint_dir)
        parent = os.path.dirname(checkpoint_dir)
        if os.path.isdir(parent) and not os.listdir(parent):
            os.rmdir(parent)
    except OSError as exc:
        log("[warn] final dataset is safe, but checkpoint cleanup failed: %s" % str(exc))


def _summary_store_from_h5_files(paths: Sequence[str]) -> Dict[str, Any]:
    """Load only small metadata needed by existing run-summary helpers."""
    template = build_empty_store()
    out = {
        "signal": [],
        "meta_num": {k: [] for k in template["meta_num"].keys()},
        "_checkpointed": True,
    }
    for path in paths:
        with h5py.File(path, "r") as f:
            lengths = np.asarray(f["lengths"][:], dtype=np.int64).reshape(-1)
            out["signal"].extend([range(int(max(0, x))) for x in lengths])
            for key in out["meta_num"].keys():
                if key in f:
                    vals = np.asarray(f[key][:], dtype=np.float64).reshape(-1)
                    out["meta_num"][key].extend(vals.tolist())
    return out


def _checkpoint_marker_store(
    *,
    summary_store: Dict[str, Any],
    checkpoint_dir: str,
    output_path: str,
    signature: str,
    config_json: str,
    output_kind: str,
    target: int,
) -> Dict[str, Any]:
    summary_store["_checkpointed"] = True
    summary_store["_checkpoint_dir"] = str(checkpoint_dir)
    summary_store["_expected_output_path"] = resolve_path(output_path)
    summary_store["_generation_signature"] = str(signature)
    summary_store["_generation_config_json"] = str(config_json)
    summary_store["_output_kind"] = str(output_kind)
    summary_store["_target"] = int(target)
    return summary_store


def finalize_and_write(
    output_path: str,
    store: Dict[str, Any],
    sampling_rate: int,
    attrs_extra: Optional[Dict[str, Any]] = None,
) -> None:
    """Finalize either a legacy in-memory store or a checkpointed branch."""
    if bool(store.get("_checkpointed", False)):
        expected = resolve_path(store["_expected_output_path"])
        actual = resolve_path(output_path)
        if expected != actual:
            raise RuntimeError(
                "Checkpoint final-path mismatch: generated for %s but asked to write %s"
                % (expected, actual)
            )
        if bool(store.get("_final_already_complete", False)):
            status = _existing_final_status(
                actual,
                signature=str(store["_generation_signature"]),
                output_kind=str(store["_output_kind"]),
                target=int(store["_target"]),
            )
            log("[resume] %s final dataset already complete: %d/%d" % (
                str(store["_output_kind"]), int(status), int(store["_target"])
            ))
            return
        merge_checkpoint_chunks_to_final(
            actual,
            checkpoint_dir=str(store["_checkpoint_dir"]),
            signature=str(store["_generation_signature"]),
            config_json=str(store["_generation_config_json"]),
            output_kind=str(store["_output_kind"]),
            target=int(store["_target"]),
            sampling_rate=int(sampling_rate),
            attrs_extra=attrs_extra,
        )
        return

    _write_store_h5(
        output_path,
        store,
        sampling_rate=sampling_rate,
        attrs_extra=attrs_extra,
    )



# -----------------------------------------------------------------------------
# Glitch injection and branch generation
# -----------------------------------------------------------------------------

def inject_glitches_for_sample(
    base_noisy: np.ndarray,
    time_rel: np.ndarray,
    delta_t: float,
    f_lower: float,
    glitch_cfg: GlitchConfig,
    glitch_rng: np.random.Generator,
    count_probs: Tuple[float, float, float],
    psd_override: Optional[Any] = None,
) -> Tuple[np.ndarray, np.ndarray, List[Dict[str, Any]], Dict[str, Any]]:
    N = int(base_noisy.size)
    glitch_np = np.zeros(N, dtype=np.float32)
    meta_list: List[Dict[str, Any]] = []

    count = draw_glitch_count_from_probs(glitch_rng, count_probs[0], count_probs[1], count_probs[2])
    if count == 0:
        summary = summarize_glitch_meta(meta_list, glitch_cfg)
        mask = union_mask_from_meta(N, meta_list)
        summary["glitch_window_npts"] = float(mask.sum())
        summary["glitch_union_duration"] = float(mask.sum()) * float(delta_t)
        return np.asarray(base_noisy, dtype=np.float32), mask, meta_list, summary

    df = 1.0 / (N * delta_t)
    if psd_override is None:
        psd_for_glitch = aLIGOZeroDetHighPower(N // 2 + 1, df, f_lower)
    else:
        psd_for_glitch = psd_override

    placed: List[Tuple[float, float]] = []
    for _ in range(int(count)):
        gtype = resolve_glitch_type(glitch_rng, glitch_cfg)
        f0_draw = sample_param(
            glitch_rng,
            glitch_cfg.f0_mode,
            glitch_cfg.f0,
            glitch_cfg.f0_min,
            glitch_cfg.f0_max,
        )
        Q_draw = sample_param(
            glitch_rng,
            glitch_cfg.Q_mode,
            glitch_cfg.Q,
            glitch_cfg.Q_min,
            glitch_cfg.Q_max,
        )
        snr_draw = sample_param(
            glitch_rng,
            glitch_cfg.snr_mode,
            glitch_cfg.SNR_glitch,
            glitch_cfg.snr_min,
            glitch_cfg.snr_max,
            mean=glitch_cfg.snr_mean,
            std=glitch_cfg.snr_std,
        )
        chirp_draw = 0.0
        if gtype == "chirplet":
            chirp_draw = sample_param(
                glitch_rng,
                glitch_cfg.chirp_rate_mode,
                glitch_cfg.chirp_rate,
                glitch_cfg.chirp_rate_min,
                glitch_cfg.chirp_rate_max,
            )

        sigma_guess = compute_sigma_from_f0_Q(f0_draw, Q_draw)
        t0_draw = _pick_t0_nonoverlap(
            glitch_rng,
            time_rel,
            glitch_cfg,
            sigma_guess,
            placed,
            merger_time=0.0,
        )

        g_j, meta_j = build_glitch(
            glitch_rng,
            time_rel=time_rel,
            glitch_cfg=glitch_cfg,
            psd=psd_for_glitch,
            delta_t=delta_t,
            f_lower=f_lower,
            merger_time=0.0,
            t0_override=t0_draw,
            type_override=gtype,
            snr_override=snr_draw,
            f0_override=f0_draw,
            Q_override=Q_draw,
            chirp_rate_override=chirp_draw,
        )
        glitch_np += np.asarray(g_j, dtype=np.float32)
        placed.append((float(meta_j["t0"]), float(meta_j["sigma_t"])))
        meta_list.append(meta_j)

    noisy_glitch = np.asarray(base_noisy, dtype=np.float32) + glitch_np
    mask = union_mask_from_meta(N, meta_list)
    summary = summarize_glitch_meta(meta_list, glitch_cfg)
    summary["glitch_window_npts"] = float(mask.sum())
    summary["glitch_union_duration"] = float(mask.sum()) * float(delta_t)
    return noisy_glitch, mask, meta_list, summary



def generate_branch_data_for_specs(
    sample_specs: Sequence[Dict[str, Any]],
    glitch_cfg: GlitchConfig,
    count_probs: Tuple[float, float, float],
    output_kind: str,
    use_tqdm: bool,
    progress_every: int,
    save_psd: bool,
    base_seed: int,
    args: argparse.Namespace,
) -> Dict[str, Any]:
    """Generate one branch with crash-safe chunk checkpoints and deterministic resume."""
    target = int(len(sample_specs))
    checkpoint_every = int(getattr(args, "checkpoint_every", 0))
    resume_enabled = bool(getattr(args, "resume", True))

    random_retry_enabled = (
        str(getattr(args, "mode", "")).lower() == "random"
        and str(getattr(args, "detector_mode", "")).lower() == "et"
        and resolve_random_spec_probe_mode(args) == "none"
        and getattr(args, "snr_values", None) is None
    )
    max_retries_per_sample = int(getattr(args, "random_generation_retries", 100))
    retry_rng = np.random.default_rng(
        int(base_seed) + 912367 + sum(ord(ch) for ch in str(output_kind))
    )

    rejected_total = 0
    replacement_draws = 0
    rejection_reasons: Counter = Counter()
    t0 = time.perf_counter()
    i = 0
    store = build_empty_store()

    checkpoint_dir = None
    final_output_path = None
    signature = None
    config_json = None

    if checkpoint_every > 0:
        final_output_path = _checkpoint_output_path(args, output_kind)
        checkpoint_dir = _checkpoint_dir_for(args, output_kind)
        signature, config_json = build_generation_signature(
            args,
            output_kind=output_kind,
            target=target,
            base_seed=base_seed,
            count_probs=count_probs,
            save_psd=save_psd,
        )

        final_status = _existing_final_status(
            final_output_path,
            signature=signature,
            output_kind=output_kind,
            target=target,
        )
        if final_status is not None:
            if not resume_enabled:
                raise FileExistsError(
                    "Matching final dataset already exists and --no-resume was requested: %s"
                    % final_output_path
                )
            log("[resume] %s already complete: %d/%d" % (output_kind, final_status, target))
            summary_store = _summary_store_from_h5_files([final_output_path])
            marker = _checkpoint_marker_store(
                summary_store=summary_store,
                checkpoint_dir=checkpoint_dir,
                output_path=final_output_path,
                signature=signature,
                config_json=config_json,
                output_kind=output_kind,
                target=target,
            )
            marker["_final_already_complete"] = True
            return marker

        _validate_manifest_or_create(
            checkpoint_dir,
            signature=signature,
            config_json=config_json,
            output_kind=output_kind,
            target=target,
        )
        scan = scan_checkpoint_chunks(
            checkpoint_dir,
            signature=signature,
            output_kind=output_kind,
            target=target,
        )
        i = int(scan["completed"])
        if i > 0 and not resume_enabled:
            raise RuntimeError(
                "Checkpoint progress exists (%d/%d) but --no-resume was requested: %s"
                % (i, target, checkpoint_dir)
            )
        replacement_draws = int(scan["replacement_draws"])
        rejected_total = int(scan["rejected_total"])
        rejection_reasons = Counter(scan["rejection_reasons"])
        if scan["retry_rng_state"] is not None:
            retry_rng.bit_generator.state = scan["retry_rng_state"]

        if i > 0:
            log("[resume] found %d/%d completed %s samples" % (i, target, output_kind))
            if i < target:
                log("[resume] continuing %s from %d" % (output_kind, i))
            else:
                log("[resume] %s generation already complete in committed checkpoints" % output_kind)

    pbar = (
        tqdm(total=target, initial=i, desc=output_kind, dynamic_ncols=True)
        if bool(use_tqdm) and HAS_TQDM
        else None
    )

    try:
        while i < target:
            retries_this_slot = 0
            spec = dict(sample_specs[i])

            while True:
                m1 = float(spec["mass1"])
                m2 = float(spec["mass2"])
                s1 = float(spec["spin1z"])
                s2 = float(spec["spin2z"])
                if m1 < m2:
                    m1, m2, s1, s2 = m2, m1, s2, s1
                    spec["mass1"] = m1
                    spec["mass2"] = m2
                    spec["spin1z"] = s1
                    spec["spin2z"] = s2

                sampling_rate = int(spec.get("sampling_rate", 4096))
                seed_offset = int(
                    spec.get("seed_offset", i + replacement_draws * max(target, 1))
                )
                waveform_seed = int(base_seed + seed_offset)
                noise_seed = int(base_seed + 3000000 + seed_offset)
                spec["waveform_seed"] = waveform_seed
                spec["noise_seed"] = noise_seed

                try:
                    res, arrays, f_lower = prepare_waveform_arrays_for_spec(
                        spec,
                        args,
                        waveform_seed=waveform_seed,
                        noise_seed=noise_seed,
                    )
                except Exception as exc:
                    if not random_retry_enabled:
                        raise

                    rejected_total += 1
                    retries_this_slot += 1
                    reason = compact_exception_text(exc)
                    rejection_reasons[reason] += 1

                    if retries_this_slot > max_retries_per_sample:
                        raise RuntimeError(
                            "%s exceeded --random-generation-retries=%d at accepted sample %d/%d. "
                            "Last rejection: %s"
                            % (
                                output_kind,
                                max_retries_per_sample,
                                i,
                                target,
                                reason,
                            )
                        ) from exc

                    replacement_draws += 1
                    spec = draw_random_spec_from_rng(args, retry_rng)
                    spec["seed_offset"] = int(
                        i + replacement_draws * max(target, 1)
                    )

                    if pbar is not None:
                        pbar.set_postfix(
                            rejected=rejected_total,
                            replacements=replacement_draws,
                            last=reason[:60],
                        )
                    continue

                signal_np = arrays["signal_np"]
                noise_np = arrays["noise_np"]
                noisy_clean = arrays["noisy_clean"]
                times_abs = arrays["times_abs"]
                time_rel = arrays["time_rel"]
                waveform_mask = arrays["waveform_mask"]
                snapshot_info = arrays["snapshot_info"]

                glitch_rng = np.random.default_rng(int(base_seed + 1000000 + i))
                noisy_out, glitch_mask, glitch_meta_list, summary = inject_glitches_for_sample(
                    base_noisy=noisy_clean,
                    time_rel=time_rel,
                    delta_t=1.0 / float(sampling_rate),
                    f_lower=f_lower,
                    glitch_cfg=glitch_cfg,
                    glitch_rng=glitch_rng,
                    count_probs=count_probs,
                    psd_override=res.get("psd", arrays.get("psd", None)),
                )

                append_record(
                    store,
                    signal_np=signal_np,
                    noise_np=noise_np,
                    noisy_np=noisy_out,
                    glitch_np=np.asarray(noisy_out - noisy_clean, dtype=np.float32),
                    glitch_mask=glitch_mask,
                    times_abs=times_abs,
                    glitch_meta_list=glitch_meta_list,
                    summary=summary,
                    spec=spec,
                    res=res,
                    detector=str(spec.get("detector", "H1")),
                    f_lower=f_lower,
                    sampling_rate=sampling_rate,
                    save_psd=save_psd,
                    pair_id=int(spec.get("sweep_group_id", i)),
                    orig_idx=int(spec.get("source_idx", spec.get("source_config_id", i))),
                    waveform_mask=waveform_mask,
                    snapshot_info=snapshot_info,
                )
                break

            i += 1
            if pbar is not None:
                pbar.update(1)
                if rejected_total:
                    pbar.set_postfix(
                        rejected=rejected_total,
                        replacements=replacement_draws,
                    )
            elif progress_every > 0:
                if (i % int(progress_every) == 0) or (i == target):
                    print("%s %d/%d" % (output_kind, i, target))

            if checkpoint_every > 0 and (
                store_sample_count(store) >= checkpoint_every or i == target
            ):
                chunk_n = store_sample_count(store)
                chunk_start = i - chunk_n
                chunk_path = write_checkpoint_chunk(
                    checkpoint_dir,
                    store=store,
                    start=chunk_start,
                    target=target,
                    sampling_rate=sampling_rate,
                    signature=signature,
                    config_json=config_json,
                    output_kind=output_kind,
                    retry_rng_state=retry_rng.bit_generator.state,
                    replacement_draws=replacement_draws,
                    rejected_total=rejected_total,
                    rejection_reasons=rejection_reasons,
                )
                _write_checkpoint_manifest(
                    checkpoint_dir,
                    signature=signature,
                    config_json=config_json,
                    output_kind=output_kind,
                    target=target,
                    completed=i,
                )
                log(
                    "[checkpoint] %s committed %d/%d -> %s"
                    % (output_kind, i, target, os.path.basename(chunk_path))
                )
                store = build_empty_store()
                clear_large_psd_caches_after_checkpoint()

    finally:
        if pbar is not None:
            pbar.close()

    elapsed = time.perf_counter() - t0
    accepted_total = i if checkpoint_every > 0 else len(store["signal"])
    log(
        "[%s] generation summary: accepted=%d rejected_candidates=%d "
        "replacement_draws=%d elapsed=%.1fs"
        % (
            output_kind,
            accepted_total,
            rejected_total,
            replacement_draws,
            elapsed,
        )
    )
    if rejection_reasons:
        log("[%s] top rejection reasons:" % output_kind)
        for reason, count in rejection_reasons.most_common(5):
            log("  %6d  %s" % (count, reason))

    if checkpoint_every <= 0:
        return store

    scan = scan_checkpoint_chunks(
        checkpoint_dir,
        signature=signature,
        output_kind=output_kind,
        target=target,
    )
    if int(scan["completed"]) != target:
        raise RuntimeError(
            "%s ended with only %d/%d committed samples"
            % (output_kind, int(scan["completed"]), target)
        )
    summary_store = _summary_store_from_h5_files(scan["files"])
    return _checkpoint_marker_store(
        summary_store=summary_store,
        checkpoint_dir=checkpoint_dir,
        output_path=final_output_path,
        signature=signature,
        config_json=config_json,
        output_kind=output_kind,
        target=target,
    )



def generate_paired_test_data_for_specs(
    sample_specs: Sequence[Dict[str, Any]],
    glitch_cfg: GlitchConfig,
    count_probs_with_glitch: Tuple[float, float, float],
    use_tqdm: bool,
    progress_every: int,
    save_psd: bool,
    base_seed: int,
    args: argparse.Namespace,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    store_no = build_empty_store()
    store_yes = build_empty_store()
    iterator = maybe_tqdm(range(len(sample_specs)), total=len(sample_specs), desc="paired_test", use_tqdm=use_tqdm)

    for i in iterator:
        spec = dict(sample_specs[i])
        m1 = float(spec["mass1"])
        m2 = float(spec["mass2"])
        s1 = float(spec["spin1z"])
        s2 = float(spec["spin2z"])
        if m1 < m2:
            m1, m2, s1, s2 = m2, m1, s2, s1
            spec["mass1"] = m1
            spec["mass2"] = m2
            spec["spin1z"] = s1
            spec["spin2z"] = s2

        sampling_rate = int(spec.get("sampling_rate", 4096))
        seed_offset = int(spec.get("seed_offset", i))
        waveform_seed = int(base_seed + seed_offset)
        noise_seed = int(base_seed + 4000000 + seed_offset)
        spec["waveform_seed"] = waveform_seed
        spec["noise_seed"] = noise_seed

        res, arrays, f_lower = prepare_waveform_arrays_for_spec(
            spec,
            args,
            waveform_seed=waveform_seed,
            noise_seed=noise_seed,
        )
        signal_np = arrays["signal_np"]
        noise_np = arrays["noise_np"]
        noisy_clean = arrays["noisy_clean"]
        times_abs = arrays["times_abs"]
        time_rel = arrays["time_rel"]
        waveform_mask = arrays["waveform_mask"]
        snapshot_info = arrays["snapshot_info"]
        pair_id = int(spec.get("sweep_group_id", i))

        no_mask = np.zeros(signal_np.size, dtype=np.uint8)
        no_meta_list: List[Dict[str, Any]] = []
        no_summary = summarize_glitch_meta(no_meta_list, glitch_cfg)
        no_summary["glitch_window_npts"] = 0.0
        no_summary["glitch_union_duration"] = 0.0

        append_record(
            store_no,
            signal_np=signal_np,
            noise_np=noise_np,
            noisy_np=noisy_clean,
            glitch_np=np.zeros_like(signal_np, dtype=np.float32),
            glitch_mask=no_mask,
            times_abs=times_abs,
            glitch_meta_list=no_meta_list,
            summary=no_summary,
            spec=spec,
            res=res,
            detector=str(spec.get("detector", "H1")),
            f_lower=f_lower,
            sampling_rate=sampling_rate,
            save_psd=save_psd,
            pair_id=pair_id,
            orig_idx=int(spec.get("source_idx", spec.get("source_config_id", i))),
            waveform_mask=waveform_mask,
            snapshot_info=snapshot_info,
        )

        glitch_rng = np.random.default_rng(int(base_seed + 2000000 + i))
        noisy_yes, yes_mask, yes_meta_list, yes_summary = inject_glitches_for_sample(
            base_noisy=noisy_clean,
            time_rel=time_rel,
            delta_t=1.0 / float(sampling_rate),
            f_lower=f_lower,
            glitch_cfg=glitch_cfg,
            glitch_rng=glitch_rng,
            count_probs=count_probs_with_glitch,
            psd_override=res.get("psd", arrays.get("psd", None)),
        )

        append_record(
            store_yes,
            signal_np=signal_np,
            noise_np=noise_np,
            noisy_np=noisy_yes,
            glitch_np=np.asarray(noisy_yes - noisy_clean, dtype=np.float32),
            glitch_mask=yes_mask,
            times_abs=times_abs,
            glitch_meta_list=yes_meta_list,
            summary=yes_summary,
            spec=spec,
            res=res,
            detector=str(spec.get("detector", "H1")),
            f_lower=f_lower,
            sampling_rate=sampling_rate,
            save_psd=save_psd,
            pair_id=pair_id,
            orig_idx=int(spec.get("source_idx", spec.get("source_config_id", i))),
            waveform_mask=waveform_mask,
            snapshot_info=snapshot_info,
        )

        if (not HAS_TQDM or not use_tqdm) and progress_every > 0:
            if ((i + 1) % int(progress_every) == 0) or ((i + 1) == len(sample_specs)):
                print("paired_test %d/%d" % (i + 1, len(sample_specs)))

    return store_no, store_yes




# -----------------------------------------------------------------------------
# Sample specification and sweep construction
# -----------------------------------------------------------------------------

def parse_float_list(value: Optional[str]) -> Optional[List[float]]:
    if value is None:
        return None
    text = str(value).strip()
    if text == "":
        return None
    out: List[float] = []
    for part in text.replace("\n", ",").split(","):
        part = part.strip()
        if not part:
            continue
        number = float(part)
        if not np.isfinite(number) or number <= 0.0:
            raise ValueError("SNR values must be finite and positive; got %r" % part)
        out.append(float(number))
    if len(out) == 0:
        return None
    if len(set(out)) != len(out):
        raise ValueError("--snr-values contains duplicate values")
    return out


def parse_idx_list(value: Optional[str]) -> Optional[List[int]]:
    if value is None:
        return None
    text = str(value).strip()
    if text == "":
        return None
    out: List[int] = []
    for part in text.replace("\n", ",").split(","):
        part = part.strip()
        if part:
            out.append(int(part))
    return out


def parse_mass_pairs(value: Optional[str]) -> Optional[List[Tuple[float, float]]]:
    """Parse semicolon-separated component-mass pairs.

    Example: ``--mass-pairs "75,55;58,42;40,30"``.  Each pair is
    reordered internally so that mass1 >= mass2.
    """
    if value is None:
        return None
    text = str(value).strip()
    if text == "":
        return None

    pairs: List[Tuple[float, float]] = []
    for pair_text in text.split(";"):
        pair_text = pair_text.strip()
        if not pair_text:
            continue
        parts = [p.strip() for p in pair_text.split(",") if p.strip()]
        if len(parts) != 2:
            raise ValueError(
                "Each --mass-pairs entry must contain exactly two comma-separated masses; got %r"
                % pair_text
            )
        m1 = float(parts[0])
        m2 = float(parts[1])
        if not (np.isfinite(m1) and np.isfinite(m2)) or m1 <= 0.0 or m2 <= 0.0:
            raise ValueError("--mass-pairs masses must be finite and positive; got %r" % pair_text)
        if m2 > m1:
            m1, m2 = m2, m1
        pairs.append((float(m1), float(m2)))

    if len(pairs) == 0:
        return None
    return pairs


def expand_specs_for_snr_sweep(
    specs: Sequence[Dict[str, Any]],
    snr_values: Optional[Sequence[float]],
    noise_realisations: int,
    mass_jitter: float = 0.0,
    q_jitter: float = 0.0,
    mass1_min: float = 10.0,
    mass1_max: float = 90.0,
    mass2_min: float = 10.0,
    mass2_max: float = 90.0,
    jitter_seed: int = 0,
) -> List[Dict[str, Any]]:
    """Expand base source configurations into paired SNR/noise groups.

    With ``mass_jitter`` enabled, each SNR column receives a deterministic
    random-looking source near the base configuration. The total mass is drawn
    uniformly within +/- ``mass_jitter`` solar masses of the base total mass,
    while the mass ratio q is optionally perturbed within +/- ``q_jitter``.
    The same perturbed source is reused across all noise realisations for that
    source/SNR cell.
    """
    base_specs = [dict(spec) for spec in specs]
    mass_jitter = float(mass_jitter)
    q_jitter = float(q_jitter)

    if snr_values is None:
        out: List[Dict[str, Any]] = []
        for source_config_id, spec in enumerate(base_specs):
            spec["source_config_id"] = int(source_config_id)
            spec["noise_realisation"] = 0
            spec["snr_level_index"] = 0
            spec["sweep_group_id"] = int(source_config_id)
            spec["seed_offset"] = int(source_config_id)
            out.append(spec)
        return out

    cell_templates: Dict[Tuple[int, int], Dict[str, Any]] = {}
    for source_config_id, base_spec in enumerate(base_specs):
        base_m1 = float(base_spec["mass1"])
        base_m2 = float(base_spec["mass2"])
        if base_m2 > base_m1:
            base_m1, base_m2 = base_m2, base_m1
        base_total = float(base_m1 + base_m2)
        base_q = float(base_m2 / base_m1)

        for snr_level_index, snr_value in enumerate(snr_values):
            spec = dict(base_spec)
            spec["target_snr"] = float(snr_value)

            if mass_jitter > 0.0 or q_jitter > 0.0:
                rng = np.random.default_rng(
                    int(jitter_seed) + 10007 * int(source_config_id) + 1009 * int(snr_level_index)
                )

                total_lo = max(float(mass1_min + mass2_min), base_total - mass_jitter)
                total_hi = min(float(mass1_max + mass2_max), base_total + mass_jitter)
                q_lo = max(1.0e-4, base_q - q_jitter)
                q_hi = min(1.0, base_q + q_jitter)

                if mass_jitter <= 0.0:
                    total_lo = total_hi = base_total
                if q_jitter <= 0.0:
                    q_lo = q_hi = base_q

                found = False
                for _ in range(10000):
                    total_new = float(total_lo if total_lo == total_hi else rng.uniform(total_lo, total_hi))
                    q_new = float(q_lo if q_lo == q_hi else rng.uniform(q_lo, q_hi))
                    m1_new = float(total_new / (1.0 + q_new))
                    m2_new = float(q_new * m1_new)
                    if (
                        float(mass1_min) <= m1_new <= float(mass1_max)
                        and float(mass2_min) <= m2_new <= float(mass2_max)
                        and m1_new >= m2_new
                    ):
                        found = True
                        break
                if not found:
                    raise RuntimeError(
                        "Unable to draw a valid jittered mass pair for source %d SNR level %d"
                        % (source_config_id, snr_level_index)
                    )

                spec["mass1"] = float(m1_new)
                spec["mass2"] = float(m2_new)

            cell_templates[(int(source_config_id), int(snr_level_index))] = spec

    out: List[Dict[str, Any]] = []
    n_noise = int(noise_realisations)
    for source_config_id, _base_spec in enumerate(base_specs):
        for noise_realisation in range(n_noise):
            group_id = int(source_config_id * n_noise + noise_realisation)
            for snr_level_index, _snr_value in enumerate(snr_values):
                spec = dict(cell_templates[(int(source_config_id), int(snr_level_index))])
                spec["source_config_id"] = int(source_config_id)
                spec["noise_realisation"] = int(noise_realisation)
                spec["snr_level_index"] = int(snr_level_index)
                spec["sweep_group_id"] = int(group_id)
                spec["seed_offset"] = int(group_id)
                out.append(spec)
    return out



def first_existing_h5_key(h5: h5py.File, candidates: Sequence[str]) -> Optional[str]:
    keys = set(h5.keys())
    lower = {str(k).lower(): str(k) for k in keys}
    for key in candidates:
        if key in keys:
            return key
        found = lower.get(str(key).lower())
        if found is not None:
            return found
    return None


def read_h5_scalar(h5: h5py.File, idx: int, candidates: Sequence[str], default: float) -> float:
    key = first_existing_h5_key(h5, candidates)
    if key is None:
        return float(default)
    try:
        return float(np.asarray(h5[key][idx]).item())
    except Exception:
        return float(default)


def read_h5_string(h5: h5py.File, idx: int, candidates: Sequence[str], default: str) -> str:
    key = first_existing_h5_key(h5, candidates)
    if key is None:
        return str(default)
    try:
        value = np.asarray(h5[key][idx]).item()
        if isinstance(value, (bytes, np.bytes_)):
            return value.decode("utf-8", errors="ignore")
        return str(value)
    except Exception:
        return str(default)



def build_sample_specs_from_h5(args: argparse.Namespace) -> List[Dict[str, Any]]:
    """Read source parameters from HDF5 and regenerate all requested observations."""
    source_path = resolve_path(args.specs_from_h5)
    indices = parse_idx_list(args.idx_list)

    with h5py.File(source_path, "r") as h5:
        noisy_key = first_existing_h5_key(h5, ["noisy", "noisy_signal", "measurement"])
        signal_key = first_existing_h5_key(h5, ["signal", "clean", "waveform"])
        if noisy_key is None and signal_key is None:
            raise KeyError("source H5 has no waveform dataset from which to determine sample count")
        ref_key = noisy_key if noisy_key is not None else signal_key
        n_total = int(h5[ref_key].shape[0])

        if indices is None:
            indices = list(range(min(int(args.test_num_samples), n_total)))
        if len(indices) == 0:
            raise ValueError("idx_list selected no source samples")
        if len(set(indices)) != len(indices):
            raise ValueError("idx_list contains duplicate source indices")

        noise_key = first_existing_h5_key(h5, ["noise"])
        needs_et_noise_swap = str(getattr(args, "detector_mode", "ligo")).lower() == "et_noise_swap"
        if needs_et_noise_swap:
            if signal_key is None:
                raise KeyError("Case A / et_noise_swap requires a source signal dataset")
            if noise_key is None:
                raise KeyError("Case A / et_noise_swap requires a source noise dataset")
        if bool(args.copy_source_noise) and noise_key is None:
            raise KeyError("--copy-source-noise requested but source H5 has no noise dataset")
        times_key = first_existing_h5_key(h5, ["times", "time", "time_rel"])
        waveform_mask_key = first_existing_h5_key(h5, ["waveform_mask", "mask"])

        fs_attr = int(round(float(h5.attrs.get("sampling_rate", args.sampling_rate))))
        if fs_attr != int(args.sampling_rate):
            raise ValueError(
                "source H5 sampling rate %d does not match requested sampling rate %d"
                % (fs_attr, int(args.sampling_rate))
            )
        f_lower_attr = float(h5.attrs.get("f_lower", args.f_lower))
        source_approximant = str(h5.attrs.get("approximant", "unknown"))

        specs: List[Dict[str, Any]] = []
        for idx in indices:
            idx = int(idx)
            if idx < 0 or idx >= n_total:
                raise IndexError("source index %d is outside [0, %d)" % (idx, n_total))

            m1 = read_h5_scalar(h5, idx, ["mass1", "m1", "label_m1"], np.nan)
            m2 = read_h5_scalar(h5, idx, ["mass2", "m2", "label_m2"], np.nan)
            if not (np.isfinite(m1) and np.isfinite(m2)):
                raise ValueError("source sample %d is missing finite component masses" % idx)

            target_snr = read_h5_scalar(h5, idx, ["snr", "target_snr", "inj_snr"], args.snr)
            if not np.isfinite(target_snr) or target_snr <= 0.0:
                raise ValueError("source sample %d has invalid target SNR %.6g" % (idx, target_snr))
            spin1z = read_h5_scalar(h5, idx, ["spin1z", "label_s1", "s1z"], 0.0)
            spin2z = read_h5_scalar(h5, idx, ["spin2z", "label_s2", "s2z"], 0.0)
            f_lower = read_h5_scalar(
                h5,
                idx,
                ["analysis_f_lower", "psd_f_lower", "f_lower_used"],
                f_lower_attr,
            )
            detector = read_h5_string(h5, idx, ["psd_detector", "detector"], "H1")
            source_orig_idx = read_h5_scalar(h5, idx, ["orig_idx"], idx)
            if not np.isfinite(source_orig_idx):
                source_orig_idx = float(idx)

            spec: Dict[str, Any] = {
                "mass1": float(m1),
                "mass2": float(m2),
                "target_snr": float(target_snr),
                "spin1z": float(spin1z),
                "spin2z": float(spin2z),
                "distance": 410.0,
                "f_lower": float(f_lower),
                "sampling_rate": int(fs_attr),
                "detector": str(detector),
                "ra": 0.0,
                "dec": 0.0,
                "polarization": 0.0,
                "approximant": str(args.approximant),
                "source_idx": int(idx),
                "source_orig_idx": int(round(source_orig_idx)),
                "source_h5": str(source_path),
                "source_approximant": str(source_approximant),
            }
            if needs_et_noise_swap:
                # For Case A, copy the source clean waveform and source-noise
                # realisation exactly; only the detector noise colour is replaced
                # downstream.
                source_signal = np.asarray(h5[signal_key][idx], dtype=np.float32).reshape(-1)
                source_noise = np.asarray(h5[noise_key][idx], dtype=np.float32).reshape(-1)
                if source_signal.size != source_noise.size:
                    raise ValueError(
                        "source sample %d signal/noise length mismatch: %d vs %d"
                        % (idx, source_signal.size, source_noise.size)
                    )
                spec["source_signal"] = source_signal
                spec["source_noise"] = source_noise
                spec["noise_scale_mode"] = "source-rms"
                if times_key is not None:
                    source_times = np.asarray(h5[times_key][idx], dtype=np.float64).reshape(-1)
                    if source_times.size == source_signal.size:
                        spec["source_times"] = source_times
                if waveform_mask_key is not None:
                    source_mask = np.asarray(h5[waveform_mask_key][idx], dtype=np.uint8).reshape(-1)
                    if source_mask.size == source_signal.size:
                        spec["source_waveform_mask"] = source_mask
            elif bool(args.copy_source_noise):
                spec["source_noise"] = np.asarray(h5[noise_key][idx], dtype=np.float32).reshape(-1)
            specs.append(spec)

    return specs





def probe_waveform_for_spec(spec: Dict[str, Any], args: argparse.Namespace, random_seed: int) -> None:
    probe_spec = dict(spec)
    probe_spec["approximant"] = str(probe_spec.get("approximant", getattr(args, "approximant", "SEOBNRv4")))
    detector_mode = str(getattr(args, "detector_mode", "ligo")).lower()
    if detector_mode == "et_noise_swap":
        return
    if detector_mode == "et":
        probe_spec["f_lower"] = float(getattr(args, "et_f_lower", 5.0))
        if str(getattr(args, "waveform_mode", "full")) == "snapshot":
            _res, _waveform_f_low, _guard = generate_et_waveform_guarded(
                probe_spec, args, random_seed=int(random_seed)
            )
        else:
            _ = call_generate_et_waveform(
                args,
                **probe_spec,
                random_seed=int(random_seed),
                et_cfg=make_et_config(args),
                snr_validation_rtol=float(getattr(args, "snr_validation_rtol", 1.0e-4)),
                aligo_equivalent_f_lower=getattr(args, "aligo_equivalent_f_lower", None),
            )
        return

    if str(getattr(args, "waveform_mode", "full")) == "snapshot":
        _res, _waveform_f_low, _guard = generate_ligo_waveform_guarded(
            probe_spec, args, random_seed=int(random_seed)
        )
    else:
        _ = call_generate_ligo_waveform(args, **probe_spec, random_seed=int(random_seed))





def draw_random_spec_from_rng(
    args: argparse.Namespace,
    rng: np.random.Generator,
) -> Dict[str, Any]:
    """Draw one proposal from the existing random source distribution."""
    m1_val = float(rng.uniform(args.mass1_min, args.mass1_max))
    m2_val = float(rng.uniform(args.mass2_min, min(args.mass2_max, m1_val)))
    snr_val = float(rng.uniform(args.snr_min, args.snr_max))
    s1_val = float(rng.uniform(args.spin1_min, args.spin1_max))
    s2_val = float(rng.uniform(args.spin2_min, args.spin2_max))
    return {
        "mass1": m1_val,
        "mass2": m2_val,
        "target_snr": snr_val,
        "spin1z": s1_val,
        "spin2z": s2_val,
        "distance": 410.0,
        "f_lower": float(args.f_lower),
        "sampling_rate": int(args.sampling_rate),
        "detector": "H1",
        "ra": 0.0,
        "dec": 0.0,
        "polarization": 0.0,
        "approximant": str(args.approximant),
    }


def resolve_random_spec_probe_mode(args: argparse.Namespace) -> str:
    """Resolve 'auto' without changing legacy behaviour outside physical ET."""
    mode = str(getattr(args, "random_spec_probe", "auto")).lower().strip()
    if mode == "auto":
        if str(getattr(args, "detector_mode", "ligo")).lower() == "et":
            return "none"
        return "full"
    if mode not in ("full", "none"):
        raise ValueError("random_spec_probe must be one of: auto, full, none")
    return mode


def compact_exception_text(exc: Exception, max_len: int = 180) -> str:
    name = type(exc).__name__
    msg = str(exc).replace("\n", " ").strip()
    out = name if not msg else "%s: %s" % (name, msg)
    if len(out) > int(max_len):
        out = out[: int(max_len) - 3] + "..."
    return out


def build_sample_specs(args, num_samples: int, spec_seed: int) -> List[Dict[str, Any]]:
    np.random.seed(int(spec_seed))
    rng = np.random.default_rng(int(spec_seed))

    if getattr(args, "mass_pairs", None) is not None:
        base_specs: List[Dict[str, Any]] = []
        for m1, m2 in args.mass_pairs:
            base_specs.append(
                {
                    "mass1": float(m1),
                    "mass2": float(m2),
                    "target_snr": float(args.snr),
                    "spin1z": 0.0,
                    "spin2z": 0.0,
                    "distance": 410.0,
                    "f_lower": float(args.f_lower),
                    "sampling_rate": int(args.sampling_rate),
                    "detector": "H1",
                    "ra": 0.0,
                    "dec": 0.0,
                    "polarization": 0.0,
                    "approximant": str(args.approximant),
                    "label_m1": float(m1),
                    "label_m2": float(m2),
                    "label_s1": 0.0,
                    "label_s2": 0.0,
                }
            )
        return expand_specs_for_snr_sweep(
            base_specs,
            args.snr_values,
            args.noise_realisations,
            mass_jitter=args.snr_mass_jitter,
            q_jitter=args.snr_q_jitter,
            mass1_min=args.mass1_min,
            mass1_max=args.mass1_max,
            mass2_min=args.mass2_min,
            mass2_max=args.mass2_max,
            jitter_seed=spec_seed,
        )

    if getattr(args, "specs_from_h5", None) is not None:
        base_specs = build_sample_specs_from_h5(args)
        return expand_specs_for_snr_sweep(
            base_specs,
            args.snr_values,
            args.noise_realisations,
            mass_jitter=args.snr_mass_jitter,
            q_jitter=args.snr_q_jitter,
            mass1_min=args.mass1_min,
            mass1_max=args.mass1_max,
            mass2_min=args.mass2_min,
            mass2_max=args.mass2_max,
            jitter_seed=spec_seed,
        )

    if str(args.mode) == "fixed":
        base_specs = [
            {
                "mass1": float(args.mass1),
                "mass2": float(args.mass2),
                "target_snr": float(args.snr),
                "spin1z": 0.0,
                "spin2z": 0.0,
                "distance": 410.0,
                "f_lower": float(args.f_lower),
                "sampling_rate": int(args.sampling_rate),
                "detector": "H1",
                "ra": 0.0,
                "dec": 0.0,
                "polarization": 0.0,
                "approximant": str(args.approximant),
            }
            for _ in range(int(num_samples))
        ]
        return expand_specs_for_snr_sweep(
            base_specs,
            args.snr_values,
            args.noise_realisations,
            mass_jitter=args.snr_mass_jitter,
            q_jitter=args.snr_q_jitter,
            mass1_min=args.mass1_min,
            mass1_max=args.mass1_max,
            mass2_min=args.mass2_min,
            mass2_max=args.mass2_max,
            jitter_seed=spec_seed,
        )

    if str(args.mode) == "random":
        target = int(num_samples)
        probe_mode = resolve_random_spec_probe_mode(args)
        detector_mode = str(getattr(args, "detector_mode", "ligo")).lower()

        log(
            "[specs] random target=%d detector_mode=%s probe=%s"
            % (target, detector_mode, probe_mode)
        )

        specs: List[Dict[str, Any]] = []
        attempts = 0
        rejected = 0
        rejection_reasons: Counter = Counter()
        t0 = time.perf_counter()

        if probe_mode == "none":
            iterator = maybe_tqdm(
                range(target),
                total=target,
                desc="random_specs",
                use_tqdm=bool(args.use_tqdm),
            )
            for _ in iterator:
                specs.append(draw_random_spec_from_rng(args, rng))
                attempts += 1

        else:
            max_attempts = max(target * 20, target + 100)
            pbar = (
                tqdm(total=target, desc="random_specs", dynamic_ncols=True)
                if bool(args.use_tqdm) and HAS_TQDM
                else None
            )
            try:
                while len(specs) < target and attempts < max_attempts:
                    attempts += 1
                    spec = draw_random_spec_from_rng(args, rng)
                    try:
                        probe_waveform_for_spec(
                            spec,
                            args,
                            random_seed=int(spec_seed + attempts),
                        )
                    except Exception as exc:
                        rejected += 1
                        reason = compact_exception_text(exc)
                        rejection_reasons[reason] += 1
                        if pbar is not None:
                            pbar.set_postfix(
                                attempts=attempts,
                                rejected=rejected,
                                accept="%.1f%%" % (
                                    100.0 * len(specs) / max(attempts, 1)
                                ),
                            )
                        continue

                    specs.append(spec)
                    if pbar is not None:
                        pbar.update(1)
                        pbar.set_postfix(
                            attempts=attempts,
                            rejected=rejected,
                            accept="%.1f%%" % (
                                100.0 * len(specs) / max(attempts, 1)
                            ),
                        )
                    elif int(getattr(args, "progress_every", 0)) > 0:
                        if len(specs) % int(args.progress_every) == 0:
                            log(
                                "random_specs %d/%d attempts=%d rejected=%d"
                                % (len(specs), target, attempts, rejected)
                            )
            finally:
                if pbar is not None:
                    pbar.close()

            if len(specs) < target:
                raise RuntimeError(
                    "Unable to collect enough valid random samples: got %d / %d after %d attempts"
                    % (len(specs), target, attempts)
                )

        elapsed = time.perf_counter() - t0
        log(
            "[specs] random summary: accepted=%d/%d attempts=%d rejected=%d "
            "acceptance=%.2f%% elapsed=%.1fs"
            % (
                len(specs),
                target,
                attempts,
                rejected,
                100.0 * len(specs) / max(attempts, 1),
                elapsed,
            )
        )
        if rejection_reasons:
            log("[specs] top rejection reasons:")
            for reason, count in rejection_reasons.most_common(5):
                log("  %6d  %s" % (count, reason))

        return expand_specs_for_snr_sweep(
            specs,
            args.snr_values,
            args.noise_realisations,
            mass_jitter=args.snr_mass_jitter,
            q_jitter=args.snr_q_jitter,
            mass1_min=args.mass1_min,
            mass1_max=args.mass1_max,
            mass2_min=args.mass2_min,
            mass2_max=args.mass2_max,
            jitter_seed=spec_seed,
        )

    if str(args.mode) != "grid":
        raise ValueError("Unknown mode '%s'" % args.mode)
    if float(args.mass2_min) > float(args.mass1_max):
        raise ValueError("mass2_min must be <= mass1_max for grid mode")

    n = max(2, int(args.grid_steps))
    m1_vals = np.linspace(float(args.mass1_min), float(args.mass1_max), n)
    m2_vals = np.linspace(float(args.mass2_min), float(args.mass2_max), n)
    combos_all = sorted(
        [(float(m1), float(m2)) for m1 in m1_vals for m2 in m2_vals if m2 <= m1],
        key=lambda t: (t[0], t[1]),
    )

    valid_combos: List[Tuple[float, float]] = []
    missing: List[Tuple[float, float]] = []
    for m1, m2 in maybe_tqdm(combos_all, total=len(combos_all), desc="probe_grid", use_tqdm=bool(args.use_tqdm)):
        spec_probe = {
            "mass1": float(m1), "mass2": float(m2), "target_snr": 20.0,
            "spin1z": 0.0, "spin2z": 0.0, "distance": 410.0,
            "f_lower": float(args.f_lower), "sampling_rate": int(args.sampling_rate),
            "detector": "H1", "ra": 0.0, "dec": 0.0, "polarization": 0.0,
            "approximant": str(args.approximant),
        }
        try:
            probe_waveform_for_spec(spec_probe, args, random_seed=int(spec_seed))
            valid_combos.append((m1, m2))
        except Exception:
            missing.append((m1, m2))

    if bool(args.require_complete_grid) and len(missing) > 0:
        raise RuntimeError("Grid incomplete; missing %d combos" % len(missing))
    if len(valid_combos) == 0:
        raise RuntimeError("No valid grid combos remain after probing")

    n_target = int(np.ceil(int(num_samples) * float(args.overgen_factor)))
    base = n_target // len(valid_combos)
    rem = n_target % len(valid_combos)

    def draw_spin(min_v, max_v):
        if float(min_v) == float(max_v):
            return float(min_v)
        return float(rng.uniform(min_v, max_v))

    specs: List[Dict[str, Any]] = []
    for idx, (m1, m2) in enumerate(maybe_tqdm(valid_combos, total=len(valid_combos), desc="build_grid", use_tqdm=bool(args.use_tqdm))):
        count = int(base + (1 if idx < rem else 0))
        if count <= 0:
            continue
        orientations = [False] * count
        if bool(args.augment_symmetric):
            orientations = [False] * (count // 2) + [True] * (count - count // 2)
        for swapped in orientations:
            s1 = draw_spin(args.spin1_min, args.spin1_max)
            s2 = draw_spin(args.spin2_min, args.spin2_max)
            snr_val = float(rng.uniform(args.snr_min, args.snr_max))
            if not swapped:
                mass1, mass2, spin1, spin2 = m1, m2, s1, s2
            else:
                mass1, mass2, spin1, spin2 = m2, m1, s2, s1
            specs.append(
                {
                    "mass1": float(mass1),
                    "mass2": float(mass2),
                    "spin1z": float(spin1),
                    "spin2z": float(spin2),
                    "target_snr": float(snr_val),
                    "distance": 410.0,
                    "f_lower": float(args.f_lower),
                    "sampling_rate": int(args.sampling_rate),
                    "detector": "H1",
                    "ra": 0.0,
                    "dec": 0.0,
                    "polarization": 0.0,
                    "approximant": str(args.approximant),
                    "label_m1": float(mass1),
                    "label_m2": float(mass2),
                    "label_s1": float(spin1),
                    "label_s2": float(spin2),
                }
            )

    if bool(args.shuffle):
        rng.shuffle(specs)
    if len(specs) < int(num_samples):
        raise RuntimeError("Only built %d grid specs for requested %d" % (len(specs), int(num_samples)))
    base_specs = specs[: int(num_samples)]
    return expand_specs_for_snr_sweep(
            base_specs,
            args.snr_values,
            args.noise_realisations,
            mass_jitter=args.snr_mass_jitter,
            q_jitter=args.snr_q_jitter,
            mass1_min=args.mass1_min,
            mass1_max=args.mass1_max,
            mass2_min=args.mass2_min,
            mass2_max=args.mass2_max,
            jitter_seed=spec_seed,
        )



# -----------------------------------------------------------------------------
# Run summaries
# -----------------------------------------------------------------------------

def write_run_summary(path: str, summary: Dict[str, Any]) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w") as f:
        json.dump(summary, f, indent=2)


def count_glitch_categories(store: Dict[str, Any]) -> Dict[str, int]:
    counts = {
        "n_total": int(len(store["signal"])),
        "n_glitch_0": 0,
        "n_glitch_1": 0,
        "n_glitch_2": 0,
    }
    gc = store["meta_num"]["glitch_count"]
    for v in gc:
        iv = int(round(float(v)))
        if iv <= 0:
            counts["n_glitch_0"] += 1
        elif iv == 1:
            counts["n_glitch_1"] += 1
        else:
            counts["n_glitch_2"] += 1
    return counts




def summarize_snapshot_store(store: Dict[str, Any]) -> Dict[str, Any]:
    meta = store.get("meta_num", {})

    def arr(name):
        return np.asarray(meta.get(name, []), dtype=np.float64)

    n = int(len(store.get("signal", [])))
    if n == 0:
        return {"n_total": 0}

    out: Dict[str, Any] = {"n_total": n}
    for name in [
        "snapshot_n_samples", "snapshot_left_pad", "snapshot_right_pad",
        "snapshot_left_pad_frac", "snapshot_signal_real_frac",
        "f_lower_requested", "f_lower_used", "analysis_f_lower",
        "waveform_f_lower_used", "f_lower_was_lowered", "raw_pre_avail_s",
        "raw_post_avail_s", "raw_pre_support_ok", "raw_post_support_ok",
        "snapshot_snr_target", "snapshot_snr_before", "snapshot_snr_after",
        "snapshot_snr_scale_factor", "noise_copied", "snr_target_full",
        "snr_achieved_full", "snr_achieved_snapshot",
        "snr_target_error_fraction", "snr_ref_et_full",
        "snr_ref_aligo_full", "snr_et_to_aligo_ratio_full",
        "snr_aligo_equivalent_full", "snr_aligo_equivalent_snapshot",
        "snr_et_to_aligo_ratio_snapshot", "aligo_equivalent_f_lower_used",
        "signal_scale_factor", "effective_distance_mpc",
        "full_noise_rms_before_crop", "full_measurement_rms_before_crop",
        "full_measurement_closure_max_abs", "post_peak_samples_before_pad",
        "post_peak_zero_pad_samples", "post_peak_samples_after_pad",
        "measurement_closure_max_abs",
        "measurement_is_full_crop", "et_noise_swap_scale",
        "source_noise_rms", "et_noise_raw_rms", "et_noise_scaled_rms",
        "et_noise_rms_match_relerr", "et_noise_swap_clean_snr",
        "et_noise_swap_raw_clean_snr", "clean_rms", "noise_rms",
        "measurement_rms", "clean_peak_abs", "noise_peak_abs",
        "clean_to_noise_rms_ratio", "clean_peak_to_noise_rms_ratio",
    ]:
        a = arr(name)
        if a.size == 0:
            continue
        finite = a[np.isfinite(a)]
        if finite.size == 0:
            continue
        out[name + "_min"] = float(np.min(finite))
        out[name + "_mean"] = float(np.mean(finite))
        out[name + "_max"] = float(np.max(finite))

    left_pad = arr("snapshot_left_pad")
    right_pad = arr("snapshot_right_pad")
    lowered = arr("f_lower_was_lowered")
    support_ok = arr("raw_support_ok")
    out["n_left_padded"] = int(np.sum(left_pad > 0)) if left_pad.size else 0
    out["n_right_padded"] = int(np.sum(right_pad > 0)) if right_pad.size else 0
    out["n_f_lower_lowered"] = int(np.sum(lowered > 0.5)) if lowered.size else 0
    out["n_raw_support_not_ok"] = int(np.sum(support_ok < 0.5)) if support_ok.size else 0
    out["unique_lengths"] = sorted({int(len(x)) for x in store.get("signal", [])})
    return out



# -----------------------------------------------------------------------------
# Command-line interface
# -----------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        prog="generate_data.py",
        description="Generate GW datasets with optional glitches.",
    )

    parser.add_argument("--mode", choices=["fixed", "random", "grid"], default="grid")
    parser.add_argument("--output-dir", "--outdir", dest="output_dir", type=str, required=True)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--approximant", type=str, default="SEOBNRv4")
    parser.add_argument("--test-only", "--test_only", dest="test_only", action="store_true", help="Generate only the no-glitch test dataset.")
    parser.add_argument(
        "--clean-only", "--clean_only", dest="clean_only", action="store_true",
        help="Generate clean/no-glitch training and test datasets only (no glitch branch).",
    )
    parser.add_argument("--specs-from-h5", "--specs_from_h5", dest="specs_from_h5", type=str, default=None, help="Read selected test parameters from an H5 file.")
    parser.add_argument("--idx-list", "--idx_list", dest="idx_list", type=str, default=None, help="Comma-separated source H5 indices.")
    parser.add_argument("--copy-source-noise", "--copy_source_noise", dest="copy_source_noise", action="store_true", help="Reuse the stored source-noise array.")

    parser.add_argument(
        "--mass-pairs", "--mass_pairs", dest="mass_pairs", type=str, default=None,
        help=(
            "Semicolon-separated fresh component-mass pairs used as base source configurations, "
            "for example '75,55;58,42;40,30'. This bypasses --specs-from-h5 and --test-num-samples. "
            "With --snr-values and --snr-mass-jitter/--snr-q-jitter, each SNR cell receives its own "
            "deterministically jittered source around the corresponding base pair."
        ),
    )

    parser.add_argument("--train-num-samples", type=int, default=20000)
    parser.add_argument(
        "--test-num-samples", type=int, default=2500,
        help="Number of base source configurations. With --snr-values, the final row count is this value multiplied by the number of SNR levels and noise realisations.",
    )

    parser.add_argument("--train-output-name", type=str, default="dataset_train_glitch.h5")
    parser.add_argument("--test-no-glitch-name", type=str, default="dataset_test_no_glitch.h5")
    parser.add_argument("--test-with-glitch-name", type=str, default="dataset_test_with_glitch.h5")

    parser.add_argument("--mass1", type=float, default=20.0)
    parser.add_argument("--mass2", type=float, default=20.0)
    parser.add_argument("--snr", type=float, default=20.0)

    parser.add_argument("--mass1-min", type=float, default=10.0)
    parser.add_argument("--mass1-max", type=float, default=90.0)
    parser.add_argument("--mass2-min", type=float, default=10.0)
    parser.add_argument("--mass2-max", type=float, default=90.0)
    parser.add_argument("--snr-min", type=float, default=5.0)
    parser.add_argument("--snr-max", type=float, default=30.0)
    parser.add_argument(
        "--snr-values", "--snr_values", dest="snr_values", type=str, default=None,
        help="Comma-separated discrete target SNR levels for a paired physical-ET (Case B) sweep.",
    )
    parser.add_argument(
        "--noise-realisations", "--noise_realisations", dest="noise_realisations", type=int, default=1,
        help="Independent ET noise draws per base source. Each draw is reused across all --snr-values for a paired comparison.",
    )
    parser.add_argument(
        "--snr-mass-jitter", "--snr_mass_jitter", dest="snr_mass_jitter", type=float, default=0.0,
        help=(
            "Uniform +/- TOTAL-mass jitter in solar masses applied independently at each --snr-values level. "
            "The jitter is deterministic from --seed and reused across noise realisations for the same source/SNR cell."
        ),
    )
    parser.add_argument(
        "--snr-q-jitter", "--snr_q_jitter", dest="snr_q_jitter", type=float, default=0.0,
        help=(
            "Optional uniform +/- mass-ratio q jitter applied with --snr-mass-jitter. "
            "A small value such as 0.05 gives natural-looking decimal component masses without changing the row regime substantially."
        ),
    )
    parser.add_argument("--spin1-min", type=float, default=0.0)
    parser.add_argument("--spin1-max", type=float, default=0.0)
    parser.add_argument("--spin2-min", type=float, default=0.0)
    parser.add_argument("--spin2-max", type=float, default=0.0)

    parser.add_argument("--grid-steps", type=int, default=5)
    parser.add_argument("--augment-symmetric", action="store_true")
    parser.add_argument("--shuffle", action="store_true")
    parser.add_argument("--overgen-factor", type=float, default=1.05)
    parser.add_argument("--require-complete-grid", action="store_true")

    parser.add_argument("--f-lower", type=float, default=20.0)
    parser.add_argument("--sampling-rate", type=int, default=4096)

    parser.add_argument(
        "--detector-mode", "--detector_mode",
        choices=["ligo", "et_noise_swap", "et"], default="ligo",
        help="ligo=baseline; et_noise_swap=Case A controlled source-RMS transfer; et=Case B physical ET.",
    )
    parser.add_argument(
        "--et-case", "--et_case", dest="et_case", choices=["A", "B", "a", "b"], default=None,
        help="Convenience alias: A -> et_noise_swap, B -> physical et. Existing --detector-mode et remains Case B.",
    )
    parser.add_argument(
        "--noise-scale-mode", "--noise_scale_mode", dest="noise_scale_mode",
        choices=["source-rms"], default="source-rms",
        help="Case A noise scaling. Case A is intentionally fixed to source-rms.",
    )
    parser.add_argument("--et-psd-file", "--et_psd_file", dest="et_psd_file", type=str, default="src/ETB_PSD/ETB_PSD.txt")
    parser.add_argument("--et-psd-input", "--et_psd_input", dest="et_psd_input", choices=["asd", "psd"], default="asd")
    parser.add_argument("--et-psd-label", "--et_psd_label", dest="et_psd_label", type=str, default="ET-B")
    parser.add_argument(
        "--et-f-lower", "--et_f_lower", dest="et_f_lower", type=float, default=5.0,
        help="ET waveform/SNR/noise low-frequency cutoff. Supervisor recipe default: 5 Hz.",
    )
    parser.add_argument(
        "--snr-validation-rtol", "--snr_validation_rtol", dest="snr_validation_rtol",
        type=float, default=1.0e-4,
        help="Maximum fractional disagreement allowed between requested and achieved full-waveform ET SNR.",
    )
    parser.add_argument(
        "--aligo-equivalent-f-lower", "--aligo_equivalent_f_lower",
        dest="aligo_equivalent_f_lower", type=float, default=20.0,
        help=(
            "aLIGO low-frequency cutoff used for the supervisor unit-SNR ratio mapping. "
            "Supervisor recipe default: 20 Hz. It does not alter ET scaling or ET noise."
        ),
    )

    parser.add_argument("--waveform-mode", choices=["full", "snapshot"], default="snapshot")
    parser.add_argument("--snapshot-left", type=float, default=-1.0)
    parser.add_argument("--snapshot-right", type=float, default=0.05)
    parser.add_argument("--snapshot-f-lower-min", type=float, default=5.0)
    parser.add_argument("--snapshot-f-lower-factor", type=float, default=0.8)
    parser.add_argument("--no-snapshot-auto-f-lower", action="store_true")
    parser.add_argument(
        "--snapshot-max-left-pad-frac",
        type=float,
        default=0.50,
        help="Max clean-signal left padding fraction.",
    )
    parser.add_argument("--snapshot-allow-right-pad", action="store_true")
    parser.add_argument(
        "--snapshot-snr-scaling",
        "--snapshot_snr_scaling",
        choices=["raw", "cropped"],
        default="raw",
        help="Keep legacy raw-waveform SNR scaling or rescale the retained snapshot to the target SNR.",
    )

    parser.add_argument("--use-tqdm", dest="use_tqdm", action="store_true", default=True)
    parser.add_argument("--no-tqdm", dest="use_tqdm", action="store_false")
    parser.add_argument("--progress-every", type=int, default=0)
    parser.add_argument(
        "--checkpoint-every", "--checkpoint_every", dest="checkpoint_every",
        type=int, default=100,
        help=(
            "Commit this many successful samples per crash-safe HDF5 checkpoint chunk. "
            "Use 0 to disable checkpointing."
        ),
    )
    resume_group = parser.add_mutually_exclusive_group()
    resume_group.add_argument(
        "--resume", dest="resume", action="store_true", default=True,
        help="Automatically resume a matching interrupted checkpointed run (default).",
    )
    resume_group.add_argument(
        "--no-resume", dest="resume", action="store_false",
        help="Refuse to reuse existing checkpoint/final progress instead of resuming it.",
    )
    parser.add_argument(
        "--random-spec-probe",
        choices=["auto", "full", "none"],
        default="auto",
        help=(
            "Random-spec validation mode. 'auto' keeps legacy full probing except "
            "for physical ET Case B, where it avoids the duplicate expensive probe."
        ),
    )
    parser.add_argument(
        "--random-generation-retries",
        type=int,
        default=100,
        help=(
            "Maximum replacement proposals for one failed unprobed random "
            "physical-ET sample during real generation."
        ),
    )
    parser.add_argument("--verbose", action="store_true")

    parser.add_argument("--save-psd", action="store_true")

    parser.add_argument("--glitch-type", choices=["sine_gaussian", "chirplet", "hybrid"], default="hybrid")
    parser.add_argument("--glitch-hybrid-p-chirplet", type=float, default=0.5)

    parser.add_argument("--glitch-overlap-mode", choices=["inside", "outside", "auto"], default="auto")
    parser.add_argument("--glitch-overlap-prob", type=float, default=0.5)
    parser.add_argument("--glitch-inside-window", type=float, default=0.4)
    parser.add_argument("--glitch-t-margin-outside", type=float, default=1.5)
    parser.add_argument("--glitch-premerger-only", action="store_true")
    parser.add_argument("--glitch-premerger-frac-min", type=float, default=None)
    parser.add_argument("--glitch-premerger-frac-max", type=float, default=None)

    parser.add_argument("--glitch-no-overlap", action="store_true")
    parser.add_argument("--glitch-min-sep-sigma", type=float, default=6.0)
    parser.add_argument("--glitch-window-sigma", type=float, default=6.0)

    parser.add_argument("--glitch-snr-mode", choices=["fixed", "uniform", "loguniform", "truncnorm"], default="uniform")
    parser.add_argument("--glitch-snr", type=float, default=20.0)
    parser.add_argument("--glitch-snr-min", type=float, default=10.0)
    parser.add_argument("--glitch-snr-max", type=float, default=30.0)
    parser.add_argument("--glitch-snr-mean", type=float, default=20.0)
    parser.add_argument("--glitch-snr-std", type=float, default=5.0)

    parser.add_argument("--glitch-f0-mode", choices=["fixed", "uniform", "loguniform"], default="uniform")
    parser.add_argument("--glitch-f0", type=float, default=120.0)
    parser.add_argument("--glitch-f0-min", type=float, default=80.0)
    parser.add_argument("--glitch-f0-max", type=float, default=300.0)

    parser.add_argument("--glitch-Q-mode", choices=["fixed", "uniform", "loguniform"], default="uniform")
    parser.add_argument("--glitch-Q", type=float, default=12.0)
    parser.add_argument("--glitch-Q-min", type=float, default=4.0)
    parser.add_argument("--glitch-Q-max", type=float, default=40.0)

    parser.add_argument("--glitch-chirp-rate-mode", choices=["fixed", "uniform"], default="uniform")
    parser.add_argument("--glitch-chirp-rate", type=float, default=0.0)
    parser.add_argument("--glitch-chirp-rate-min", type=float, default=-300.0)
    parser.add_argument("--glitch-chirp-rate-max", type=float, default=300.0)

    parser.add_argument("--glitch-jitter-f0-frac", type=float, default=0.05)
    parser.add_argument("--glitch-jitter-Q-frac", type=float, default=0.10)
    parser.add_argument("--glitch-no-random-phase", action="store_true")

    parser.add_argument("--merger-window-left", type=float, default=-0.10)
    parser.add_argument("--merger-window-right", type=float, default=0.05)

    parser.add_argument("--train-p0", type=float, default=0.0, help="Train probability for 0 glitches.")
    parser.add_argument("--train-p1", type=float, default=0.85, help="Train probability for 1 glitch.")
    parser.add_argument("--train-p2", type=float, default=0.15, help="Train probability for 2 glitches.")

    parser.add_argument("--test-with-p1", type=float, default=0.85, help="Test probability for 1 glitch.")
    parser.add_argument("--test-with-p2", type=float, default=0.15, help="Test probability for 2 glitches.")

    return parser.parse_args()




def validate_args(args: argparse.Namespace) -> argparse.Namespace:
    args.output_dir = resolve_path(args.output_dir)
    args.approximant = normalize_approximant(args.approximant)
    args.detector_mode = str(getattr(args, "detector_mode", "ligo")).lower()
    if getattr(args, "et_case", None) is not None:
        case = str(args.et_case).upper()
        args.et_case = case
        args.detector_mode = "et_noise_swap" if case == "A" else "et"
    elif args.detector_mode == "et_noise_swap":
        args.et_case = "A"
    elif args.detector_mode == "et":
        args.et_case = "B"
    else:
        args.et_case = None

    args.snr_values = parse_float_list(getattr(args, "snr_values", None))
    args.mass_pairs = parse_mass_pairs(getattr(args, "mass_pairs", None))

    if args.mass_pairs is not None and args.specs_from_h5 is not None:
        raise ValueError("--mass-pairs and --specs-from-h5 are mutually exclusive")
    if args.mass_pairs is not None:
        for m1, m2 in args.mass_pairs:
            if not (float(args.mass1_min) <= m1 <= float(args.mass1_max)):
                raise ValueError(
                    "--mass-pairs mass1 %.6g is outside [%.6g, %.6g]"
                    % (m1, float(args.mass1_min), float(args.mass1_max))
                )
            if not (float(args.mass2_min) <= m2 <= float(args.mass2_max)):
                raise ValueError(
                    "--mass-pairs mass2 %.6g is outside [%.6g, %.6g]"
                    % (m2, float(args.mass2_min), float(args.mass2_max))
                )

    if args.detector_mode in ("et", "et_noise_swap"):
        args.et_psd_file = resolve_path(args.et_psd_file)
        if not os.path.exists(args.et_psd_file):
            raise FileNotFoundError("ET PSD file not found: %s" % args.et_psd_file)
        args.et_psd_input = str(args.et_psd_input).lower()
        if float(args.et_f_lower) <= 0.0:
            raise ValueError("et_f_lower must be positive")
        if not bool(args.save_psd):
            raise ValueError(
                "ET Case A/B requires --save-psd so downstream training/inference uses the exact saved PSD"
            )
        if args.detector_mode == "et" and args.copy_source_noise:
            raise ValueError("--copy-source-noise is not supported with physical --detector-mode et")

    if args.detector_mode == "et_noise_swap":
        if not bool(args.test_only):
            raise ValueError("Case A / et_noise_swap is a controlled test-set experiment and requires --test-only")
        if args.specs_from_h5 is None:
            raise ValueError("Case A / et_noise_swap requires --specs-from-h5 so the source clean waveform and source noise are copied exactly")
        if str(args.waveform_mode) != "snapshot":
            raise ValueError("Case A / et_noise_swap requires --waveform-mode snapshot")
        if str(args.noise_scale_mode) != "source-rms":
            raise ValueError("Case A is defined by source-RMS scaling")
        if args.snr_values is not None:
            raise ValueError("Case A keeps the source SNR labels unchanged; do not use --snr-values")

    if args.snr_values is not None:
        if args.detector_mode != "et":
            raise ValueError("--snr-values is reserved for physical Case B (--detector-mode et)")
        if not bool(args.test_only):
            raise ValueError("--snr-values requires --test-only")
        if str(args.snapshot_snr_scaling) != "raw":
            raise ValueError("The ET SNR sweep requires --snapshot-snr-scaling raw so SNR refers to the full ET waveform")

    if float(args.snr_mass_jitter) < 0.0:
        raise ValueError("snr_mass_jitter must be >= 0")
    if float(args.snr_q_jitter) < 0.0:
        raise ValueError("snr_q_jitter must be >= 0")
    if (float(args.snr_mass_jitter) > 0.0 or float(args.snr_q_jitter) > 0.0) and args.snr_values is None:
        raise ValueError("--snr-mass-jitter/--snr-q-jitter require --snr-values")

    if int(args.noise_realisations) < 1:
        raise ValueError("noise_realisations must be >= 1")
    if args.snr_values is None and int(args.noise_realisations) != 1:
        raise ValueError("--noise-realisations greater than one requires --snr-values")
    if float(args.snr_validation_rtol) <= 0.0:
        raise ValueError("snr_validation_rtol must be positive")
    if args.aligo_equivalent_f_lower is not None and float(args.aligo_equivalent_f_lower) <= 0.0:
        raise ValueError("aligo_equivalent_f_lower must be positive when provided")

    if bool(args.clean_only) and bool(args.test_only):
        raise ValueError("--clean-only and --test-only are mutually exclusive")
    if bool(args.clean_only) and str(args.train_output_name) == "dataset_train_glitch.h5":
        args.train_output_name = "dataset_train_clean.h5"
    if args.specs_from_h5 is not None:
        args.specs_from_h5 = resolve_path(args.specs_from_h5)
    if args.test_num_samples < 1:
        raise ValueError("test_num_samples must be >= 1")
    if (not bool(args.test_only)) and args.train_num_samples < 1:
        raise ValueError("train_num_samples must be >= 1")
    if args.sampling_rate <= 0:
        raise ValueError("sampling_rate must be positive")
    if int(getattr(args, "random_generation_retries", 100)) < 0:
        raise ValueError("random_generation_retries must be >= 0")
    if int(getattr(args, "checkpoint_every", 100)) < 0:
        raise ValueError("checkpoint_every must be >= 0")
    if args.snapshot_left > 0.0:
        raise ValueError("snapshot_left must be <= 0")
    if args.snapshot_right < 0.0:
        raise ValueError("snapshot_right must be >= 0")
    if args.snr_max < args.snr_min:
        raise ValueError("snr_max must be >= snr_min")
    if args.mass1_max < args.mass1_min or args.mass2_max < args.mass2_min:
        raise ValueError("mass ranges are invalid")
    if args.idx_list is not None and args.specs_from_h5 is None:
        raise ValueError("--idx-list requires --specs-from-h5")
    if args.copy_source_noise and args.specs_from_h5 is None:
        raise ValueError("--copy-source-noise requires --specs-from-h5")
    if args.specs_from_h5 is not None and not bool(args.test_only):
        raise ValueError("--specs-from-h5 is a test-set feature and requires --test-only")
    if args.copy_source_noise and str(args.waveform_mode) != "snapshot":
        raise ValueError("--copy-source-noise currently requires --waveform-mode snapshot")
    if str(args.snapshot_snr_scaling) == "cropped" and str(args.waveform_mode) != "snapshot":
        raise ValueError("--snapshot-snr-scaling cropped requires --waveform-mode snapshot")
    for name in ["train_p0", "train_p1", "train_p2", "test_with_p1", "test_with_p2"]:
        if float(getattr(args, name)) < 0.0:
            raise ValueError("%s must be non-negative" % name)
    if (not bool(args.test_only)) and args.train_p0 + args.train_p1 + args.train_p2 <= 0.0:
        raise ValueError("train glitch probabilities sum to zero")
    if (not bool(args.test_only)) and args.test_with_p1 + args.test_with_p2 <= 0.0:
        raise ValueError("test glitch probabilities sum to zero")
    return args




# -----------------------------------------------------------------------------
# Main generation workflow
# -----------------------------------------------------------------------------

def main():
    args = validate_args(parse_args())
    ensure_dir(args.output_dir)

    glitch_cfg = GlitchConfig(
        enabled=True,
        glitch_type=str(args.glitch_type),
        hybrid_p_chirplet=float(args.glitch_hybrid_p_chirplet),
        overlap_mode=str(args.glitch_overlap_mode),
        overlap_probability=float(args.glitch_overlap_prob),
        inside_window=float(args.glitch_inside_window),
        t_margin_outside=float(args.glitch_t_margin_outside),
        premerger_only=bool(args.glitch_premerger_only),
        premerger_frac_min=args.glitch_premerger_frac_min,
        premerger_frac_max=args.glitch_premerger_frac_max,
        no_overlap=bool(args.glitch_no_overlap),
        min_sep_sigma=float(args.glitch_min_sep_sigma),
        snr_mode=str(args.glitch_snr_mode),
        snr_min=float(args.glitch_snr_min),
        snr_max=float(args.glitch_snr_max),
        snr_mean=float(args.glitch_snr_mean),
        snr_std=float(args.glitch_snr_std),
        SNR_glitch=float(args.glitch_snr),
        f0_mode=str(args.glitch_f0_mode),
        f0=float(args.glitch_f0),
        f0_min=float(args.glitch_f0_min),
        f0_max=float(args.glitch_f0_max),
        Q_mode=str(args.glitch_Q_mode),
        Q=float(args.glitch_Q),
        Q_min=float(args.glitch_Q_min),
        Q_max=float(args.glitch_Q_max),
        chirp_rate_mode=str(args.glitch_chirp_rate_mode),
        chirp_rate=float(args.glitch_chirp_rate),
        chirp_rate_min=float(args.glitch_chirp_rate_min),
        chirp_rate_max=float(args.glitch_chirp_rate_max),
        phase=0.0,
        randomize_phase=(not bool(args.glitch_no_random_phase)),
        jitter_f0_frac=float(args.glitch_jitter_f0_frac),
        jitter_Q_frac=float(args.glitch_jitter_Q_frac),
        window_sigma=float(args.glitch_window_sigma),
        merger_window_left=float(args.merger_window_left),
        merger_window_right=float(args.merger_window_right),
    )

    train_path = os.path.join(args.output_dir, args.train_output_name)
    test_no_path = os.path.join(args.output_dir, args.test_no_glitch_name)
    test_yes_path = os.path.join(args.output_dir, args.test_with_glitch_name)

    common_attrs = {
        "mode": str(args.mode),
        "waveform_mode": str(args.waveform_mode),
        "approximant": str(args.approximant),
        "detector_mode": str(args.detector_mode),
        "et_case": ("A" if str(args.detector_mode) == "et_noise_swap" else ("B" if str(args.detector_mode) == "et" else "")),
        "et_experiment": (
            "controlled_noise_colour_transfer_source_rms_matched"
            if str(args.detector_mode) == "et_noise_swap"
            else ("physical_et_detector_domain" if str(args.detector_mode) == "et" else "")
        ),
        "snr_semantics": (
            "source_aligo_reference_snr"
            if str(args.detector_mode) == "et_noise_swap"
            else ("physical_et_target_snr" if str(args.detector_mode) == "et" else "aligo_target_snr")
        ),
        "psd_model_kind": (
            str(args.et_psd_label) + " source-RMS scaled"
            if str(args.detector_mode) == "et_noise_swap"
            else (str(args.et_psd_label) if str(args.detector_mode) == "et" else "aLIGOZeroDetHighPower")
        ),
        "psd_source": (
            "file_scaled_source_rms"
            if str(args.detector_mode) == "et_noise_swap"
            else ("file" if str(args.detector_mode) == "et" else "model")
        ),
        "et_psd_file": str(args.et_psd_file) if str(args.detector_mode) in ("et", "et_noise_swap") else "",
        "et_psd_input": str(args.et_psd_input) if str(args.detector_mode) in ("et", "et_noise_swap") else "",
        "noise_scale_mode": "source-rms" if str(args.detector_mode) == "et_noise_swap" else "",
        "f_lower": float(args.et_f_lower) if str(args.detector_mode) == "et" else float(args.f_lower),
        "source_f_lower": float(args.f_lower),
        "et_f_lower": float(args.et_f_lower) if str(args.detector_mode) == "et" else float("nan"),
        "sampling_rate": int(args.sampling_rate),
        "config_args": json.dumps(vars(args), sort_keys=True),
        "dataset_layout": "d5_paired_et_snr_sweep",
        "snapshot_left": float(args.snapshot_left),
        "snapshot_right": float(args.snapshot_right),
        "snapshot_f_lower_min": float(args.snapshot_f_lower_min),
        "snapshot_auto_f_lower": bool(not args.no_snapshot_auto_f_lower),
        "snapshot_max_left_pad_frac": float(args.snapshot_max_left_pad_frac),
        "snapshot_snr_scaling": str(args.snapshot_snr_scaling),
        "snapshot_fixed_length": bool(str(args.waveform_mode) == "snapshot"),
        "padding": (
            "snapshot_full_observation_crop"
            if str(args.detector_mode) == "et" and str(args.waveform_mode) == "snapshot"
            else (
                "snapshot_source_h5_noise_swap"
                if str(args.detector_mode) == "et_noise_swap"
                else ("snapshot_clean_left_zero_noise_full" if str(args.waveform_mode) == "snapshot" else "none")
            )
        ),
        "test_only": bool(args.test_only),
        "source_h5": "" if args.specs_from_h5 is None else str(args.specs_from_h5),
        "source_indices": "" if args.idx_list is None else str(args.idx_list),
        "copy_source_noise": bool(args.copy_source_noise),
        "mass_pairs": json.dumps([] if args.mass_pairs is None else [[float(a), float(b)] for a, b in args.mass_pairs]),
        "snr_values": json.dumps([] if args.snr_values is None else args.snr_values),
        "noise_realisations": int(args.noise_realisations),
        "snr_mass_jitter": float(args.snr_mass_jitter),
        "snr_q_jitter": float(args.snr_q_jitter),
        "paired_noise_across_snr": bool(args.snr_values is not None),
        "snr_validation_rtol": float(args.snr_validation_rtol),
        "aligo_equivalent_snr_enabled": bool(str(args.detector_mode) == "et"),
        "freq_feature_psd_mode": (
            "dataset_et_psd_weighted"
            if str(args.detector_mode) == "et"
            else "aligo_training_legacy_definition"
        ),
        "aligo_equivalent_psd_model": "aLIGOZeroDetHighPower" if str(args.detector_mode) == "et" else "",
        "aligo_equivalent_f_lower": float(args.aligo_equivalent_f_lower) if str(args.detector_mode) == "et" else float("nan"),
        "snr_mapping_method": "supervisor_unit_snr_ratio" if str(args.detector_mode) == "et" else "",
        "et_generation_method": (
            "historical_source_h5_clean_plus_source_rms_scaled_et_noise"
            if str(args.detector_mode) == "et_noise_swap"
            else (
                "supervisor_full_observation_noise_then_crop_no_rescaling"
                if str(args.detector_mode) == "et"
                else "aligo"
            )
        ),
    }

    if bool(args.test_only):
        log("[specs] test")
        test_specs = build_sample_specs(args, int(args.test_num_samples), int(args.seed) + 100000)
        unique_source_indices = list(dict.fromkeys(int(spec.get("source_idx", -1)) for spec in test_specs))
        n_base_sources = len({int(spec.get("source_config_id", i)) for i, spec in enumerate(test_specs)})
        common_attrs["source_indices"] = ",".join(str(idx) for idx in unique_source_indices)
        common_attrs["n_generated_samples"] = int(len(test_specs))
        common_attrs["n_base_sources"] = int(n_base_sources)
        common_attrs["source_approximant"] = str(test_specs[0].get("source_approximant", "")) if test_specs else ""

        log("[data] test no glitch")
        test_no_store = generate_branch_data_for_specs(
            test_specs,
            glitch_cfg=glitch_cfg,
            count_probs=(1.0, 0.0, 0.0),
            output_kind="test_no_glitch",
            use_tqdm=bool(args.use_tqdm),
            progress_every=int(args.progress_every),
            save_psd=bool(args.save_psd),
            base_seed=int(args.seed) + 5000000,
            args=args,
        )

        log("[write] test no glitch")
        finalize_and_write(
            test_no_path,
            test_no_store,
            sampling_rate=int(args.sampling_rate),
            attrs_extra=dict(common_attrs, split="test_no_glitch"),
        )

        run_summary = {
            "test_no_glitch": count_glitch_categories(test_no_store),
            "snapshot_test_no_glitch": summarize_snapshot_store(test_no_store),
            "approximant": str(args.approximant),
            "detector_mode": str(args.detector_mode),
            "et_case": common_attrs.get("et_case", ""),
            "et_experiment": common_attrs.get("et_experiment", ""),
            "snr_semantics": common_attrs.get("snr_semantics", ""),
            "psd_model_kind": common_attrs.get("psd_model_kind", ""),
            "psd_source": common_attrs.get("psd_source", ""),
            "freq_feature_psd_mode": common_attrs.get("freq_feature_psd_mode", ""),
            "et_psd_file": os.path.abspath(args.et_psd_file) if str(args.detector_mode) in ("et", "et_noise_swap") else None,
            "source_h5": None if args.specs_from_h5 is None else os.path.abspath(args.specs_from_h5),
            "source_indices": unique_source_indices,
            "mass_pairs": [] if args.mass_pairs is None else [[float(a), float(b)] for a, b in args.mass_pairs],
            "n_base_sources": int(n_base_sources),
            "n_generated_samples": int(len(test_specs)),
            "snr_values": [] if args.snr_values is None else [float(v) for v in args.snr_values],
            "noise_realisations": int(args.noise_realisations),
            "paired_noise_across_snr": bool(args.snr_values is not None),
            "copy_source_noise": bool(args.copy_source_noise),
            "snapshot_snr_scaling": str(args.snapshot_snr_scaling),
            "snr_validation_rtol": float(args.snr_validation_rtol),
            "aligo_equivalent_snr_enabled": bool(str(args.detector_mode) == "et"),
            "et_f_lower": float(args.et_f_lower) if str(args.detector_mode) == "et" else None,
            "aligo_equivalent_f_lower": float(args.aligo_equivalent_f_lower) if str(args.detector_mode) == "et" else None,
            "snr_mapping_method": "supervisor_unit_snr_ratio" if str(args.detector_mode) == "et" else None,
            "output_dir": os.path.abspath(args.output_dir),
            "test_no_glitch_path": os.path.abspath(test_no_path),
        }
        write_run_summary(os.path.join(args.output_dir, "run_summary.json"), run_summary)
        log("[done] wrote test dataset")
        return

    if bool(args.clean_only):
        log("[specs] train clean")
        train_specs = build_sample_specs(args, int(args.train_num_samples), int(args.seed))
        log("[specs] test clean")
        test_specs = build_sample_specs(args, int(args.test_num_samples), int(args.seed) + 100000)

        log("[data] train no glitch")
        train_store = generate_branch_data_for_specs(
            train_specs,
            glitch_cfg=glitch_cfg,
            count_probs=(1.0, 0.0, 0.0),
            output_kind="train_no_glitch",
            use_tqdm=bool(args.use_tqdm),
            progress_every=int(args.progress_every),
            save_psd=bool(args.save_psd),
            base_seed=int(args.seed),
            args=args,
        )

        log("[write] train no glitch")
        finalize_and_write(
            train_path,
            train_store,
            sampling_rate=int(args.sampling_rate),
            attrs_extra=dict(common_attrs, split="train_no_glitch"),
        )

        log("[data] test no glitch")
        test_no_store = generate_branch_data_for_specs(
            test_specs,
            glitch_cfg=glitch_cfg,
            count_probs=(1.0, 0.0, 0.0),
            output_kind="test_no_glitch",
            use_tqdm=bool(args.use_tqdm),
            progress_every=int(args.progress_every),
            save_psd=bool(args.save_psd),
            base_seed=int(args.seed) + 5000000,
            args=args,
        )

        log("[write] test no glitch")
        finalize_and_write(
            test_no_path,
            test_no_store,
            sampling_rate=int(args.sampling_rate),
            attrs_extra=dict(common_attrs, split="test_no_glitch"),
        )

        run_summary = {
            "train_no_glitch": count_glitch_categories(train_store),
            "test_no_glitch": count_glitch_categories(test_no_store),
            "snapshot_train_no_glitch": summarize_snapshot_store(train_store),
            "snapshot_test_no_glitch": summarize_snapshot_store(test_no_store),
            "approximant": str(args.approximant),
            "detector_mode": str(args.detector_mode),
            "et_case": common_attrs.get("et_case", ""),
            "et_experiment": common_attrs.get("et_experiment", ""),
            "snr_semantics": common_attrs.get("snr_semantics", ""),
            "psd_model_kind": common_attrs.get("psd_model_kind", ""),
            "freq_feature_psd_mode": common_attrs.get("freq_feature_psd_mode", ""),
            "et_psd_file": os.path.abspath(args.et_psd_file) if str(args.detector_mode) in ("et", "et_noise_swap") else None,
            "et_f_lower": float(args.et_f_lower) if str(args.detector_mode) == "et" else None,
            "output_dir": os.path.abspath(args.output_dir),
            "train_path": os.path.abspath(train_path),
            "test_no_glitch_path": os.path.abspath(test_no_path),
        }
        write_run_summary(os.path.join(args.output_dir, "run_summary.json"), run_summary)
        log("[done] wrote clean train/test datasets")
        return

    log("[specs] train")
    train_specs = build_sample_specs(args, int(args.train_num_samples), int(args.seed))

    log("[specs] test")
    test_specs = build_sample_specs(args, int(args.test_num_samples), int(args.seed) + 100000)

    log("[data] train")
    train_store = generate_branch_data_for_specs(
        train_specs,
        glitch_cfg=glitch_cfg,
        count_probs=(float(args.train_p0), float(args.train_p1), float(args.train_p2)),
        output_kind="train_glitch",
        use_tqdm=bool(args.use_tqdm),
        progress_every=int(args.progress_every),
        save_psd=bool(args.save_psd),
        base_seed=int(args.seed),
        args=args,
    )

    log("[data] paired test")
    test_no_store, test_yes_store = generate_paired_test_data_for_specs(
        test_specs,
        glitch_cfg=glitch_cfg,
        count_probs_with_glitch=(0.0, float(args.test_with_p1), float(args.test_with_p2)),
        use_tqdm=bool(args.use_tqdm),
        progress_every=int(args.progress_every),
        save_psd=bool(args.save_psd),
        base_seed=int(args.seed) + 5000000,
        args=args,
    )

    log("[write] train")
    finalize_and_write(
        train_path,
        train_store,
        sampling_rate=int(args.sampling_rate),
        attrs_extra=dict(common_attrs, split="train_glitch"),
    )
    log("[write] test no glitch")
    finalize_and_write(
        test_no_path,
        test_no_store,
        sampling_rate=int(args.sampling_rate),
        attrs_extra=dict(common_attrs, split="test_no_glitch"),
    )
    log("[write] test with glitch")
    finalize_and_write(
        test_yes_path,
        test_yes_store,
        sampling_rate=int(args.sampling_rate),
        attrs_extra=dict(common_attrs, split="test_with_glitch"),
    )

    run_summary = {
        "train_glitch": count_glitch_categories(train_store),
        "test_no_glitch": count_glitch_categories(test_no_store),
        "test_with_glitch": count_glitch_categories(test_yes_store),
        "snapshot_train_glitch": summarize_snapshot_store(train_store),
        "snapshot_test_no_glitch": summarize_snapshot_store(test_no_store),
        "snapshot_test_with_glitch": summarize_snapshot_store(test_yes_store),
        "approximant": str(args.approximant),
        "detector_mode": str(args.detector_mode),
        "et_case": common_attrs.get("et_case", ""),
        "et_experiment": common_attrs.get("et_experiment", ""),
        "snr_semantics": common_attrs.get("snr_semantics", ""),
        "psd_model_kind": common_attrs.get("psd_model_kind", ""),
        "psd_source": common_attrs.get("psd_source", ""),
        "freq_feature_psd_mode": common_attrs.get("freq_feature_psd_mode", ""),
        "et_psd_file": os.path.abspath(args.et_psd_file) if str(args.detector_mode) in ("et", "et_noise_swap") else None,
        "snapshot_snr_scaling": str(args.snapshot_snr_scaling),
        "aligo_equivalent_snr_enabled": bool(str(args.detector_mode) == "et"),
        "et_f_lower": float(args.et_f_lower) if str(args.detector_mode) == "et" else None,
        "aligo_equivalent_f_lower": float(args.aligo_equivalent_f_lower) if str(args.detector_mode) == "et" else None,
        "snr_mapping_method": "supervisor_unit_snr_ratio" if str(args.detector_mode) == "et" else None,
        "output_dir": os.path.abspath(args.output_dir),
        "train_path": os.path.abspath(train_path),
        "test_no_glitch_path": os.path.abspath(test_no_path),
        "test_with_glitch_path": os.path.abspath(test_yes_path),
    }
    write_run_summary(os.path.join(args.output_dir, "run_summary.json"), run_summary)
    log("[done] wrote datasets")




if __name__ == "__main__":
    main()


