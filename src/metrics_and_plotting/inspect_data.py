#!/usr/bin/env python3
"""Inspect generated GW H5 datasets before model inference.

This script is intentionally model-free. It visualises the raw signal, noise,
and noisy measurement, plus optional PSD/whitened views, so unusual scaling or
low-frequency artefacts can be diagnosed before running diffusion inference.
"""

# -----------------------------------------------------------------------------
# Imports
# -----------------------------------------------------------------------------

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import h5py
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from pycbc.filter import sigma as pycbc_sigma
    from pycbc.types import FrequencySeries, TimeSeries
    HAS_PYCBC = True
except Exception:
    HAS_PYCBC = False


# -----------------------------------------------------------------------------
# General utilities
# -----------------------------------------------------------------------------

def resolve_path(path: str) -> str:
    return str(Path(path).expanduser().resolve())


def ensure_dir(path: str | Path) -> None:
    Path(path).expanduser().mkdir(parents=True, exist_ok=True)


def parse_int_list(value: Optional[str]) -> Optional[List[int]]:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    out: List[int] = []
    for part in text.replace("\n", ",").split(","):
        part = part.strip()
        if part:
            out.append(int(part))
    return out


def safe_scalar(h5: h5py.File, key: str, idx: int, default: float = np.nan) -> float:
    if key not in h5:
        return float(default)
    try:
        return float(np.asarray(h5[key][idx]).item())
    except Exception:
        return float(default)


def read_arr(h5: h5py.File, key: str, idx: int) -> np.ndarray:
    return np.asarray(h5[key][idx], dtype=np.float64).reshape(-1)


def read_psd(h5: h5py.File, idx: int, length: int, fs: float, f_low: float) -> np.ndarray:
    if "psd_model" in h5:
        psd = np.asarray(h5["psd_model"][idx], dtype=np.float64).reshape(-1)
    elif "psd" in h5:
        psd = np.asarray(h5["psd"][idx], dtype=np.float64).reshape(-1)
    else:
        from pycbc.psd import aLIGOZeroDetHighPower

        df = float(fs) / float(length)
        psd = np.asarray(aLIGOZeroDetHighPower(length // 2 + 1, df, f_low), dtype=np.float64)
    return interp_psd_to_length(psd, length, fs)


def interp_psd_to_length(psd: np.ndarray, length: int, fs: float) -> np.ndarray:
    psd = np.asarray(psd, dtype=np.float64).reshape(-1)
    expected = int(length) // 2 + 1
    if psd.size == expected:
        out = psd.copy()
    else:
        src_freq = np.linspace(0.0, float(fs) / 2.0, psd.size)
        dst_freq = np.fft.rfftfreq(int(length), d=1.0 / float(fs))
        out = np.interp(dst_freq, src_freq, psd)
    finite_pos = out[np.isfinite(out) & (out > 0.0)]
    floor = float(np.min(finite_pos)) if finite_pos.size else np.finfo(np.float64).tiny
    out = np.nan_to_num(out, nan=floor, posinf=np.nanmax(finite_pos) if finite_pos.size else floor, neginf=floor)
    out = np.maximum(out, floor)
    return out


# -----------------------------------------------------------------------------
# Diagnostic whitening and scalar metrics
# -----------------------------------------------------------------------------

def simple_whiten(x: np.ndarray, psd: np.ndarray, fs: float, f_low: float) -> np.ndarray:
    """Simple FFT-domain whitening for diagnostic plots.

    It is not intended to replace the training/inference whitening path; it is
    just stable enough to reveal whether clean/noisy arrays are sane in the
    analysis band.
    """
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    n = x.size
    freqs = np.fft.rfftfreq(n, d=1.0 / float(fs))
    psd = interp_psd_to_length(psd, n, fs)
    psd_safe = np.asarray(psd, dtype=np.float64).copy()
    finite_pos = psd_safe[np.isfinite(psd_safe) & (psd_safe > 0.0)]
    floor = float(np.min(finite_pos)) if finite_pos.size else np.finfo(np.float64).tiny
    psd_safe = np.maximum(np.nan_to_num(psd_safe, nan=floor, posinf=np.nanmax(finite_pos) if finite_pos.size else floor), floor)

    X = np.fft.rfft(x)
    W = X / np.sqrt(psd_safe)
    W[freqs < float(f_low)] = 0.0
    y = np.fft.irfft(W, n=n)
    y = y - np.nanmean(y)
    s = np.nanstd(y)
    if np.isfinite(s) and s > 0.0:
        y = y / s
    return np.asarray(y, dtype=np.float64)


def pycbc_snr(x: np.ndarray, psd: np.ndarray, fs: float, f_low: float) -> float:
    if not HAS_PYCBC:
        return float("nan")
    try:
        ts = TimeSeries(np.asarray(x, dtype=np.float64), delta_t=1.0 / float(fs))
        psd_fs = FrequencySeries(np.asarray(psd, dtype=np.float64), delta_f=float(fs) / float(len(x)))
        return float(pycbc_sigma(ts, psd=psd_fs, low_frequency_cutoff=float(f_low)))
    except Exception:
        return float("nan")


def corr_match(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    den = float(np.sqrt(np.dot(a, a) * np.dot(b, b)))
    if den <= 0.0:
        return float("nan")
    return float(np.dot(a, b) / den)


def maxabs(x: np.ndarray) -> float:
    if x.size == 0:
        return float("nan")
    return float(np.nanmax(np.abs(x)))


def normalise_maxabs(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    m = maxabs(x)
    if not np.isfinite(m) or m <= 0.0:
        return np.zeros_like(x)
    return x / m


# -----------------------------------------------------------------------------
# Sample metadata
# -----------------------------------------------------------------------------

def sample_meta(h5: h5py.File, idx: int, fs_default: float) -> Dict[str, float]:
    fs = float(h5.attrs.get("sampling_rate", fs_default))
    f_low = safe_scalar(h5, "psd_f_lower", idx, float(h5.attrs.get("f_lower", 20.0)))
    m1 = safe_scalar(h5, "mass1", idx)
    m2 = safe_scalar(h5, "mass2", idx)
    snr = safe_scalar(h5, "snr", idx)
    mtot = float(m1 + m2) if np.isfinite(m1) and np.isfinite(m2) else float("nan")
    q = float(max(m1, m2) / min(m1, m2)) if np.isfinite(m1) and np.isfinite(m2) and min(m1, m2) > 0 else float("nan")
    return {"fs": fs, "f_low": f_low, "m1": m1, "m2": m2, "snr": snr, "mtot": mtot, "q": q}


def title_for(idx: int, meta: Dict[str, float], achieved: float) -> str:
    return (
        f"idx {idx} | "
        rf"$M_{{\rm tot}}={meta['mtot']:.1f}\,M_\odot$, $q={meta['q']:.2f}$ | "
        f"target SNR={meta['snr']:.1f}, achieved={achieved:.1f}"
    )


# -----------------------------------------------------------------------------
# Diagnostic plotting
# -----------------------------------------------------------------------------

def plot_raw_stacked(idx: int, t: np.ndarray, clean: np.ndarray, noise: np.ndarray, noisy: np.ndarray, meta: Dict[str, float], achieved: float, outpath: str, args: argparse.Namespace) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(float(args.width), float(args.height)), sharex=True)
    series = [("Clean waveform", clean), ("Noise", noise), ("Noisy measurement", noisy)]
    for ax, (label, y) in zip(axes, series):
        ax.plot(t, y, lw=float(args.linewidth), alpha=0.9)
        ax.set_ylabel(label, fontsize=float(args.axis_label_size))
        ax.grid(True, ls=":", alpha=0.4)
        ax.margins(x=0.0)
        ax.text(0.01, 0.92, f"max |h| = {maxabs(y):.3e}", transform=ax.transAxes, ha="left", va="top", fontsize=float(args.text_size))
    axes[-1].set_xlabel("Time (s)", fontsize=float(args.axis_label_size))
    axes[-1].set_xlim(float(args.xlim_min), float(args.xlim_max))
    fig.suptitle(title_for(idx, meta, achieved), fontsize=float(args.title_size), y=0.98)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.955))
    fig.savefig(outpath, dpi=int(args.dpi), bbox_inches="tight")
    plt.close(fig)


def plot_overlay_normalised(idx: int, t: np.ndarray, clean: np.ndarray, noise: np.ndarray, noisy: np.ndarray, meta: Dict[str, float], achieved: float, outpath: str, args: argparse.Namespace) -> None:
    fig, ax = plt.subplots(figsize=(float(args.width), float(args.overlay_height)))
    ax.plot(t, normalise_maxabs(noisy), lw=0.8, alpha=0.45, label="Noisy measurement / max|.|")
    ax.plot(t, normalise_maxabs(noise), lw=0.8, alpha=0.35, label="Noise / max|.|")
    ax.plot(t, normalise_maxabs(clean), lw=1.4, alpha=0.9, label="Clean waveform / max|.|")
    ax.set_xlim(float(args.xlim_min), float(args.xlim_max))
    ax.set_xlabel("Time (s)", fontsize=float(args.axis_label_size))
    ax.set_ylabel("Per-series max-normalised amplitude", fontsize=float(args.axis_label_size))
    ax.set_title(title_for(idx, meta, achieved), fontsize=float(args.title_size))
    ax.grid(True, ls=":", alpha=0.4)
    ax.legend(frameon=False, ncol=3, fontsize=float(args.legend_size), loc="lower center", bbox_to_anchor=(0.5, -0.28))
    fig.tight_layout()
    fig.savefig(outpath, dpi=int(args.dpi), bbox_inches="tight")
    plt.close(fig)


def plot_whitened(idx: int, t: np.ndarray, clean: np.ndarray, noise: np.ndarray, noisy: np.ndarray, psd: np.ndarray, meta: Dict[str, float], achieved: float, outpath: str, args: argparse.Namespace) -> None:
    fs = float(meta["fs"])
    f_low = float(meta["f_low"])
    clean_w = simple_whiten(clean, psd, fs, f_low)
    noise_w = simple_whiten(noise, psd, fs, f_low)
    noisy_w = simple_whiten(noisy, psd, fs, f_low)

    fig, ax = plt.subplots(figsize=(float(args.width), float(args.overlay_height)))
    ax.plot(t, noisy_w, lw=0.75, alpha=0.45, label="Noisy measurement")
    ax.plot(t, noise_w, lw=0.75, alpha=0.35, label="Noise")
    ax.plot(t, clean_w, lw=1.4, alpha=0.95, label="Clean waveform")
    ax.set_xlim(float(args.xlim_min), float(args.xlim_max))
    ax.set_xlabel("Time (s)", fontsize=float(args.axis_label_size))
    ax.set_ylabel("Diagnostic whitened strain", fontsize=float(args.axis_label_size))
    ax.set_title(title_for(idx, meta, achieved), fontsize=float(args.title_size))
    ax.grid(True, ls=":", alpha=0.4)
    ax.legend(frameon=False, ncol=3, fontsize=float(args.legend_size), loc="lower center", bbox_to_anchor=(0.5, -0.28))
    fig.tight_layout()
    fig.savefig(outpath, dpi=int(args.dpi), bbox_inches="tight")
    plt.close(fig)


def plot_psd(idx: int, psd: np.ndarray, fs: float, f_low: float, outpath: str, args: argparse.Namespace) -> None:
    freqs = np.fft.rfftfreq((psd.size - 1) * 2, d=1.0 / float(fs))
    fig, ax = plt.subplots(figsize=(float(args.psd_width), float(args.psd_height)))
    keep = (freqs > 0.0) & np.isfinite(psd) & (psd > 0.0)
    ax.loglog(freqs[keep], psd[keep], lw=1.2)
    ax.axvline(float(f_low), ls="--", lw=1.0, color="black", alpha=0.6, label=f"f_low={f_low:g} Hz")
    ax.set_xlabel("Frequency (Hz)", fontsize=float(args.axis_label_size))
    ax.set_ylabel("PSD", fontsize=float(args.axis_label_size))
    ax.set_title(f"PSD used for idx {idx}", fontsize=float(args.title_size))
    ax.grid(True, which="both", ls=":", alpha=0.35)
    ax.legend(frameon=False, fontsize=float(args.legend_size))
    fig.tight_layout()
    fig.savefig(outpath, dpi=int(args.dpi), bbox_inches="tight")
    plt.close(fig)


# -----------------------------------------------------------------------------
# Per-sample inspection
# -----------------------------------------------------------------------------

def inspect_one(h5: h5py.File, idx: int, outdir: str, args: argparse.Namespace) -> Dict[str, float]:
    clean = read_arr(h5, "signal", idx)
    noisy = read_arr(h5, "noisy", idx)
    noise = read_arr(h5, "noise", idx) if "noise" in h5 else noisy - clean
    times = read_arr(h5, "times", idx) if "times" in h5 else np.arange(clean.size, dtype=np.float64) / float(h5.attrs.get("sampling_rate", 4096.0))
    if times.size != clean.size:
        times = np.arange(clean.size, dtype=np.float64) / float(h5.attrs.get("sampling_rate", 4096.0))

    meta = sample_meta(h5, idx, fs_default=float(args.sampling_rate))
    psd = read_psd(h5, idx, clean.size, meta["fs"], meta["f_low"])
    achieved = pycbc_snr(clean, psd, meta["fs"], meta["f_low"])
    noisy_snr = pycbc_snr(noisy, psd, meta["fs"], meta["f_low"])
    noise_snr = pycbc_snr(noise, psd, meta["fs"], meta["f_low"])

    stem = f"idx_{idx:04d}"
    plot_raw_stacked(idx, times, clean, noise, noisy, meta, achieved, os.path.join(outdir, f"{stem}_raw_components.png"), args)
    plot_overlay_normalised(idx, times, clean, noise, noisy, meta, achieved, os.path.join(outdir, f"{stem}_maxnorm_overlay.png"), args)
    plot_whitened(idx, times, clean, noise, noisy, psd, meta, achieved, os.path.join(outdir, f"{stem}_diagnostic_whitened.png"), args)
    plot_psd(idx, psd, meta["fs"], meta["f_low"], os.path.join(outdir, f"{stem}_psd.png"), args)

    row = {
        "idx": int(idx),
        "m1": meta["m1"],
        "m2": meta["m2"],
        "total_mass": meta["mtot"],
        "q": meta["q"],
        "target_snr": meta["snr"],
        "achieved_clean_snr": achieved,
        "achieved_over_target": achieved / meta["snr"] if np.isfinite(meta["snr"]) and meta["snr"] != 0 else np.nan,
        "noisy_sigma": noisy_snr,
        "noise_sigma": noise_snr,
        "clean_maxabs": maxabs(clean),
        "noise_maxabs": maxabs(noise),
        "noisy_maxabs": maxabs(noisy),
        "noise_to_clean_maxabs": maxabs(noise) / maxabs(clean) if maxabs(clean) > 0 else np.nan,
        "noisy_to_clean_maxabs": maxabs(noisy) / maxabs(clean) if maxabs(clean) > 0 else np.nan,
        "raw_corr_clean_noisy": corr_match(clean, noisy),
        "raw_corr_clean_noise": corr_match(clean, noise),
        "n_samples": int(clean.size),
        "psd_min": float(np.nanmin(psd)),
        "psd_max": float(np.nanmax(psd)),
        "psd_zeros": int(np.sum(psd == 0.0)),
    }
    return row


# -----------------------------------------------------------------------------
# Summary output
# -----------------------------------------------------------------------------

def write_summary(rows: Sequence[Dict[str, float]], path: str) -> None:
    if not rows:
        return
    fields = list(rows[0].keys())
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def print_summary(rows: Sequence[Dict[str, float]]) -> None:
    print(" idx | target | achieved | ratio | clean max | noise max | noise/clean | Mtot | q")
    print("-" * 98)
    for r in rows:
        print(
            f"{int(r['idx']):4d} | "
            f"{r['target_snr']:6.2f} | "
            f"{r['achieved_clean_snr']:8.2f} | "
            f"{r['achieved_over_target']:5.2f} | "
            f"{r['clean_maxabs']:.3e} | "
            f"{r['noise_maxabs']:.3e} | "
            f"{r['noise_to_clean_maxabs']:10.2f} | "
            f"{r['total_mass']:5.1f} | "
            f"{r['q']:4.2f}"
        )


# -----------------------------------------------------------------------------
# Command-line interface
# -----------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect clean/noise/noisy H5 waveform data before inference.")
    parser.add_argument("--data", required=True, type=str, help="Input H5 dataset.")
    parser.add_argument("--outdir", required=True, type=str, help="Directory for plots and summary CSV.")
    parser.add_argument("--idxs", type=str, default="0", help="Comma-separated sample indices to inspect.")
    parser.add_argument("--sampling-rate", type=float, default=4096.0)
    parser.add_argument("--xlim-min", type=float, default=-1.0)
    parser.add_argument("--xlim-max", type=float, default=0.05)
    parser.add_argument("--width", type=float, default=11.0)
    parser.add_argument("--height", type=float, default=8.0)
    parser.add_argument("--overlay-height", type=float, default=4.8)
    parser.add_argument("--psd-width", type=float, default=7.5)
    parser.add_argument("--psd-height", type=float, default=4.8)
    parser.add_argument("--linewidth", type=float, default=0.8)
    parser.add_argument("--title-size", type=float, default=12.0)
    parser.add_argument("--axis-label-size", type=float, default=10.5)
    parser.add_argument("--legend-size", type=float, default=9.0)
    parser.add_argument("--text-size", type=float, default=9.0)
    parser.add_argument("--dpi", type=int, default=180)
    args = parser.parse_args()
    args.data = resolve_path(args.data)
    args.outdir = resolve_path(args.outdir)
    return args


# -----------------------------------------------------------------------------
# Inspection workflow
# -----------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    ensure_dir(args.outdir)
    idxs = parse_int_list(args.idxs)
    if not idxs:
        raise ValueError("--idxs must contain at least one index")

    rows: List[Dict[str, float]] = []
    with h5py.File(args.data, "r") as h5:
        n = int(h5["signal"].shape[0])
        print("[data]", args.data, flush=True)
        print("[attrs] detector_mode=%s psd_model_kind=%s psd_source=%s approximant=%s" % (
            h5.attrs.get("detector_mode", ""),
            h5.attrs.get("psd_model_kind", ""),
            h5.attrs.get("psd_source", ""),
            h5.attrs.get("approximant", ""),
        ), flush=True)
        for idx in idxs:
            if idx < 0 or idx >= n:
                raise IndexError(f"idx {idx} outside dataset range [0, {n})")
            print(f"[plot] idx {idx}", flush=True)
            rows.append(inspect_one(h5, idx, args.outdir, args))

    write_summary(rows, os.path.join(args.outdir, "inspect_summary.csv"))
    print_summary(rows)
    print("[out]", args.outdir, flush=True)


if __name__ == "__main__":
    main()

