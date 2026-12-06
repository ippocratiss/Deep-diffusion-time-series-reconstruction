#!/usr/bin/env python3
"""Evaluate a swapped-approximant test set and make summary figures.

Presentation update v2: total-mass colour scatter and tightened 2 x 2 layout.

Outputs:
  1. A configurable 2 x 2 reconstruction grid for four selected indices.
  2. A scatter plot of reconstruction match against injected SNR.
  3. A CSV containing metrics for every evaluated sample.

The inference and preprocessing path intentionally mirrors src/core/inference.py.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import h5py
import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors as mcolors


# -----------------------------------------------------------------------------
# Project imports
# -----------------------------------------------------------------------------
# Import the model and inference helpers from src/core.
_THIS_FILE = Path(__file__).resolve()
_THIS_DIR = _THIS_FILE.parent
_SRC_DIR = _THIS_DIR.parent if _THIS_DIR.name == "metrics_and_plotting" else _THIS_DIR
_CORE_DIR = _SRC_DIR / "core"
if not _CORE_DIR.exists():
    # Fall back to the project src/core directory when run outside this package.
    candidate = Path.cwd() / "src" / "core"
    if candidate.exists():
        _CORE_DIR = candidate
if str(_CORE_DIR) not in sys.path:
    sys.path.insert(0, str(_CORE_DIR))

from model import CustomDiffusion  # noqa: E402
from inference import (  # noqa: E402
    _blend_recon_with_noisy_on_killed_bins,
    _compute_band_from_stack,
    _find_meta_stats_path,
    _interp_psd_to_length,
    _load_mask_or_lengths,
    _mad_std,
    _mask_to_slice,
    _mass_ratio_q,
    _pycbc_available,
    _pycbc_match,
    _read_f_median_scalar,
    _resolve_uncertainty_mode,
    build_model_from_ckpt,
    ddim_run_nocfg,
    unwhiten_with_psd_safe,
    whiten_with_psd_safe,
)

try:
    from tqdm import tqdm
except Exception:
    tqdm = None


# -----------------------------------------------------------------------------
# Metric schema
# -----------------------------------------------------------------------------

METRIC_FIELDS = [
    "idx",
    "m1",
    "m2",
    "total_mass",
    "mass_ratio",
    "snr",
    "match_noisy",
    "match_recon",
    "match_improvement",
]


# -----------------------------------------------------------------------------
# General utilities
# -----------------------------------------------------------------------------

def resolve_path(path: str) -> str:
    return str(Path(path).expanduser().resolve())


def ensure_dir(path: str | Path) -> None:
    Path(path).expanduser().mkdir(parents=True, exist_ok=True)


def set_seed(seed: int) -> None:
    import random

    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    torch.cuda.manual_seed_all(int(seed))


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


def parse_str_list(value: Optional[str]) -> List[str]:
    if value is None:
        return []
    return [part.strip() for part in str(value).split(",") if part.strip()]


def safe_item(value, default=np.nan) -> float:
    try:
        return float(np.asarray(value).item())
    except Exception:
        return float(default)


def decode_h5_text(value) -> str:
    if isinstance(value, (bytes, np.bytes_)):
        return value.decode("utf-8", errors="ignore")
    return str(value)


def normalise_plot_mode(value: str) -> str:
    mode = str(value).lower().strip().replace("_", "-")
    aliases = {
        "no-noise": "no-measurement",
        "without-noise": "no-measurement",
        "no-measurement": "no-measurement",
        "clean-only": "clean-recon",
        "clean-reconstruction": "clean-recon",
    }
    mode = aliases.get(mode, mode)
    if mode not in ("all", "no-measurement", "clean-recon"):
        raise ValueError("plot_mode must be all, no-measurement, or clean-recon")
    return mode


def append_csv_row(path: str, row: Dict[str, float]) -> None:
    exists = os.path.exists(path)
    with open(path, "a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=METRIC_FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerow({key: row.get(key, "") for key in METRIC_FIELDS})


def load_completed_metrics(path: str) -> Dict[int, Dict[str, float]]:
    rows: Dict[int, Dict[str, float]] = {}
    if not os.path.exists(path):
        return rows
    with open(path, "r", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            try:
                idx = int(float(row["idx"]))
            except Exception:
                continue
            parsed: Dict[str, float] = {"idx": idx}
            for key in METRIC_FIELDS:
                if key == "idx":
                    continue
                try:
                    parsed[key] = float(row.get(key, "nan"))
                except Exception:
                    parsed[key] = float("nan")
            rows[idx] = parsed
    return rows


def load_metrics_table(path: str) -> List[Dict[str, float]]:
    rows = load_completed_metrics(path)
    return [rows[idx] for idx in sorted(rows)]


# -----------------------------------------------------------------------------
# PSD and normalisation utilities
# -----------------------------------------------------------------------------

def build_psd(h5: h5py.File, idx: int, length: int, fs: float, f_low: float) -> np.ndarray:
    if "psd_model" in h5:
        psd = np.asarray(h5["psd_model"][idx], dtype=np.float64).reshape(-1)
    elif "psd" in h5:
        psd = np.asarray(h5["psd"][idx], dtype=np.float64).reshape(-1)
    else:
        from pycbc.psd import aLIGOZeroDetHighPower

        df = float(fs) / float(length)
        psd = np.asarray(
            aLIGOZeroDetHighPower(length // 2 + 1, df, float(f_low)),
            dtype=np.float64,
        )
    return _interp_psd_to_length(psd, length, fs)


def sigma_from_data(noise_w: Optional[np.ndarray], noisy_w: np.ndarray, mode: str, fixed: float) -> float:
    base = noise_w if noise_w is not None else noisy_w
    if mode == "std":
        value = float(np.std(np.asarray(base, dtype=np.float64)))
    elif mode == "mad":
        value = float(_mad_std(base))
    else:
        value = float(fixed)
    if not np.isfinite(value) or value <= 0.0:
        value = 1.0
    return value


# -----------------------------------------------------------------------------
# Plot metadata and cached grid bundles
# -----------------------------------------------------------------------------

def panel_title(m1: float, m2: float, snr: float, match: float, snr_label: str = "SNR") -> str:
    total_mass = float(m1 + m2)
    q = float(_mass_ratio_q(m1, m2))
    return (
        r"$M_{\mathrm{tot}}=%.1f\,M_{\odot}$, $q=%.2f$" "\n"
        "%s = %.1f, match = %.3f"
    ) % (total_mass, q, str(snr_label), snr, match)


def save_grid_bundle(path: str, bundle: Dict[str, object]) -> None:
    np.savez_compressed(
        path,
        idx=np.int64(bundle["idx"]),
        m1=np.float64(bundle["m1"]),
        m2=np.float64(bundle["m2"]),
        snr=np.float64(bundle["snr"]),
        match_recon=np.float64(bundle["match_recon"]),
        times=np.asarray(bundle["times"], dtype=np.float64),
        measurement=np.asarray(bundle["measurement"], dtype=np.float64),
        clean=np.asarray(bundle["clean"], dtype=np.float64),
        recon=np.asarray(bundle["recon"], dtype=np.float64),
        band_low=np.asarray(bundle["band_low"], dtype=np.float64),
        band_high=np.asarray(bundle["band_high"], dtype=np.float64),
    )


def load_grid_bundle(path: str) -> Dict[str, object]:
    data = np.load(path)
    return {
        "idx": int(data["idx"]),
        "m1": float(data["m1"]),
        "m2": float(data["m2"]),
        "snr": float(data["snr"]),
        "match_recon": float(data["match_recon"]),
        "times": np.asarray(data["times"], dtype=np.float64),
        "measurement": np.asarray(data["measurement"], dtype=np.float64),
        "clean": np.asarray(data["clean"], dtype=np.float64),
        "recon": np.asarray(data["recon"], dtype=np.float64),
        "band_low": np.asarray(data["band_low"], dtype=np.float64),
        "band_high": np.asarray(data["band_high"], dtype=np.float64),
    }


# -----------------------------------------------------------------------------
# Reconstruction grid and scatter plotting
# -----------------------------------------------------------------------------

def plot_grid(
    bundles: Sequence[Dict[str, object]],
    outpath: str,
    approximant: str,
    args: argparse.Namespace,
) -> None:
    if len(bundles) != 4:
        raise ValueError("The 2 x 2 grid requires exactly four indices")

    labels = parse_str_list(args.panel_labels)
    while len(labels) < 4:
        labels.append("(%s)" % chr(ord("a") + len(labels)))

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(float(args.grid_width), float(args.grid_height)),
        sharex=bool(args.share_x),
        sharey=bool(args.share_y),
    )
    axes_flat = np.asarray(axes).reshape(-1)

    handles = None
    legend_labels = None

    plot_mode = normalise_plot_mode(getattr(args, "plot_mode", "all"))

    for panel_idx, (ax, bundle) in enumerate(zip(axes_flat, bundles)):
        x = np.asarray(bundle["times"], dtype=np.float64)
        measurement = np.asarray(bundle["measurement"], dtype=np.float64)
        clean = np.asarray(bundle["clean"], dtype=np.float64)
        recon = np.asarray(bundle["recon"], dtype=np.float64)
        lo = np.asarray(bundle["band_low"], dtype=np.float64)
        hi = np.asarray(bundle["band_high"], dtype=np.float64)

        if plot_mode == "all":
            ax.plot(
                x,
                measurement,
                lw=float(args.measurement_lw),
                alpha=float(args.measurement_alpha),
                color="tab:green",
                label="Measurement",
                zorder=1,
            )

        if plot_mode in ("all", "no-measurement"):
            if lo.size == x.size and hi.size == x.size and np.any(np.isfinite(lo)) and np.any(np.isfinite(hi)):
                ax.fill_between(
                    x,
                    lo,
                    hi,
                    color="tab:orange",
                    alpha=float(args.band_alpha),
                    label="Diffusion uncertainty",
                    zorder=2,
                )
        ax.plot(
            x,
            recon,
            lw=float(args.recon_lw),
            color="tab:orange",
            label="Diffusion model prediction",
            zorder=4,
        )
        ax.plot(
            x,
            clean,
            lw=float(args.clean_lw),
            alpha=float(args.clean_alpha),
            color="tab:purple",
            label="Clean waveform",
            zorder=5,
        )

        ax.set_title(
            panel_title(
                float(bundle["m1"]),
                float(bundle["m2"]),
                float(bundle["snr"]),
                float(bundle["match_recon"]),
                str(args.snr_label),
            ),
            fontsize=float(args.panel_title_size),
        )
        ax.text(
            float(args.panel_label_x),
            float(args.panel_label_y),
            labels[panel_idx],
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=float(args.panel_label_size),
            fontweight="bold",
        )
        ax.set_xlim(float(args.xlim_min), float(args.xlim_max))
        ax.margins(x=0.0)
        ax.grid(True, ls=":", alpha=0.4)

        if panel_idx % 2 == 0:
            ax.set_ylabel("Strain", fontsize=float(args.axis_label_size))
        if panel_idx >= 2:
            ax.set_xlabel("Time (s)", fontsize=float(args.axis_label_size))

        if handles is None:
            handles, legend_labels = ax.get_legend_handles_labels()

    fig.suptitle(
        "Approximant: %s" % approximant,
        fontsize=float(args.grid_title_size),
        y=float(args.grid_title_y),
    )

    if handles:
        legend_kwargs = dict(
            handles=handles,
            labels=legend_labels,
            loc=str(args.legend_location),
            ncol=int(args.legend_columns),
            frameon=False,
            fontsize=float(args.legend_size),
        )
        if str(args.legend_location).startswith("lower"):
            legend_kwargs["bbox_to_anchor"] = (0.5, float(args.legend_bbox_y))
        fig.legend(**legend_kwargs)

    fig.subplots_adjust(
        left=float(args.grid_left),
        right=float(args.grid_right),
        bottom=float(args.grid_bottom),
        top=float(args.grid_top),
        wspace=float(args.grid_wspace),
        hspace=float(args.grid_hspace),
    )
    fig.savefig(outpath, dpi=int(args.dpi), bbox_inches="tight")
    plt.close(fig)


def plot_scatter(
    rows: Sequence[Dict[str, float]],
    outpath: str,
    approximant: str,
    args: argparse.Namespace,
) -> None:
    snr = np.asarray([row["snr"] for row in rows], dtype=np.float64)
    match = np.asarray([row["match_recon"] for row in rows], dtype=np.float64)
    total_mass = np.asarray([row["total_mass"] for row in rows], dtype=np.float64)
    valid = np.isfinite(snr) & np.isfinite(match) & np.isfinite(total_mass)
    snr = snr[valid]
    match = match[valid]
    total_mass = total_mass[valid]

    if snr.size == 0:
        raise RuntimeError("No finite SNR/match pairs were available for the scatter plot")

    fig, ax = plt.subplots(figsize=(float(args.scatter_width), float(args.scatter_height)))

    cmap = plt.get_cmap(str(args.scatter_cmap))
    vmin = float(np.nanmin(total_mass)) if args.scatter_mass_min is None else float(args.scatter_mass_min)
    vmax = float(np.nanmax(total_mass)) if args.scatter_mass_max is None else float(args.scatter_mass_max)
    norm = mcolors.Normalize(vmin=vmin, vmax=vmax)

    sc = ax.scatter(
        snr,
        match,
        c=total_mass,
        cmap=cmap,
        norm=norm,
        s=float(args.scatter_size),
        alpha=float(args.scatter_alpha),
        edgecolors="none",
    )

    if bool(args.scatter_binned_median):
        edges = np.linspace(float(np.nanmin(snr)), float(np.nanmax(snr)), int(args.scatter_bins) + 1)
        centres = 0.5 * (edges[:-1] + edges[1:])
        medians = np.full(centres.shape, np.nan, dtype=np.float64)
        for i in range(centres.size):
            if i == centres.size - 1:
                mask = (snr >= edges[i]) & (snr <= edges[i + 1])
            else:
                mask = (snr >= edges[i]) & (snr < edges[i + 1])
            if np.any(mask):
                medians[i] = float(np.median(match[mask]))
        keep = np.isfinite(medians)
        ax.plot(centres[keep], medians[keep], lw=1.8, color="black", label="Binned median")
        ax.legend(frameon=False)

    title_line1 = f"Approximant test set: {approximant}"
    title_line2 = f"Baseline {str(args.training_approximant_label)}-trained model"
    ax.set_title(
        title_line1 + "\n" + title_line2,
        fontsize=float(args.scatter_title_size),
    )
    ax.set_xlabel(str(args.snr_label), fontsize=float(args.axis_label_size))
    ax.set_ylabel("Reconstruction match", fontsize=float(args.axis_label_size))
    ax.set_xlim(float(args.scatter_snr_min), float(args.scatter_snr_max))
    ax.set_ylim(float(args.scatter_match_min), float(args.scatter_match_max))
    ax.grid(True, ls=":", alpha=0.4)
    ax.margins(x=0.01)

    cbar = fig.colorbar(sc, ax=ax, pad=float(args.scatter_cbar_pad))
    cbar.set_label(r"Total mass ($M_\odot$)", fontsize=float(args.axis_label_size))

    fig.tight_layout()
    fig.savefig(outpath, dpi=int(args.dpi), bbox_inches="tight")
    plt.close(fig)

# -----------------------------------------------------------------------------
# Per-sample inference and evaluation
# -----------------------------------------------------------------------------

def run_one(
    h5: h5py.File,
    idx: int,
    model,
    diffusion,
    args_in: Dict[str, object],
    preproc: Dict[str, object],
    meta_mean: Optional[np.ndarray],
    meta_std: Optional[np.ndarray],
    scalar_keys: Sequence[str],
    device: torch.device,
    amp_enabled: bool,
    args: argparse.Namespace,
    keep_bundle: bool,
) -> Tuple[Dict[str, float], Optional[Dict[str, object]]]:
    set_seed(int(args.seed) + int(idx))

    noisy = np.asarray(h5["noisy"][idx], dtype=np.float64).reshape(-1)
    clean = np.asarray(h5["signal"][idx], dtype=np.float64).reshape(-1)
    noise = np.asarray(h5["noise"][idx], dtype=np.float64).reshape(-1) if "noise" in h5 else None
    times = np.asarray(h5["times"][idx], dtype=np.float64).reshape(-1) if "times" in h5 else None

    fs = float(h5.attrs.get("sampling_rate", 4096.0))
    f_low_attr = float(h5.attrs.get("f_lower", 20.0))
    f_low = safe_item(h5["psd_f_lower"][idx], f_low_attr) if "psd_f_lower" in h5 else f_low_attr

    m1 = safe_item(h5["mass1"][idx])
    m2 = safe_item(h5["mass2"][idx])
    snr_inj = safe_item(h5["snr"][idx])

    psd = build_psd(h5, idx, noisy.size, fs, f_low)
    pad_side = str(preproc.get("pad_side", "left"))
    mask = _load_mask_or_lengths(h5, idx, noisy.size, pad_side=pad_side)
    sl = _mask_to_slice(mask)

    noisy_sl = noisy[sl]
    clean_sl = clean[sl]
    noise_sl = noise[sl] if noise is not None else None
    times_sl = times[sl] if times is not None and times.size == noisy.size else np.arange(noisy_sl.size) / fs
    psd_sl = _interp_psd_to_length(psd, noisy_sl.size, fs)

    whiten_scale = str(preproc.get("whiten_scale", "none"))
    if whiten_scale not in ("none", "sqrt_4df"):
        whiten_scale = "none"

    noisy_w, _ = whiten_with_psd_safe(noisy_sl, psd_sl, fs=fs, f_low=f_low, scale=whiten_scale)
    clean_w, _ = whiten_with_psd_safe(clean_sl, psd_sl, fs=fs, f_low=f_low, scale=whiten_scale)
    noise_w = None
    if noise_sl is not None:
        noise_w, _ = whiten_with_psd_safe(noise_sl, psd_sl, fs=fs, f_low=f_low, scale=whiten_scale)

    sigma = sigma_from_data(noise_w, noisy_w, args.sigma_mode, args.sigma_fixed)
    clamp_val = float(args.clamp_inputs) if args.clamp_inputs is not None else float(args_in.get("clamp_inputs", 6.0))
    noisy_norm = np.clip(noisy_w / sigma, -clamp_val, clamp_val)

    y_t = torch.from_numpy(noisy_norm[None, None, :]).to(device).float()
    meta_dim = int(preproc.get("meta_dim", args_in.get("meta_dim", 0)))
    if meta_dim > 0:
        if meta_dim != 1:
            raise RuntimeError("This script supports the established f_median-only metadata path")
        f_median_raw, _ = _read_f_median_scalar(h5, idx, preferred_keys=scalar_keys)
        meta_vec = np.asarray([f_median_raw], dtype=np.float32)
        meta_vec = np.nan_to_num(meta_vec, nan=0.0, posinf=0.0, neginf=0.0)
        if meta_mean is not None and meta_std is not None:
            meta_vec = (meta_vec - meta_mean) / (meta_std + 1e-8)
        meta_t = torch.from_numpy(meta_vec[None]).to(device).float()
        meta_channel = meta_t.view(1, 1, 1).expand(-1, -1, noisy_norm.size)
        cond = torch.cat([y_t, meta_channel], dim=1)
    else:
        meta_t = None
        cond = y_t

    outputs: List[np.ndarray] = []
    for member in range(max(1, int(args.n_avg))):
        torch.manual_seed(int(args.seed) + int(idx) + member)
        np.random.seed(int(args.seed) + int(idx) + member)
        out = ddim_run_nocfg(
            model=model,
            diffusion=diffusion,
            cond=cond,
            meta=meta_t,
            steps=int(args.steps),
            t0=int(args.t0),
            device=device,
            init_mode=str(args.init),
            sigma_x0=float(args.sigma_x0),
            schedule=str(args.schedule),
            eta_lowt=float(args.eta_lowt),
            eta_tcut=int(args.eta_tcut),
            selfcond_ema=float(args.selfcond_ema),
            amp_enabled=amp_enabled,
        )
        outputs.append(np.asarray(out, dtype=np.float64))

    stack_norm = np.stack(outputs, axis=0)
    stack_w = stack_norm * sigma
    recon_w = stack_w.mean(axis=0)
    recon_td = unwhiten_with_psd_safe(recon_w, psd_sl, fs=fs, f_low=f_low, scale=whiten_scale)
    recon_td_ref = _blend_recon_with_noisy_on_killed_bins(recon_td, noisy_sl, psd_sl, fs, f_low)

    uncertainty_mode = _resolve_uncertainty_mode(str(args.uncertainty), stack_norm.shape[0])
    band_low = np.full(noisy_sl.shape, np.nan, dtype=np.float64)
    band_high = np.full(noisy_sl.shape, np.nan, dtype=np.float64)
    if uncertainty_mode != "none" and stack_norm.shape[0] >= 2:
        stack_td_ref = []
        for member_w in stack_w:
            member_td = unwhiten_with_psd_safe(member_w, psd_sl, fs=fs, f_low=f_low, scale=whiten_scale)
            member_ref = _blend_recon_with_noisy_on_killed_bins(member_td, noisy_sl, psd_sl, fs, f_low)
            stack_td_ref.append(np.asarray(member_ref, dtype=np.float64))
        stack_td_ref_arr = np.stack(stack_td_ref, axis=0)
        lo, hi = _compute_band_from_stack(
            stack_td_ref_arr,
            uncertainty_mode,
            float(args.unc_scale),
            float(args.unc_q_lo),
            float(args.unc_q_hi),
        )
        if lo is not None and hi is not None:
            band_low = lo
            band_high = hi

    if _pycbc_available():
        match_noisy = _pycbc_match(clean_sl, noisy_sl, psd_sl, fs, f_low, psd_mode=args.match_psd)
        match_recon = _pycbc_match(clean_sl, recon_td_ref, psd_sl, fs, f_low, psd_mode=args.match_psd)
    else:
        def corr(a: np.ndarray, b: np.ndarray) -> float:
            den = np.sqrt(np.dot(a, a) * np.dot(b, b))
            return float(np.dot(a, b) / den) if den > 0.0 else float("nan")

        match_noisy = corr(clean_sl, noisy_sl)
        match_recon = corr(clean_sl, recon_td_ref)

    row = {
        "idx": int(idx),
        "m1": float(m1),
        "m2": float(m2),
        "total_mass": float(m1 + m2),
        "mass_ratio": float(_mass_ratio_q(m1, m2)),
        "snr": float(snr_inj),
        "match_noisy": float(match_noisy),
        "match_recon": float(match_recon),
        "match_improvement": float(match_recon - match_noisy),
    }

    bundle = None
    if keep_bundle:
        bundle = {
            "idx": int(idx),
            "m1": float(m1),
            "m2": float(m2),
            "snr": float(snr_inj),
            "match_recon": float(match_recon),
            "times": np.asarray(times_sl, dtype=np.float64),
            "measurement": np.asarray(noisy_sl, dtype=np.float64),
            "clean": np.asarray(clean_sl, dtype=np.float64),
            "recon": np.asarray(recon_td_ref, dtype=np.float64),
            "band_low": np.asarray(band_low, dtype=np.float64),
            "band_high": np.asarray(band_high, dtype=np.float64),
        }

    return row, bundle


# -----------------------------------------------------------------------------
# Command-line interface
# -----------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        "Evaluate a swapped-approximant test set and make a 2 x 2 grid plus SNR-match scatter."
    )

    parser.add_argument("--ckpt", required=True, type=str)
    parser.add_argument("--data", required=True, type=str)
    parser.add_argument("--outdir", required=True, type=str)
    parser.add_argument("--eval-idxs", type=str, default=None, help="Indices used for the scatter; default is all samples.")
    parser.add_argument("--grid-idxs", type=str, required=True, help="Exactly four comma-separated indices for the 2 x 2 grid.")

    parser.add_argument("--approximant-label", type=str, default=None, help="Override the approximant title read from the H5 file.")
    parser.add_argument("--training-approximant-label", type=str, default="SEOBNRv4")
    parser.add_argument("--snr-label", "--snr_label", dest="snr_label", type=str, default="SNR")
    parser.add_argument(
        "--plot-mode",
        "--plot_mode",
        dest="plot_mode",
        choices=["all", "no-measurement", "clean-recon"],
        default="all",
        help="Grid contents: all traces; no-measurement hides the noisy measurement but keeps the uncertainty band; clean-recon shows only clean waveform and reconstruction.",
    )

    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--t0", type=int, default=800)
    parser.add_argument("--schedule", choices=["linear", "cosine"], default="cosine")
    parser.add_argument("--init", choices=["noise", "y2t"], default="y2t")
    parser.add_argument("--sigma-x0", "--sigma_x0", dest="sigma_x0", type=float, default=1.0)
    parser.add_argument("--n-avg", "--n_avg", dest="n_avg", type=int, default=16)
    parser.add_argument("--selfcond-ema", "--selfcond_ema", dest="selfcond_ema", type=float, default=0.95)
    parser.add_argument("--eta-lowt", "--eta_lowt", dest="eta_lowt", type=float, default=0.0)
    parser.add_argument("--eta-tcut", "--eta_tcut", dest="eta_tcut", type=int, default=100)
    parser.add_argument("--sigma-mode", "--sigma_mode", dest="sigma_mode", choices=["std", "mad", "fixed"], default="std")
    parser.add_argument("--sigma-fixed", "--sigma_fixed", dest="sigma_fixed", type=float, default=1.0)
    parser.add_argument("--clamp-inputs", "--clamp_inputs", dest="clamp_inputs", type=float, default=None)
    parser.add_argument("--uncertainty", choices=["none", "auto", "std", "quantile", "envelope"], default="envelope")
    parser.add_argument("--unc-scale", "--unc_scale", dest="unc_scale", type=float, default=1.0)
    parser.add_argument("--unc-q-lo", "--unc_q_lo", dest="unc_q_lo", type=float, default=0.05)
    parser.add_argument("--unc-q-hi", "--unc_q_hi", dest="unc_q_hi", type=float, default=0.95)
    parser.add_argument("--match-psd", "--match_psd", dest="match_psd", choices=["dataset", "aligo"], default="dataset")
    parser.add_argument("--meta-stats", "--meta_stats", dest="meta_stats", type=str, default=None)
    parser.add_argument("--device", type=str, default=None, choices=["cuda", "cpu"])
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-tqdm", "--no_tqdm", dest="no_tqdm", action="store_true")

    parser.add_argument("--grid-width", type=float, default=14.0)
    parser.add_argument("--grid-height", type=float, default=8.0)
    parser.add_argument("--grid-title-size", type=float, default=16.0)
    parser.add_argument("--grid-title-y", type=float, default=0.945)
    parser.add_argument("--panel-title-size", type=float, default=10.5)
    parser.add_argument("--panel-labels", type=str, default="(a),(b),(c),(d)")
    parser.add_argument("--panel-label-size", type=float, default=12.0)
    parser.add_argument("--panel-label-x", type=float, default=0.015)
    parser.add_argument("--panel-label-y", type=float, default=0.97)
    parser.add_argument("--axis-label-size", type=float, default=11.0)
    parser.add_argument("--legend-size", type=float, default=9.5)
    parser.add_argument("--legend-location", type=str, default="lower center")
    parser.add_argument("--legend-columns", type=int, default=4)
    parser.add_argument("--legend-bbox-y", type=float, default=0.015)
    parser.add_argument("--grid-left", type=float, default=0.065)
    parser.add_argument("--grid-right", type=float, default=0.99)
    parser.add_argument("--grid-bottom", type=float, default=0.10)
    parser.add_argument("--grid-top", type=float, default=0.86)
    parser.add_argument("--grid-wspace", type=float, default=0.11)
    parser.add_argument("--grid-hspace", type=float, default=0.28)
    parser.add_argument("--share-x", action="store_true", default=True)
    parser.add_argument("--no-share-x", dest="share_x", action="store_false")
    parser.add_argument("--share-y", action="store_true", default=False)
    parser.add_argument("--xlim-min", type=float, default=-1.0)
    parser.add_argument("--xlim-max", type=float, default=0.05)
    parser.add_argument("--measurement-lw", type=float, default=1.0)
    parser.add_argument("--measurement-alpha", type=float, default=0.65)
    parser.add_argument("--band-alpha", type=float, default=0.30)
    parser.add_argument("--recon-lw", type=float, default=1.6)
    parser.add_argument("--clean-lw", type=float, default=1.0)
    parser.add_argument("--clean-alpha", type=float, default=0.85)

    parser.add_argument("--scatter-width", type=float, default=8.5)
    parser.add_argument("--scatter-height", type=float, default=5.2)
    parser.add_argument("--scatter-title-size", type=float, default=13.0)
    parser.add_argument("--scatter-size", type=float, default=28.0)
    parser.add_argument("--scatter-alpha", type=float, default=0.85)
    parser.add_argument("--scatter-cmap", type=str, default="viridis")
    parser.add_argument("--scatter-mass-min", type=float, default=None)
    parser.add_argument("--scatter-mass-max", type=float, default=None)
    parser.add_argument("--scatter-cbar-pad", type=float, default=0.02)
    parser.add_argument("--scatter-snr-min", type=float, default=5.0)
    parser.add_argument("--scatter-snr-max", type=float, default=30.0)
    parser.add_argument("--scatter-match-min", type=float, default=0.0)
    parser.add_argument("--scatter-match-max", type=float, default=1.0)
    parser.add_argument("--scatter-binned-median", action="store_true")
    parser.add_argument("--scatter-bins", type=int, default=10)

    parser.add_argument("--grid-filename", type=str, default="approximant_reconstruction_grid_2x2.png")
    parser.add_argument("--scatter-filename", type=str, default="match_against_snr.png")
    parser.add_argument("--skip-scatter", action="store_true", help="Only evaluate/plot the reconstruction grid unless --eval-idxs is also provided.")
    parser.add_argument("--dpi", type=int, default=220)

    args = parser.parse_args()
    args.plot_mode = normalise_plot_mode(args.plot_mode)
    args.ckpt = resolve_path(args.ckpt)
    args.data = resolve_path(args.data)
    args.outdir = resolve_path(args.outdir)
    if args.meta_stats is not None:
        args.meta_stats = resolve_path(args.meta_stats)
    return args


# -----------------------------------------------------------------------------
# Evaluation workflow
# -----------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    ensure_dir(args.outdir)
    bundle_dir = os.path.join(args.outdir, "grid_bundles")
    ensure_dir(bundle_dir)

    metrics_csv = os.path.join(args.outdir, "metrics_all.csv")
    grid_path = os.path.join(args.outdir, args.grid_filename)
    scatter_path = os.path.join(args.outdir, args.scatter_filename)

    if (not args.resume) and os.path.exists(metrics_csv):
        os.remove(metrics_csv)

    grid_idxs = parse_int_list(args.grid_idxs)
    if grid_idxs is None or len(grid_idxs) != 4:
        raise ValueError("--grid-idxs must contain exactly four indices")
    if len(set(grid_idxs)) != 4:
        raise ValueError("--grid-idxs contains duplicate indices")

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    amp_enabled = bool(args.amp and device.type == "cuda")

    print("[model] loading checkpoint", flush=True)
    ckpt = torch.load(args.ckpt, map_location=device)
    model, args_in, meta_dim_ckpt = build_model_from_ckpt(ckpt, device)
    T = int(args_in.get("T", ckpt.get("preproc_contract", {}).get("T", 1000)))
    diffusion = CustomDiffusion(T=T, device=str(device))
    preproc = ckpt.get("preproc_contract", {}) or {}

    meta_mean = None
    meta_std = None
    stats_path = _find_meta_stats_path(args.ckpt, args.meta_stats)
    meta_dim = int(preproc.get("meta_dim", meta_dim_ckpt))
    if meta_dim > 0 and stats_path and os.path.exists(stats_path):
        stats = np.load(stats_path, allow_pickle=True)
        meta_mean = np.asarray(stats["mean"], dtype=np.float32).reshape(-1)
        meta_std = np.asarray(stats["std"], dtype=np.float32).reshape(-1)
        if meta_mean.size != meta_dim or meta_std.size != meta_dim:
            meta_mean = None
            meta_std = None
    scalar_keys = list(preproc.get("meta_scalar_keys", []))

    completed = load_completed_metrics(metrics_csv) if args.resume else {}

    with h5py.File(args.data, "r") as h5:
        n_total = int(h5["noisy"].shape[0])
        eval_idxs = parse_int_list(args.eval_idxs)
        if eval_idxs is None:
            if bool(args.skip_scatter):
                eval_idxs = list(grid_idxs)
            else:
                eval_idxs = list(range(n_total))
        eval_idxs = [idx for idx in eval_idxs if 0 <= idx < n_total]
        for idx in grid_idxs:
            if idx < 0 or idx >= n_total:
                raise IndexError("Grid index %d is outside dataset range [0, %d)" % (idx, n_total))
            if idx not in eval_idxs:
                eval_idxs.append(idx)

        approximant = args.approximant_label
        if approximant is None:
            approximant = decode_h5_text(h5.attrs.get("approximant", "Unknown"))

        pending: List[int] = []
        for idx in eval_idxs:
            bundle_path = os.path.join(bundle_dir, "idx_%d.npz" % idx)
            needs_bundle = idx in grid_idxs and not os.path.exists(bundle_path)
            if idx not in completed or needs_bundle:
                pending.append(idx)

        iterator: Iterable[int]
        if tqdm is not None and not args.no_tqdm:
            iterator = tqdm(pending, total=len(pending), desc="swapped approximant", dynamic_ncols=True)
        else:
            iterator = pending

        start = time.time()
        for idx in iterator:
            row, bundle = run_one(
                h5=h5,
                idx=idx,
                model=model,
                diffusion=diffusion,
                args_in=args_in,
                preproc=preproc,
                meta_mean=meta_mean,
                meta_std=meta_std,
                scalar_keys=scalar_keys,
                device=device,
                amp_enabled=amp_enabled,
                args=args,
                keep_bundle=(idx in grid_idxs),
            )

            # Fresh runs append each metric row once; resumed rows are refreshed in memory.
            if idx not in completed:
                append_csv_row(metrics_csv, row)
            else:
                completed[idx] = row

            if bundle is not None:
                save_grid_bundle(os.path.join(bundle_dir, "idx_%d.npz" % idx), bundle)

        print("[done] inference completed in %.2fs" % (time.time() - start), flush=True)

    rows = load_metrics_table(metrics_csv)
    if len(rows) == 0:
        raise RuntimeError("No metrics were produced")

    bundles = [load_grid_bundle(os.path.join(bundle_dir, "idx_%d.npz" % idx)) for idx in grid_idxs]
    plot_grid(bundles, grid_path, approximant, args)
    if not bool(args.skip_scatter):
        plot_scatter(rows, scatter_path, approximant, args)

    run_config = {
        "checkpoint": args.ckpt,
        "data": args.data,
        "approximant": approximant,
        "training_approximant_label": args.training_approximant_label,
        "snr_label": args.snr_label,
        "plot_mode": args.plot_mode,
        "grid_indices": grid_idxs,
        "evaluated_indices": len(rows),
        "skip_scatter": bool(args.skip_scatter),
        "inference": {
            "steps": args.steps,
            "t0": args.t0,
            "schedule": args.schedule,
            "init": args.init,
            "n_avg": args.n_avg,
            "selfcond_ema": args.selfcond_ema,
            "uncertainty": args.uncertainty,
            "sigma_mode": args.sigma_mode,
            "match_psd": args.match_psd,
            "seed": args.seed,
        },
        "outputs": {
            "metrics_csv": metrics_csv,
            "grid": grid_path,
            "scatter": None if bool(args.skip_scatter) else scatter_path,
        },
    }
    with open(os.path.join(args.outdir, "run_config.json"), "w") as handle:
        json.dump(run_config, handle, indent=2)

    print("[out] %s" % metrics_csv, flush=True)
    print("[out] %s" % grid_path, flush=True)
    if not bool(args.skip_scatter):
        print("[out] %s" % scatter_path, flush=True)


if __name__ == "__main__":
    main()

