#!/usr/bin/env python3
"""Evaluate an ET-B noise test set and make reconstruction summary figures.

The publication-facing default is ET-B PSD-whitened strain so that the noisy
measurement, clean target, diffusion reconstruction and uncertainty are all
shown in the same detector-weighted representation used by the inference
pipeline before per-sample normalisation.


This script is intentionally separate from swapping_approximant.py. It reuses the
established diffusion inference and preprocessing path, but labels the experiment
as an ET-B PSD/noise-domain test rather than an approximant swap.

Outputs:
  1. A configurable 2 x 2 or 3 x 3 reconstruction grid for selected indices.
  2. Optional scatter plot of reconstruction match against injected SNR.
  3. A CSV containing metrics for the evaluated samples.

The reconstruction match uses a zero-padded PSD-weighted linear time-shift and
phase maximisation, avoiding cyclic-correlation artefacts on short snapshots.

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
    "snr_et_full",
    "snr_et_snapshot",
    "snr_aligo_equivalent_full",
    "snr_aligo_equivalent_snapshot",
    "snr_et_to_aligo_ratio_full",
    "snr_et_to_aligo_ratio_snapshot",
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


def parse_float_list(value: Optional[str]) -> Optional[List[float]]:
    if value is None:
        return None
    parts = [part.strip() for part in str(value).split(",") if part.strip()]
    if not parts:
        return None
    return [float(part) for part in parts]


def safe_item(value, default=np.nan) -> float:
    try:
        return float(np.asarray(value).item())
    except Exception:
        return float(default)


def optional_h5_scalar(h5: h5py.File, key: str, idx: int, default=np.nan) -> float:
    """Read an optional scalar dataset without changing legacy-dataset support."""
    if key not in h5:
        return float(default)
    return safe_item(h5[key][idx], default)


def _first_finite(*values: float) -> float:
    for value in values:
        try:
            number = float(value)
        except Exception:
            continue
        if np.isfinite(number):
            return number
    return float("nan")


def snr_key(domain: str, scope: str) -> str:
    domain = str(domain).lower().strip()
    scope = str(scope).lower().strip()
    if domain == "et":
        return "snr_et_snapshot" if scope == "snapshot" else "snr_et_full"
    if domain == "aligo":
        return "snr_aligo_equivalent_snapshot" if scope == "snapshot" else "snr_aligo_equivalent_full"
    raise ValueError("SNR domain must be 'et' or 'aligo'")


def automatic_snr_label(domain: str, scope: str) -> str:
    domain = str(domain).lower().strip()
    if domain == "et":
        return "ET-B SNR"
    return "aLIGO-eq SNR"


def display_snr_value(container: Dict[str, object], domain: str, scope: str) -> float:
    """Get the requested SNR value, retaining sensible ET legacy fallbacks."""
    key = snr_key(domain, scope)
    value = container.get(key, float("nan"))
    if domain == "et" and scope == "full":
        return _first_finite(value, container.get("snr", float("nan")))
    if domain == "et" and scope == "snapshot":
        return _first_finite(value, container.get("snr_et_full", float("nan")), container.get("snr", float("nan")))
    return _first_finite(value)


def decode_h5_text(value) -> str:
    if isinstance(value, (bytes, np.bytes_)):
        return value.decode("utf-8", errors="ignore")
    return str(value)


def normalise_plot_space(value: str) -> str:
    space = str(value).lower().strip().replace("_", "-")
    if space == "normalized-whitened":
        space = "normalised-whitened"
    if space not in ("raw", "whitened", "normalised-whitened"):
        raise ValueError("plot_space must be raw, whitened, or normalised-whitened")
    return space


def plot_space_ylabel(value: str) -> str:
    space = normalise_plot_space(value)
    if space == "raw":
        return "Strain"
    if space == "whitened":
        return "Whitened strain"
    return "Normalised whitened strain"


def clean_waveform_label(value: str) -> str:
    """Return a clean-waveform legend label matching the plotted space."""
    space = normalise_plot_space(value)
    if space == "whitened":
        return "Whitened clean waveform"
    if space == "normalised-whitened":
        return "Normalised whitened clean waveform"
    return "Clean waveform"


def resolve_noise_label(h5: h5py.File, override: Optional[str] = None) -> str:
    if override is not None and str(override).strip():
        return str(override).strip()

    psd_kind = decode_h5_text(h5.attrs.get("psd_model_kind", "")).strip()
    if psd_kind:
        return psd_kind

    detector_mode = decode_h5_text(h5.attrs.get("detector_mode", "")).strip()
    if detector_mode:
        return "%s noise" % detector_mode.upper()

    return "Dataset noise"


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



# -----------------------------------------------------------------------------
# PSD handling and reconstruction match
# -----------------------------------------------------------------------------

def psd_weighted_linear_match(
    clean: np.ndarray,
    other: np.ndarray,
    psd_values: np.ndarray,
    fs: float,
    f_low: float,
) -> float:
    """PSD-weighted match maximised over linear time shift and phase.

    The short fixed-length ET snapshots can give misleading results through a
    cyclic correlation path.  This implementation zero-pads to at least
    ``2*N - 1`` samples, so the FFT correlation represents a linear time-shift
    search.  The magnitude of the complex analytic correlation maximises over
    phase.
    """
    a = np.asarray(clean, dtype=np.float64).reshape(-1)
    b = np.asarray(other, dtype=np.float64).reshape(-1)
    n = min(a.size, b.size)
    if n < 8:
        return float("nan")

    a = np.ascontiguousarray(a[:n], dtype=np.float64)
    b = np.ascontiguousarray(b[:n], dtype=np.float64)

    p_native = _interp_psd_to_length(psd_values, n, fs)
    p_native = np.asarray(p_native, dtype=np.float64).reshape(-1)
    expected_native = n // 2 + 1
    if p_native.size != expected_native:
        raise RuntimeError(
            "native PSD length mismatch: got %d, expected %d"
            % (p_native.size, expected_native)
        )

    linear_length = 2 * n - 1
    nfft = 1 << int(linear_length - 1).bit_length()

    f_native = np.fft.rfftfreq(n, d=1.0 / float(fs))
    f_fft = np.fft.rfftfreq(nfft, d=1.0 / float(fs))
    p_fft = np.interp(
        f_fft,
        f_native,
        p_native,
        left=p_native[0],
        right=p_native[-1],
    )

    valid = np.isfinite(p_fft) & (p_fft > 0.0) & (f_fft >= float(f_low))
    if not np.any(valid):
        return float("nan")

    valid_values = p_fft[valid]
    floor = max(
        float(np.min(valid_values)) * 1e-12,
        np.finfo(np.float64).tiny,
    )
    p_safe = np.where(np.isfinite(p_fft) & (p_fft > 0.0), p_fft, floor)
    p_safe = np.maximum(p_safe, floor)

    A = np.fft.rfft(a, n=nfft)
    B = np.fft.rfft(b, n=nfft)

    auto_a = float(np.sum((np.abs(A[valid]) ** 2) / p_safe[valid]))
    auto_b = float(np.sum((np.abs(B[valid]) ** 2) / p_safe[valid]))
    if (
        not np.isfinite(auto_a)
        or not np.isfinite(auto_b)
        or auto_a <= 0.0
        or auto_b <= 0.0
    ):
        return float("nan")

    cross_full = np.zeros(nfft, dtype=np.complex128)
    positive = np.flatnonzero(valid)
    cross_full[positive] = (
        np.conjugate(A[positive]) * B[positive] / p_safe[positive]
    )

    correlation = np.fft.ifft(cross_full, n=nfft) * float(nfft)
    value = float(np.max(np.abs(correlation)) / np.sqrt(auto_a * auto_b))
    if not np.isfinite(value):
        return float("nan")
    return float(np.clip(value, 0.0, 1.0))


def match_psd_for_row(
    dataset_psd: np.ndarray,
    length: int,
    fs: float,
    f_low: float,
    mode: str,
) -> np.ndarray:
    """Return the PSD used only for evaluation of the reconstruction match."""
    if str(mode).lower().strip() == "dataset":
        return _interp_psd_to_length(dataset_psd, length, fs)

    if str(mode).lower().strip() == "aligo":
        from pycbc.psd import aLIGOZeroDetHighPower

        df = float(fs) / float(length)
        return np.asarray(
            aLIGOZeroDetHighPower(length // 2 + 1, df, float(f_low)),
            dtype=np.float64,
        )

    raise ValueError("match PSD mode must be 'dataset' or 'aligo'")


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

def panel_title(bundle: Dict[str, object], args: argparse.Namespace) -> str:
    m1 = float(bundle["m1"])
    m2 = float(bundle["m2"])
    match = float(bundle["match_recon"])
    total_mass = float(m1 + m2)
    q = float(_mass_ratio_q(m1, m2))
    scope = str(args.snr_equivalent_scope)
    display = str(getattr(args, "snr_display_effective", args.snr_display))
    title_layout = str(getattr(args, "title_layout", "panel")).lower().strip()

    mass_line = r"$M_{\mathrm{tot}}=%.1f\,M_{\odot}$, $q=%.2f$" % (total_mass, q)

    if title_layout == "shared-column-et":
        if display in ("both", "aligo"):
            aligo_snr = display_snr_value(bundle, "aligo", scope)
            if np.isfinite(aligo_snr):
                return mass_line + "\n%s = %.3f, match = %.3f" % (
                    automatic_snr_label("aligo", scope),
                    aligo_snr,
                    match,
                )
        return mass_line + "\nmatch = %.3f" % match

    if display == "both":
        et_snr = display_snr_value(bundle, "et", scope)
        aligo_snr = display_snr_value(bundle, "aligo", scope)
        snr_line = "%s = %.1f, %s = %.3f" % (
            automatic_snr_label("et", scope),
            et_snr,
            automatic_snr_label("aligo", scope),
            aligo_snr,
        )
        return mass_line + "\n" + snr_line + "\nmatch = %.3f" % match

    domain = "aligo" if display == "aligo" else "et"
    snr = display_snr_value(bundle, domain, scope)
    custom_label = getattr(args, "snr_label", None)
    label = str(custom_label).strip() if custom_label is not None and str(custom_label).strip() else automatic_snr_label(domain, scope)
    return mass_line + "\n%s = %.1f, match = %.3f" % (label, snr, match)


def column_header_title(bundle: Dict[str, object], args: argparse.Namespace) -> str:
    scope = str(args.snr_equivalent_scope)
    et_snr = display_snr_value(bundle, "et", scope)
    return "%s = %.1f" % (automatic_snr_label("et", scope), et_snr)

def save_grid_bundle(path: str, bundle: Dict[str, object]) -> None:
    np.savez_compressed(
        path,
        idx=np.int64(bundle["idx"]),
        m1=np.float64(bundle["m1"]),
        m2=np.float64(bundle["m2"]),
        snr=np.float64(bundle["snr"]),
        snr_et_full=np.float64(bundle.get("snr_et_full", bundle["snr"])),
        snr_et_snapshot=np.float64(bundle.get("snr_et_snapshot", np.nan)),
        snr_aligo_equivalent_full=np.float64(bundle.get("snr_aligo_equivalent_full", np.nan)),
        snr_aligo_equivalent_snapshot=np.float64(bundle.get("snr_aligo_equivalent_snapshot", np.nan)),
        snr_et_to_aligo_ratio_full=np.float64(bundle.get("snr_et_to_aligo_ratio_full", np.nan)),
        snr_et_to_aligo_ratio_snapshot=np.float64(bundle.get("snr_et_to_aligo_ratio_snapshot", np.nan)),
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

    def npz_float(key: str, default=np.nan) -> float:
        if key not in data.files:
            return float(default)
        return float(data[key])

    snr_legacy = float(data["snr"])
    return {
        "idx": int(data["idx"]),
        "m1": float(data["m1"]),
        "m2": float(data["m2"]),
        "snr": snr_legacy,
        "snr_et_full": npz_float("snr_et_full", snr_legacy),
        "snr_et_snapshot": npz_float("snr_et_snapshot"),
        "snr_aligo_equivalent_full": npz_float("snr_aligo_equivalent_full"),
        "snr_aligo_equivalent_snapshot": npz_float("snr_aligo_equivalent_snapshot"),
        "snr_et_to_aligo_ratio_full": npz_float("snr_et_to_aligo_ratio_full"),
        "snr_et_to_aligo_ratio_snapshot": npz_float("snr_et_to_aligo_ratio_snapshot"),
        "match_recon": float(data["match_recon"]),
        "times": np.asarray(data["times"], dtype=np.float64),
        "measurement": np.asarray(data["measurement"], dtype=np.float64),
        "clean": np.asarray(data["clean"], dtype=np.float64),
        "recon": np.asarray(data["recon"], dtype=np.float64),
        "band_low": np.asarray(data["band_low"], dtype=np.float64),
        "band_high": np.asarray(data["band_high"], dtype=np.float64),
    }


def _default_panel_labels(n: int) -> List[str]:
    roman = ["i)", "ii)", "iii)", "iv)", "v)", "vi)", "vii)", "viii)", "ix)"]
    if int(n) <= len(roman):
        return roman[: int(n)]
    return ["(%s)" % chr(ord("a") + i) for i in range(int(n))]


# -----------------------------------------------------------------------------
# Reconstruction grid and scatter plotting
# -----------------------------------------------------------------------------

def plot_grid(
    bundles: Sequence[Dict[str, object]],
    outpath: str,
    noise_label: str,
    args: argparse.Namespace,
) -> None:
    """Render the reconstruction grid with a dedicated title band per panel.

    The two-line mass/q + match metadata used to be drawn with ``Axes.set_title``.
    In a wide 3x3 publication layout those titles competed directly with the row
    spacing and could be visually crushed between adjacent axes.  Each panel now
    owns a small, axis-free title band above the waveform axes.  This keeps the
    overall figure compact while guaranteeing that panel metadata never overlaps
    a neighbouring row.
    """
    layout = str(getattr(args, "grid_layout", "2x2")).lower().strip()
    if layout == "2x2":
        nrows, ncols = 2, 2
    elif layout == "3x3":
        nrows, ncols = 3, 3
    else:
        raise ValueError("grid_layout must be '2x2' or '3x3'")

    expected = int(nrows * ncols)
    if len(bundles) != expected:
        raise ValueError(
            "The %s grid requires exactly %d indices, got %d"
            % (layout, expected, len(bundles))
        )

    labels = parse_str_list(args.panel_labels)
    if len(labels) == 0:
        labels = _default_panel_labels(expected)
    while len(labels) < expected:
        labels.extend(_default_panel_labels(expected)[len(labels):])
    labels = labels[:expected]

    fig = plt.figure(figsize=(float(args.grid_width), float(args.grid_height)))
    outer = fig.add_gridspec(
        nrows,
        ncols,
        left=float(args.grid_left),
        right=float(args.grid_right),
        bottom=float(args.grid_bottom),
        top=float(args.grid_top),
        wspace=float(args.grid_wspace),
        hspace=float(args.grid_hspace),
    )

    axes = np.empty((nrows, ncols), dtype=object)
    title_axes = np.empty((nrows, ncols), dtype=object)

    handles = None
    legend_labels = None
    plot_mode = str(args.plot_mode)
    show_measurement = plot_mode == "all"
    show_uncertainty = plot_mode in ("all", "clean-recon-uncertainty")

    first_ax = None
    band_ratio = max(0.05, float(args.panel_title_band_ratio))

    for panel_idx, bundle in enumerate(bundles):
        row_idx = panel_idx // ncols
        col_idx = panel_idx % ncols

        # Reserve a separate metadata band above each waveform panel.
        cell = outer[row_idx, col_idx].subgridspec(
            2,
            1,
            height_ratios=[band_ratio, 1.0],
            hspace=0.0,
        )

        title_ax = fig.add_subplot(cell[0, 0])
        title_ax.set_axis_off()
        title_ax.text(
            0.5,
            0.56,
            panel_title(bundle, args),
            ha="center",
            va="center",
            fontsize=float(args.panel_title_size),
            transform=title_ax.transAxes,
        )
        title_axes[row_idx, col_idx] = title_ax

        sharex_ax = first_ax if bool(args.share_x) and first_ax is not None else None
        sharey_ax = first_ax if bool(args.share_y) and first_ax is not None else None
        ax = fig.add_subplot(cell[1, 0], sharex=sharex_ax, sharey=sharey_ax)
        if first_ax is None:
            first_ax = ax
        axes[row_idx, col_idx] = ax

        x = np.asarray(bundle["times"], dtype=np.float64)
        measurement = np.asarray(bundle["measurement"], dtype=np.float64)
        clean = np.asarray(bundle["clean"], dtype=np.float64)
        recon = np.asarray(bundle["recon"], dtype=np.float64)
        lo = np.asarray(bundle["band_low"], dtype=np.float64)
        hi = np.asarray(bundle["band_high"], dtype=np.float64)

        if show_measurement:
            ax.plot(
                x,
                measurement,
                lw=float(args.measurement_lw),
                alpha=float(args.measurement_alpha),
                color="tab:green",
                label="Measurement",
                zorder=1,
            )

        if show_uncertainty:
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
            label=clean_waveform_label(getattr(args, "plot_space", "whitened")),
            zorder=5,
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

        if col_idx == 0:
            ax.set_ylabel(
                plot_space_ylabel(getattr(args, "plot_space", "raw")),
                fontsize=float(args.axis_label_size),
            )
        if row_idx == nrows - 1:
            ax.set_xlabel("Time (s)", fontsize=float(args.axis_label_size))
        elif bool(args.share_x):
            ax.tick_params(labelbottom=False)

        if handles is None:
            handles, legend_labels = ax.get_legend_handles_labels()

    fig.suptitle(
        "Noise model: %s" % noise_label,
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

    title_layout = str(getattr(args, "title_layout", "panel")).lower().strip()
    if title_layout == "shared-column-et":
        scope = str(args.snr_equivalent_scope)
        target_labels = getattr(args, "column_et_snr_labels", None)

        for col_idx in range(ncols):
            column_bundles = [bundles[row_idx * ncols + col_idx] for row_idx in range(nrows)]
            et_values = np.asarray(
                [display_snr_value(bundle, "et", scope) for bundle in column_bundles],
                dtype=np.float64,
            )
            finite = et_values[np.isfinite(et_values)]
            if finite.size == 0:
                raise ValueError(
                    "Cannot create shared ET column headers because the ET SNR values are missing."
                )

            if target_labels is not None:
                target = float(target_labels[col_idx])
                if np.isclose(target, round(target), atol=1e-9):
                    target_text = str(int(round(target)))
                else:
                    target_text = ("%.2f" % target).rstrip("0").rstrip(".")
                header = "ET-B SNR \u2248 %s" % target_text
            else:
                representative = float(np.mean(finite))
                if np.allclose(finite, representative, rtol=1e-6, atol=1e-6):
                    header = "ET-B SNR = %.1f" % representative
                else:
                    header = "ET-B SNR \u2248 %.1f" % representative

            # Position the shared column header relative to the top title band.
            bbox = title_axes[0, col_idx].get_position()
            x_center = 0.5 * (bbox.x0 + bbox.x1)
            y_text = bbox.y1 + float(args.column_header_y_offset)
            fig.text(
                x_center,
                y_text,
                header,
                ha="center",
                va="bottom",
                fontsize=float(args.column_header_size),
                fontweight="bold",
            )

    fig.savefig(outpath, dpi=int(args.dpi), bbox_inches="tight")
    plt.close(fig)

def plot_scatter(
    rows: Sequence[Dict[str, float]],
    outpath: str,
    noise_label: str,
    args: argparse.Namespace,
) -> None:
    scope = str(args.snr_equivalent_scope)
    domain = str(getattr(args, "scatter_snr_domain_effective", args.scatter_snr_domain or "et"))
    snr = np.asarray([display_snr_value(row, domain, scope) for row in rows], dtype=np.float64)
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

    title_line1 = f"Noise-domain test set: {noise_label}"
    title_line2 = f"Baseline {str(args.training_noise_label)}-trained model"
    ax.set_title(
        title_line1 + "\n" + title_line2,
        fontsize=float(args.scatter_title_size),
    )
    custom_label = getattr(args, "snr_label", None)
    if custom_label is not None and str(custom_label).strip():
        scatter_label = str(custom_label).strip()
    else:
        scatter_label = automatic_snr_label(domain, scope)
    ax.set_xlabel(scatter_label, fontsize=float(args.axis_label_size))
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
    if "snr_target_full" in h5:
        snr_inj = safe_item(h5["snr_target_full"][idx])
    elif "snr_achieved_full" in h5:
        snr_inj = safe_item(h5["snr_achieved_full"][idx])
    else:
        snr_inj = safe_item(h5["snr"][idx])

    snr_et_full = float(snr_inj)
    snr_et_snapshot = optional_h5_scalar(h5, "snr_achieved_snapshot", idx)
    snr_aligo_equivalent_full = optional_h5_scalar(h5, "snr_aligo_equivalent_full", idx)
    snr_aligo_equivalent_snapshot = optional_h5_scalar(h5, "snr_aligo_equivalent_snapshot", idx)
    snr_et_to_aligo_ratio_full = optional_h5_scalar(h5, "snr_et_to_aligo_ratio_full", idx)
    snr_et_to_aligo_ratio_snapshot = optional_h5_scalar(h5, "snr_et_to_aligo_ratio_snapshot", idx)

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

    # Retain the exact inverse transform so raw-space diagnostic plots remain
    # available; publication-facing reconstruction grids use whitened strain.
    recon_td = unwhiten_with_psd_safe(recon_w, psd_sl, fs=fs, f_low=f_low, scale=whiten_scale)
    recon_td_ref = np.asarray(recon_td, dtype=np.float64)

    uncertainty_mode = _resolve_uncertainty_mode(str(args.uncertainty), stack_norm.shape[0])

    # Compute raw-space uncertainty only for optional diagnostic plots.
    band_low_raw = np.full(noisy_sl.shape, np.nan, dtype=np.float64)
    band_high_raw = np.full(noisy_sl.shape, np.nan, dtype=np.float64)
    if uncertainty_mode != "none" and stack_norm.shape[0] >= 2:
        stack_td = []
        for member_w in stack_w:
            member_td = unwhiten_with_psd_safe(member_w, psd_sl, fs=fs, f_low=f_low, scale=whiten_scale)
            stack_td.append(np.asarray(member_td, dtype=np.float64))
        lo, hi = _compute_band_from_stack(
            np.stack(stack_td, axis=0),
            uncertainty_mode,
            float(args.unc_scale),
            float(args.unc_q_lo),
            float(args.unc_q_hi),
        )
        if lo is not None and hi is not None:
            band_low_raw = np.asarray(lo, dtype=np.float64)
            band_high_raw = np.asarray(hi, dtype=np.float64)

    psd_match = match_psd_for_row(
        dataset_psd=psd_sl,
        length=clean_sl.size,
        fs=fs,
        f_low=f_low,
        mode=args.match_psd,
    )
    match_noisy = psd_weighted_linear_match(clean_sl, noisy_sl, psd_match, fs, f_low)
    match_recon = psd_weighted_linear_match(clean_sl, recon_td_ref, psd_match, fs, f_low)

    row = {
        "idx": int(idx),
        "m1": float(m1),
        "m2": float(m2),
        "total_mass": float(m1 + m2),
        "mass_ratio": float(_mass_ratio_q(m1, m2)),
        "snr": float(snr_inj),
        "snr_et_full": float(snr_et_full),
        "snr_et_snapshot": float(snr_et_snapshot),
        "snr_aligo_equivalent_full": float(snr_aligo_equivalent_full),
        "snr_aligo_equivalent_snapshot": float(snr_aligo_equivalent_snapshot),
        "snr_et_to_aligo_ratio_full": float(snr_et_to_aligo_ratio_full),
        "snr_et_to_aligo_ratio_snapshot": float(snr_et_to_aligo_ratio_snapshot),
        "match_noisy": float(match_noisy),
        "match_recon": float(match_recon),
        "match_improvement": float(match_recon - match_noisy),
    }

    bundle = None
    if keep_bundle:
        plot_space = normalise_plot_space(getattr(args, "plot_space", "whitened"))

        if plot_space == "raw":
            measurement_plot = np.asarray(noisy_sl, dtype=np.float64)
            clean_plot = np.asarray(clean_sl, dtype=np.float64)
            recon_plot = np.asarray(recon_td_ref, dtype=np.float64)
            band_low_plot = np.asarray(band_low_raw, dtype=np.float64)
            band_high_plot = np.asarray(band_high_raw, dtype=np.float64)
        elif plot_space == "whitened":
            measurement_plot = np.asarray(noisy_w, dtype=np.float64)
            clean_plot = np.asarray(clean_w, dtype=np.float64)
            recon_plot = np.asarray(recon_w, dtype=np.float64)
            band_low_plot = np.full(noisy_w.shape, np.nan, dtype=np.float64)
            band_high_plot = np.full(noisy_w.shape, np.nan, dtype=np.float64)
            if uncertainty_mode != "none" and stack_w.shape[0] >= 2:
                lo_w, hi_w = _compute_band_from_stack(
                    stack_w,
                    uncertainty_mode,
                    float(args.unc_scale),
                    float(args.unc_q_lo),
                    float(args.unc_q_hi),
                )
                if lo_w is not None and hi_w is not None:
                    band_low_plot = np.asarray(lo_w, dtype=np.float64)
                    band_high_plot = np.asarray(hi_w, dtype=np.float64)
        else:
            measurement_plot = np.asarray(noisy_norm, dtype=np.float64)
            clean_plot = np.asarray(clean_w / sigma, dtype=np.float64)
            recon_plot = np.asarray(stack_norm.mean(axis=0), dtype=np.float64)
            band_low_plot = np.full(noisy_norm.shape, np.nan, dtype=np.float64)
            band_high_plot = np.full(noisy_norm.shape, np.nan, dtype=np.float64)
            if uncertainty_mode != "none" and stack_norm.shape[0] >= 2:
                lo_n, hi_n = _compute_band_from_stack(
                    stack_norm,
                    uncertainty_mode,
                    float(args.unc_scale),
                    float(args.unc_q_lo),
                    float(args.unc_q_hi),
                )
                if lo_n is not None and hi_n is not None:
                    band_low_plot = np.asarray(lo_n, dtype=np.float64)
                    band_high_plot = np.asarray(hi_n, dtype=np.float64)

        bundle = {
            "idx": int(idx),
            "m1": float(m1),
            "m2": float(m2),
            "snr": float(snr_inj),
            "snr_et_full": float(snr_et_full),
            "snr_et_snapshot": float(snr_et_snapshot),
            "snr_aligo_equivalent_full": float(snr_aligo_equivalent_full),
            "snr_aligo_equivalent_snapshot": float(snr_aligo_equivalent_snapshot),
            "snr_et_to_aligo_ratio_full": float(snr_et_to_aligo_ratio_full),
            "snr_et_to_aligo_ratio_snapshot": float(snr_et_to_aligo_ratio_snapshot),
            "match_recon": float(match_recon),
            "times": np.asarray(times_sl, dtype=np.float64),
            "measurement": measurement_plot,
            "clean": clean_plot,
            "recon": recon_plot,
            "band_low": band_low_plot,
            "band_high": band_high_plot,
        }

    return row, bundle


# -----------------------------------------------------------------------------
# Command-line interface
# -----------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        "Evaluate an ET-B noise test set and make a 2 x 2 or 3 x 3 reconstruction grid plus optional SNR-match scatter."
    )

    parser.add_argument("--ckpt", required=True, type=str)
    parser.add_argument("--data", required=True, type=str)
    parser.add_argument("--outdir", required=True, type=str)
    parser.add_argument("--eval-idxs", type=str, default=None, help="Indices used for the scatter; default is all samples.")
    parser.add_argument(
        "--grid-layout", "--grid_layout", dest="grid_layout",
        choices=["2x2", "3x3"], default="2x2",
        help=(
            "Reconstruction-grid layout. 2x2 requires four --grid-idxs; 3x3 requires nine. "
            "Indices are plotted in row-major order, so for a mass-by-SNR grid pass the "
            "three high-mass SNR samples first, then three medium-mass, then three low-mass."
        ),
    )
    parser.add_argument(
        "--grid-idxs", type=str, required=True,
        help="Comma-separated grid indices: four for --grid-layout 2x2 or nine for 3x3.",
    )

    parser.add_argument("--noise-label", type=str, default=None, help="Override the noise/PSD label read from the H5 file.")
    parser.add_argument("--training-noise-label", type=str, default="ET-B")
    parser.add_argument(
        "--snr-display", "--snr_display", dest="snr_display",
        choices=["et", "aligo", "both"], default=None,
        help=(
            "SNR quantity shown in panel titles. Default is ET-only. "
            "Use 'both' to add the aLIGO-equivalent SNR or 'aligo' for aLIGO-equivalent only. "
            "The convenience --show/--hide-aligo-equivalent-snr flags override this option."
        ),
    )
    aligo_group = parser.add_mutually_exclusive_group()
    aligo_group.add_argument(
        "--show-aligo-equivalent-snr",
        dest="show_aligo_equivalent_snr",
        action="store_true",
        help="Include the aLIGO-equivalent SNR alongside ET SNR in panel titles.",
    )
    aligo_group.add_argument(
        "--hide-aligo-equivalent-snr",
        dest="show_aligo_equivalent_snr",
        action="store_false",
        help="Show ET SNR only in panel titles (publication-facing default).",
    )
    parser.set_defaults(show_aligo_equivalent_snr=None)
    parser.add_argument(
        "--snr-equivalent-scope", "--snr_equivalent_scope", dest="snr_equivalent_scope",
        choices=["full", "snapshot"], default="snapshot",
        help="Use full-waveform or retained-snapshot ET/aLIGO-equivalent SNR metadata.",
    )
    parser.add_argument(
        "--scatter-snr-domain", "--scatter_snr_domain", dest="scatter_snr_domain",
        choices=["et", "aligo"], default=None,
        help="SNR domain used on the optional scatter x-axis. Default: aLIGO when --snr-display aligo, otherwise ET.",
    )
    parser.add_argument(
        "--snr-label", "--snr_label", dest="snr_label", type=str, default=None,
        help="Optional custom SNR label for single-domain panel titles and the scatter x-axis. By default labels are generated automatically.",
    )
    parser.add_argument(
        "--title-layout", "--title_layout", dest="title_layout",
        choices=["panel", "shared-column-et"], default="panel",
        help=(
            "Title arrangement for the reconstruction grid. 'panel' puts all requested metadata in each panel title. "
            "'shared-column-et' places a large shared ET SNR header above each column and uses compact per-panel titles "
            "with mass, q, optional aLIGO SNR, and match."
        ),
    )
    parser.add_argument(
        "--column-et-snr-labels", "--column_et_snr_labels", dest="column_et_snr_labels",
        type=str, default=None,
        help=(
            "Optional comma-separated target ET SNR values for shared column headers, e.g. '25,30,35'. "
            "When supplied with --title-layout shared-column-et, the headers are shown as ET SNR approximately target. "
            "This is intended for random test sets whose selected samples are close to, but not exactly at, the target SNRs."
        ),
    )
    parser.add_argument(
        "--plot-mode",
        "--plot_mode",
        dest="plot_mode",
        choices=["all", "clean-recon", "clean-recon-uncertainty"],
        default="all",
        help=(
            "Grid contents: all shows measurement, uncertainty, reconstruction and clean waveform; "
            "clean-recon shows only reconstruction and clean waveform; "
            "clean-recon-uncertainty shows clean waveform, reconstruction and the orange uncertainty band, with no measurement trace."
        ),
    )
    parser.add_argument(
        "--plot-space",
        "--plot_space",
        dest="plot_space",
        choices=["raw", "whitened", "normalised-whitened", "normalized-whitened"],
        default="whitened",
        help="Space used only for the reconstruction grid. Publication-facing default: ET-B PSD-whitened strain.",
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

    parser.add_argument("--grid-width", type=float, default=17.0, help="Grid figure width. Publication-friendly landscape default for easier Overleaf placement.")
    parser.add_argument("--grid-height", type=float, default=None, help="Grid figure height. Defaults to 7.4 for 2x2 and 9.6 for 3x3; still landscape, but with enough room for two-line panel titles.")
    parser.add_argument("--grid-title-size", type=float, default=24.0)
    parser.add_argument("--grid-title-y", type=float, default=0.985)
    parser.add_argument("--column-header-size", type=float, default=18.0)
    parser.add_argument("--column-header-y-offset", type=float, default=0.085)
    parser.add_argument("--panel-title-size", type=float, default=16.0)
    parser.add_argument("--panel-title-pad", type=float, default=0.0, help="Padding in points between each axes and its panel title; zero keeps two-line titles close to their own panel.")
    parser.add_argument("--panel-title-band-ratio", type=float, default=0.25, help="Relative height reserved above each subplot for its two-line panel title. This dedicated title band prevents titles being crushed between subplot rows.")
    parser.add_argument("--panel-labels", type=str, default="", help="Optional comma-separated panel labels. Defaults to i) through iv) for 2x2 and i) through ix) for 3x3.")
    parser.add_argument("--panel-label-size", type=float, default=12.0)
    parser.add_argument("--panel-label-x", type=float, default=0.015)
    parser.add_argument("--panel-label-y", type=float, default=0.97)
    parser.add_argument("--axis-label-size", type=float, default=16.0)
    parser.add_argument("--legend-size", type=float, default=14.0)
    parser.add_argument("--legend-location", type=str, default="lower center")
    parser.add_argument("--legend-columns", type=int, default=4)
    parser.add_argument("--legend-bbox-y", type=float, default=-0.02)
    parser.add_argument("--grid-left", type=float, default=0.06)
    parser.add_argument("--grid-right", type=float, default=0.992)
    parser.add_argument("--grid-bottom", type=float, default=0.095)
    parser.add_argument("--grid-top", type=float, default=0.82)
    parser.add_argument("--grid-wspace", type=float, default=0.08)
    parser.add_argument("--grid-hspace", type=float, default=0.10)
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
    parser.add_argument("--scatter-snr-min", type=float, default=20.0)
    parser.add_argument("--scatter-snr-max", type=float, default=40.0)
    parser.add_argument("--scatter-match-min", type=float, default=0.0)
    parser.add_argument("--scatter-match-max", type=float, default=1.0)
    parser.add_argument("--scatter-binned-median", action="store_true")
    parser.add_argument("--scatter-bins", type=int, default=10)

    parser.add_argument("--grid-filename", type=str, default=None, help="Grid output filename. Defaults to a layout-specific 2x2 or 3x3 name.")
    parser.add_argument("--scatter-filename", type=str, default="etb_noise_match_against_snr.png")
    parser.add_argument("--skip-scatter", action="store_true", help="Only evaluate/plot the reconstruction grid unless --eval-idxs is also provided.")
    parser.add_argument("--dpi", type=int, default=220)

    args = parser.parse_args()
    if args.show_aligo_equivalent_snr is True:
        args.snr_display = "both"
    elif args.show_aligo_equivalent_snr is False:
        args.snr_display = "et"
    elif args.snr_display is None:
        args.snr_display = "et"
    if args.grid_height is None:
        args.grid_height = 7.4 if str(args.grid_layout) == "2x2" else 9.6
    if args.grid_filename is None:
        args.grid_filename = (
            "etb_noise_reconstruction_grid_2x2.png"
            if str(args.grid_layout) == "2x2"
            else "etb_noise_reconstruction_grid_3x3.png"
        )
    args.plot_space = normalise_plot_space(args.plot_space)
    args.column_et_snr_labels = parse_float_list(args.column_et_snr_labels)
    if args.column_et_snr_labels is not None:
        expected_columns = 2 if str(args.grid_layout) == "2x2" else 3
        if len(args.column_et_snr_labels) != expected_columns:
            raise ValueError(
                "--column-et-snr-labels requires exactly %d values for --grid-layout %s"
                % (expected_columns, str(args.grid_layout))
            )
        if str(args.title_layout) != "shared-column-et":
            raise ValueError(
                "--column-et-snr-labels is only valid with --title-layout shared-column-et"
            )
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
    expected_grid_count = 4 if str(args.grid_layout) == "2x2" else 9
    if grid_idxs is None or len(grid_idxs) != expected_grid_count:
        raise ValueError(
            "--grid-layout %s requires exactly %d --grid-idxs"
            % (str(args.grid_layout), expected_grid_count)
        )
    if len(set(grid_idxs)) != expected_grid_count:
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

        # Resolve the requested SNR display domain independently of inference.
        # Legacy ET datasets remain usable: 'both' falls back to ET-only when
        # aLIGO-equivalent metadata are absent. An explicit aLIGO request remains
        # an error so figures are not silently mislabelled.
        aligo_field = snr_key("aligo", args.snr_equivalent_scope)
        args.snr_display_effective = str(args.snr_display)
        if args.snr_display in ("aligo", "both") and aligo_field not in h5:
            if args.snr_display == "aligo":
                raise KeyError(
                    "--snr-display aligo requested, but dataset has no '%s'. "
                    "Generate/backfill the dataset with aLIGO-equivalent SNR metadata first."
                    % aligo_field
                )
            print(
                "[snr] warning: dataset has no '%s'; --snr-display both is falling back to ET-only"
                % aligo_field,
                flush=True,
            )
            args.snr_display_effective = "et"

        if args.scatter_snr_domain is None:
            args.scatter_snr_domain_effective = "aligo" if args.snr_display == "aligo" else "et"
        else:
            args.scatter_snr_domain_effective = str(args.scatter_snr_domain)
        if (not bool(args.skip_scatter)) and args.scatter_snr_domain_effective == "aligo" and aligo_field not in h5:
            raise KeyError(
                "aLIGO-equivalent scatter requested, but dataset has no '%s'."
                % aligo_field
            )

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

        noise_label = resolve_noise_label(h5, args.noise_label)

        pending: List[int] = []
        for idx in eval_idxs:
            bundle_path = os.path.join(bundle_dir, "idx_%d.npz" % idx)
            needs_bundle = idx in grid_idxs and not os.path.exists(bundle_path)
            if idx not in completed or needs_bundle:
                pending.append(idx)

        iterator: Iterable[int]
        if tqdm is not None and not args.no_tqdm:
            iterator = tqdm(pending, total=len(pending), desc="ET-B noise", dynamic_ncols=True)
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
    plot_grid(bundles, grid_path, noise_label, args)
    if not bool(args.skip_scatter):
        plot_scatter(rows, scatter_path, noise_label, args)

    run_config = {
        "checkpoint": args.ckpt,
        "data": args.data,
        "noise_label": noise_label,
        "training_noise_label": args.training_noise_label,
        "snr_label": args.snr_label,
        "snr_display_requested": args.snr_display,
        "snr_display_effective": getattr(args, "snr_display_effective", args.snr_display),
        "show_aligo_equivalent_snr": bool(args.snr_display == "both"),
        "snr_equivalent_scope": args.snr_equivalent_scope,
        "scatter_snr_domain": getattr(args, "scatter_snr_domain_effective", args.scatter_snr_domain),
        "plot_mode": args.plot_mode,
        "plot_space": args.plot_space,
        "grid_layout": args.grid_layout,
        "column_et_snr_labels": args.column_et_snr_labels,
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
            "match_method": "numpy_psd_linear_time_phase_max",
            "seed": args.seed,
            "raw_inverse": "exact_model_only_no_measurement_bin_blending",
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


