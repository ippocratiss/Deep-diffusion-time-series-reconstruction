# -----------------------------------------------------------------------------
# Diffusion-model inference, diagnostics, metrics, and publication plotting
# -----------------------------------------------------------------------------


import argparse
import csv
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import h5py
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from model import UNet1D, CustomDiffusion


# -----------------------------------------------------------------------------
# Logging and progress
# -----------------------------------------------------------------------------

try:
    from tqdm import tqdm
except Exception:
    tqdm = None


LOG_QUIET = False
LOG_VERBOSE = False


def _log(msg: str, force: bool = False):
    if force or not LOG_QUIET:
        print(msg)


def _warn(msg: str):
    if not LOG_QUIET:
        print("[warn] " + str(msg))


def _vlog(msg: str):
    if LOG_VERBOSE and not LOG_QUIET:
        print(msg)


def _resolve_path(path: str) -> str:
    return str(Path(path).expanduser().resolve())


# -----------------------------------------------------------------------------
# Automatic mixed precision
# -----------------------------------------------------------------------------

try:
    from torch.amp import autocast as amp_autocast
    _NEW_AMP = True
except Exception:
    from torch.cuda.amp import autocast as amp_autocast
    _NEW_AMP = False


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


def _ensure_dir(p: str):
    if p:
        Path(p).expanduser().mkdir(parents=True, exist_ok=True)


def _append_csv_row(path: str, fieldnames, row: dict):
    path = _resolve_path(path)
    _ensure_dir(str(Path(path).parent))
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


def _rfftfreq(n, fs):
    return np.fft.rfftfreq(n, d=1.0 / fs)


def _interp_psd_to_length(P, L_tgt, fs):
    P = _to_numpy(P).reshape(-1)
    K_tgt = L_tgt // 2 + 1
    if P.shape[-1] == K_tgt:
        return P
    K_src = P.shape[-1]
    L_src = (K_src - 1) * 2
    f_src = _rfftfreq(L_src, fs)
    f_tgt = _rfftfreq(L_tgt, fs)
    return np.interp(f_tgt, f_src, P, left=P[0], right=P[-1])


def _safe_item(x, default=np.nan):
    try:
        return float(np.array(x).item())
    except Exception:
        return float(default)


def _rms(x):
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    return float(np.sqrt(np.mean(x * x) + 1e-300))


def _corr(a, b):
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    L = min(a.size, b.size)
    if L < 8:
        return float("nan")
    a = a[:L]
    b = b[:L]
    a = a - float(a.mean())
    b = b - float(b.mean())
    na = float(np.dot(a, a))
    nb = float(np.dot(b, b))
    if na <= 0 or nb <= 0:
        return float("nan")
    return float(np.dot(a, b) / (np.sqrt(na * nb) + 1e-300))


def _fit_scale(pred, target):
    pred = np.asarray(pred, dtype=np.float64).reshape(-1)
    tgt = np.asarray(target, dtype=np.float64).reshape(-1)
    L = min(pred.size, tgt.size)
    if L < 8:
        return float("nan")
    p = pred[:L]
    t = tgt[:L]
    den = float(np.dot(p, p))
    if den <= 0 or not np.isfinite(den):
        return float("nan")
    return float(np.dot(t, p) / den)


def _frac_saturated(x, clamp_val):
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    if x.size == 0:
        return 0.0
    c = float(abs(clamp_val))
    return float(np.mean(np.abs(x) >= (c - 1e-12)))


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


def _pretty_glitch_type(glitch_type):
    s = str(glitch_type).strip().lower()
    if s in ("sine_gaussian", "sine-gaussian", "sine gaussian"):
        return "Sine Gaussian"
    if s == "chirplet":
        return "Chirplet"
    if s == "":
        return "Glitch"
    return s.replace("_", " ").title()


def _fmt_title_num_list(vals, fmt="{:.1f}"):
    out = []
    for v in vals:
        try:
            vf = float(v)
        except Exception:
            continue
        if np.isfinite(vf):
            out.append(fmt.format(vf))
    return ", ".join(out)


def _build_glitch_title_context(meta_list):
    meta_list = meta_list or []
    if not isinstance(meta_list, list):
        meta_list = [meta_list]

    types = []
    f0s = []
    snrs = []
    for m in meta_list:
        if not isinstance(m, dict):
            continue

        gt = _pretty_glitch_type(m.get("glitch_type", ""))
        if gt:
            types.append(gt)

        f0 = m.get("final_f0", m.get("f0", m.get("glitch_f0", np.nan)))
        try:
            f0 = float(f0)
        except Exception:
            f0 = np.nan
        if np.isfinite(f0):
            f0s.append(f0)

        snr = m.get("achieved_SNR", None)
        if snr is None:
            snr = m.get("target_SNR", None)
        if snr is None:
            snr = m.get("glitch_snr_achieved", np.nan)
        try:
            snr = float(snr)
        except Exception:
            snr = np.nan
        if np.isfinite(snr):
            snrs.append(snr)

    types_unique = []
    for t in types:
        if t not in types_unique:
            types_unique.append(t)

    glitch_type = " + ".join(types_unique)
    glitch_freqs = _fmt_title_num_list(f0s, fmt="{:.1f}")
    glitch_snrs = _fmt_title_num_list(snrs, fmt="{:.1f}")

    glitch_desc_parts = []
    if glitch_type:
        glitch_desc_parts.append(glitch_type)
    if glitch_freqs:
        glitch_desc_parts.append("f0=%s Hz" % glitch_freqs)
    if glitch_snrs:
        glitch_desc_parts.append("glitch SNR=%s" % glitch_snrs)
    glitch_desc = ": ".join(glitch_desc_parts[:1])
    if len(glitch_desc_parts) > 1:
        glitch_desc = glitch_desc_parts[0] + ": " + ", ".join(glitch_desc_parts[1:])

    return {
        "glitch_type": glitch_type,
        "glitch_freqs": glitch_freqs,
        "glitch_snrs": glitch_snrs,
        "glitch_count": int(len(meta_list)),
        "glitch_desc": glitch_desc,
    }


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


def _format_title_metric(title_metric, snr_inj, match_recon):
    mode = str(title_metric).lower().strip()
    parts = []
    if mode in ("snr", "both") and np.isfinite(snr_inj):
        parts.append("SNR=%.1f" % float(snr_inj))
    if mode in ("match", "both") and np.isfinite(match_recon):
        parts.append("match=%.3f" % float(match_recon))
    return ", ".join(parts)


def _format_title_mass(m1, m2, title_mass_mode):
    mode = str(title_mass_mode).lower().strip()
    q = _mass_ratio_q(m1, m2)
    M = float(m1) + float(m2) if (np.isfinite(m1) and np.isfinite(m2)) else float("nan")

    if mode == "m1q":
        if np.isfinite(M) and np.isfinite(q):
            return "total mass=%.1f, q=%.2f" % (M, q)
        if np.isfinite(M):
            return "total mass=%.1f" % M
        return ""

    if mode == "compact":
        if np.isfinite(q):
            return "%.0f:%.0f, q=%.2f" % (float(m1), float(m2), q)
        return "%.0f:%.0f" % (float(m1), float(m2))

    return "m1=%.1f, m2=%.1f" % (float(m1), float(m2))


def _build_plot_title(
    plot_title,
    idx,
    m1,
    m2,
    snr_inj,
    match_recon=float("nan"),
    title_metric="snr",
    title_mass_mode="m1m2",
    **extra_fields
):
    """Build a plot title from defaults or a format string."""
    q = _mass_ratio_q(m1, m2)
    M = float(m1) + float(m2) if (np.isfinite(m1) and np.isfinite(m2)) else float("nan")

    if plot_title is None:
        plot_title = ""

    plot_title = str(plot_title).strip()
    if plot_title == "":
        mass_txt = _format_title_mass(m1, m2, title_mass_mode)
        metric_txt = _format_title_metric(title_metric, snr_inj, match_recon)
        if metric_txt:
            return "%s, %s" % (mass_txt, metric_txt)
        return mass_txt

    fields = {
        "idx": int(idx),
        "m1": float(m1),
        "m2": float(m2),
        "M": float(M),
        "q": float(q),
        "snr": float(snr_inj),
        "match": float(match_recon),
        "glitch_type": "",
        "glitch_freqs": "",
        "glitch_snrs": "",
        "glitch_count": 0,
        "glitch_desc": "",
    }
    fields.update(extra_fields or {})

    try:
        return plot_title.format(**fields)
    except Exception:
        return plot_title


def _split_csv_arg(s):
    if s is None:
        return []
    return [x.strip() for x in str(s).split(",") if x.strip()]


def _clean_waveform_grid_label(dom: str) -> str:
    dom = str(dom).lower().strip()
    if dom == "w":
        return "Whitened clean waveform"
    if dom == "norm":
        return "Normalised whitened clean waveform"
    return "Clean waveform"


def _grid_ylabel(dom: str) -> str:
    dom = str(dom).lower().strip()
    if dom == "w":
        return "Whitened strain"
    if dom == "norm":
        return "Normalised whitened strain"
    return "Strain"


def _grid_xlabel(args) -> str:
    return str(getattr(args, "grid_xlabel", "Time (s)"))


def _plot_one_grid_trace(ax, rec, args):
    x = rec["x"]
    dom = str(rec.get("domain", "td")).lower().strip()

    if bool(rec.get("show_measurement", False)):
        ax.plot(
            x, rec["measurement"],
            lw=float(getattr(args, "grid_measurement_lw", 0.75)),
            label="Measurement",
            alpha=float(getattr(args, "grid_measurement_alpha", 0.45)),
            color="tab:green", zorder=1,
        )

    lo = rec.get("lo", None)
    hi = rec.get("hi", None)
    if lo is not None and hi is not None:
        ax.fill_between(
            x, lo, hi,
            alpha=float(getattr(args, "grid_band_alpha", 0.30)),
            label="Diffusion uncertainty",
            color="tab:orange", zorder=2,
        )

    ax.plot(
        x, rec["recon"],
        lw=float(getattr(args, "grid_recon_lw", 1.6)),
        label="Diffusion model prediction",
        color="tab:orange", zorder=4,
    )

    clean = rec.get("clean", None)
    if clean is not None:
        ax.plot(
            x, clean,
            lw=float(getattr(args, "grid_clean_lw", 1.0)),
            label=_clean_waveform_grid_label(dom),
            alpha=float(getattr(args, "grid_clean_alpha", 0.85)),
            color="tab:purple", zorder=5,
        )

    if args.xlim_min is not None or args.xlim_max is not None:
        ax.set_xlim(left=args.xlim_min, right=args.xlim_max)
    ax.grid(True, ls=":", alpha=0.40)


def _grid_shape_from_figure_mode(figure_mode: str):
    """Return the requested grid shape.

    Grid placement is deliberately simple: --idx_list is consumed in exact
    row-major order. Nothing is re-sorted by mass, q, SNR, or any other field.
    """
    mode = str(figure_mode).lower().strip()
    if mode == "grid1x3":
        return 1, 3
    if mode == "grid3x3":
        return 3, 3
    raise ValueError("grid figure mode must be 'grid1x3' or 'grid3x3'")


def _grid_panel_title(rec, args):
    """Publication-style per-panel metadata title."""
    m1 = float(rec["m1"])
    m2 = float(rec["m2"])
    M = m1 + m2
    q = float(rec.get("q", _mass_ratio_q(m1, m2)))
    mass_line = r"$M_{\mathrm{tot}}=%.1f\,M_{\odot}$, $q=%.2f$" % (M, q)

    title_metric = str(args.title_metric)
    if bool(getattr(args, "grid_column_snr_headers", False)):
        # If the column header already carries SNR, avoid repeating it in every
        # panel title. Keep match if --title_metric both was requested.
        if title_metric == "both":
            title_metric = "match"
        elif title_metric == "snr":
            title_metric = "none"

    metric_txt = _format_title_metric(
        title_metric,
        float(rec.get("snr", float("nan"))),
        float(rec.get("match", float("nan"))),
    )
    if metric_txt:
        return mass_line + "\n" + metric_txt
    return mass_line


def _plot_grid_records(records, outdir, args):
    """Save row-major 1x3 or 3x3 reconstruction grids.

    The order supplied through --idx_list is preserved exactly. Optional row
    and column headings are presentation-only and never influence placement.
    Each panel owns a dedicated metadata-title band above the waveform axis.
    """
    if not records:
        return []

    nrows, ncols = _grid_shape_from_figure_mode(args.figure_mode)
    expected = int(nrows * ncols)
    group_size = expected if args.grid_group_size is None else int(args.grid_group_size)
    if group_size != expected:
        raise ValueError(
            "--grid_group_size must equal %d for --figure_mode %s"
            % (expected, str(args.figure_mode))
        )

    group_labels = _split_csv_arg(args.grid_group_labels)
    col_labels = _split_csv_arg(args.grid_col_labels)
    row_labels = _split_csv_arg(args.grid_row_labels)
    panel_labels = _split_csv_arg(args.grid_panel_labels)
    title_band_ratio = max(0.05, float(args.grid_panel_title_band_ratio))

    saved = []
    for gi in range(0, len(records), group_size):
        group = list(records[gi:gi + group_size])
        if not group:
            continue

        group_num = gi // group_size
        if len(group) != expected:
            _warn(
                "%s group %d has %d records, expected %d"
                % (str(args.figure_mode), group_num + 1, len(group), expected)
            )

        fig_h = float(args.grid_height) if args.grid_height is not None else (4.6 if nrows == 1 else 9.6)
        fig = plt.figure(figsize=(float(args.grid_width), fig_h))
        outer = fig.add_gridspec(
            nrows, ncols,
            left=float(args.grid_left), right=float(args.grid_right),
            bottom=float(args.grid_bottom), top=float(args.grid_top),
            wspace=float(args.grid_wspace), hspace=float(args.grid_hspace),
        )

        axes = np.empty((nrows, ncols), dtype=object)
        title_axes = np.empty((nrows, ncols), dtype=object)
        handles = None
        legend_labels = None
        first_ax = None

        for panel_idx in range(expected):
            rr = panel_idx // ncols
            cc = panel_idx % ncols
            cell = outer[rr, cc].subgridspec(
                2, 1,
                height_ratios=[title_band_ratio, 1.0],
                hspace=0.0,
            )
            title_ax = fig.add_subplot(cell[0, 0])
            title_ax.set_axis_off()
            title_axes[rr, cc] = title_ax

            if panel_idx >= len(group):
                ax = fig.add_subplot(cell[1, 0])
                ax.axis("off")
                axes[rr, cc] = ax
                continue

            rec = group[panel_idx]
            title_ax.text(
                0.5,
                float(args.grid_panel_title_text_y),
                _grid_panel_title(rec, args),
                ha="center", va="center",
                fontsize=float(args.grid_panel_title_size),
                transform=title_ax.transAxes,
            )

            sharex_ax = first_ax if bool(args.grid_share_x) and first_ax is not None else None
            sharey_ax = first_ax if bool(args.grid_share_y) and first_ax is not None else None
            ax = fig.add_subplot(cell[1, 0], sharex=sharex_ax, sharey=sharey_ax)
            if first_ax is None:
                first_ax = ax
            axes[rr, cc] = ax

            _plot_one_grid_trace(ax, rec, args)

            if panel_idx < len(panel_labels) and str(panel_labels[panel_idx]).strip():
                ax.text(
                    float(args.grid_panel_label_x), float(args.grid_panel_label_y),
                    str(panel_labels[panel_idx]),
                    transform=ax.transAxes,
                    ha="left", va="top",
                    fontsize=float(args.grid_panel_label_size),
                    fontweight="bold",
                )

            ax.margins(x=0.0)
            if cc == 0:
                ax.set_ylabel(_grid_ylabel(rec.get("domain", "td")), fontsize=float(args.grid_axis_label_size))
            else:
                ax.set_ylabel("")

            if rr == nrows - 1:
                ax.set_xlabel(_grid_xlabel(args), fontsize=float(args.grid_axis_label_size))
            elif bool(args.grid_share_x):
                ax.tick_params(labelbottom=False)

            h, l = ax.get_legend_handles_labels()
            if handles is None and h:
                handles, legend_labels = h, l

        title = str(args.grid_title).strip()
        if group_num < len(group_labels):
            title = (title + " - " + group_labels[group_num]) if title else group_labels[group_num]
        if title:
            fig.suptitle(title, fontsize=float(args.grid_title_size), y=float(args.grid_title_y))

        if handles:
            legend_kwargs = dict(
                handles=handles, labels=legend_labels,
                loc=str(args.grid_legend_location),
                ncol=int(args.grid_legend_columns),
                frameon=False, fontsize=float(args.grid_legend_size),
            )
            if str(args.grid_legend_location).startswith("lower"):
                legend_kwargs["bbox_to_anchor"] = (0.5, float(args.grid_legend_bbox_y))
            fig.legend(**legend_kwargs)

        headers = list(col_labels)
        if bool(args.grid_column_snr_headers):
            headers = []
            for cc in range(ncols):
                vals = [float(group[rr*ncols+cc].get("snr", float("nan")))
                        for rr in range(nrows) if rr*ncols+cc < len(group)]
                finite = np.asarray([v for v in vals if np.isfinite(v)], dtype=np.float64)
                if finite.size == 0:
                    headers.append("")
                    continue
                if nrows > 1 and not np.allclose(finite, finite[0], rtol=1e-6, atol=1e-6):
                    raise ValueError(
                        "--grid_column_snr_headers requires a common SNR down each column; "
                        "column %d has %s" % (cc + 1, finite.tolist())
                    )
                headers.append("%s = %.1f" % (str(args.grid_snr_label), float(finite[0])))

        if headers:
            for cc in range(min(ncols, len(headers))):
                if not str(headers[cc]).strip():
                    continue
                bbox = title_axes[0, cc].get_position()
                fig.text(
                    0.5 * (bbox.x0 + bbox.x1),
                    bbox.y1 + float(args.grid_column_header_y_offset),
                    str(headers[cc]),
                    ha="center", va="bottom",
                    fontsize=float(args.grid_column_header_size),
                    fontweight="bold",
                )

        if row_labels:
            for rr in range(min(nrows, len(row_labels))):
                if not str(row_labels[rr]).strip():
                    continue
                bbox = axes[rr, 0].get_position()
                fig.text(
                    bbox.x0 - float(args.grid_row_header_x_offset),
                    0.5 * (bbox.y0 + bbox.y1),
                    str(row_labels[rr]),
                    ha="right", va="center",
                    fontsize=float(args.grid_row_header_size),
                    fontweight="bold",
                    rotation=float(args.grid_row_header_rotation),
                )

        outname = str(args.grid_outname).strip()
        if outname:
            root, ext = os.path.splitext(outname)
            if not ext:
                ext = ".png"
            fname = "%s_group_%02d%s" % (root, group_num + 1, ext) if len(records) > group_size else root + ext
        else:
            fname = "%s_group_%02d.png" % (str(args.figure_mode), group_num + 1)

        outp = os.path.join(outdir, fname)
        fig.savefig(outp, dpi=int(args.grid_dpi), bbox_inches="tight")
        plt.close(fig)
        saved.append(outp)

    return saved


# -----------------------------------------------------------------------------
# Glitch metadata and visualisation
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


def _spans_from_meta_list(meta_list, win_sigma=6.0):
    spans = []
    centers = []
    labels = []
    if not meta_list:
        return spans, centers, labels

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
        centers.append(float(t0))
        spans.append((lo, hi))

        gt = str(m.get("glitch_type", "")).strip()
        snr = m.get("achieved_SNR", None)
        if snr is None:
            snr = m.get("target_SNR", None)
        try:
            snr = float(snr) if snr is not None else None
        except Exception:
            snr = None

        if gt and (snr is not None and np.isfinite(snr)):
            labels.append("%s (snr=%.2g)" % (gt, snr))
        elif gt:
            labels.append("%s" % gt)
        else:
            labels.append("glitch")

    return spans, centers, labels


def _dominant_glitch_meta_from_scalars(h5: h5py.File, idx: int):
    if ("glitch_t0" in h5) and ("glitch_sigma_t" in h5):
        try:
            t0 = float(np.array(h5["glitch_t0"][idx]).item())
            st = float(np.array(h5["glitch_sigma_t"][idx]).item())
            gt_id = None
            if "glitch_type_id" in h5:
                gt_id = float(np.array(h5["glitch_type_id"][idx]).item())
            gt = "sine_gaussian" if (gt_id is not None and gt_id < 0.5) else "chirplet"
            snr = None
            if "glitch_snr_achieved" in h5:
                snr = float(np.array(h5["glitch_snr_achieved"][idx]).item())
            elif "glitch_snr_target" in h5:
                snr = float(np.array(h5["glitch_snr_target"][idx]).item())
            return [{"t0": t0, "sigma_t": st, "glitch_type": gt, "achieved_SNR": snr}]
        except Exception:
            return []
    return []


def _apply_glitch_highlight(ax, spans, centers=None, labels=None, alpha=0.15, show_legend_label=False):
    if spans is None or len(spans) == 0:
        return
    centers = centers or []
    labels = labels or []

    for i, (lo, hi) in enumerate(spans):
        if not np.isfinite(lo) or not np.isfinite(hi):
            continue
        if hi < lo:
            lo, hi = hi, lo
        lab = None
        if bool(show_legend_label) and i == 0:
            if labels and len(labels) > 0:
                lab = "glitch window: %s" % str(labels[0])
            else:
                lab = "glitch window"
        ax.axvspan(lo, hi, alpha=float(alpha), color="0.85", label=lab)

    for t0 in centers:
        try:
            t0 = float(t0)
        except Exception:
            continue
        if np.isfinite(t0):
            ax.axvline(t0, lw=1.0, ls="--", alpha=0.45, color="0.35")


def _scale_trace_to_fraction(trace, ref, frac=0.30):
    trace = np.asarray(trace, dtype=np.float64).reshape(-1)
    ref = np.asarray(ref, dtype=np.float64).reshape(-1)
    if trace.size < 8 or ref.size < 8:
        return trace, 1.0
    tmax = float(np.max(np.abs(trace)))
    rmax = float(np.max(np.abs(ref)))
    if not np.isfinite(tmax) or tmax <= 0 or not np.isfinite(rmax) or rmax <= 0:
        return trace, 1.0
    f = float(frac) * rmax / (tmax + 1e-300)
    f = float(np.clip(f, 1e-3, 1e3))
    return trace * f, f


# -----------------------------------------------------------------------------
# Whitening and inverse whitening
# -----------------------------------------------------------------------------

def whiten_with_psd_safe(y, P, fs: float, f_low: float, scale: str = "none"):
    """Whiten and zero bad or low-frequency bins."""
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
    """Unwhiten on kept bins."""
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
    """Use noisy data on bins removed by whitening."""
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
# Reconstruction metrics
# -----------------------------------------------------------------------------

def snr_and_mse(clean, other, eps=0.0, demean=False):
    c = np.asarray(clean, dtype=np.float64).reshape(-1)
    o = np.asarray(other, dtype=np.float64).reshape(-1)
    L = min(c.size, o.size)
    if L < 8:
        return float("nan"), float("nan")

    c = c[:L]
    o = o[:L]

    if demean:
        c = c - float(c.mean())
        o = o - float(o.mean())

    err = o - c
    num = float(np.mean(c * c))
    den = float(np.mean(err * err))

    if not np.isfinite(num) or not np.isfinite(den):
        return float("nan"), float("nan")

    snr = num / (den + float(eps))
    return float(snr), float(den)


def _match_corr(a, b):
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
# Frequency-domain features
# -----------------------------------------------------------------------------

FFT_FEATURE_KEYS = [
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


def _weighted_quantile(x, w, q):
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    w = np.asarray(w, dtype=np.float64).reshape(-1)
    if x.size == 0:
        return float("nan")
    w = np.maximum(w, 0.0)
    s = float(w.sum())
    if not np.isfinite(s) or s <= 0:
        return float("nan")
    c = np.cumsum(w) / s
    q = float(np.clip(q, 0.0, 1.0))
    j = int(np.searchsorted(c, q, side="left"))
    j = max(0, min(x.size - 1, j))
    return float(x[j])


def compute_fft_features_td(x_td: np.ndarray, fs: float, f_low: float = 0.0):
    x = np.asarray(x_td, dtype=np.float64).reshape(-1)
    N = int(x.size)
    if N < 8:
        return {k: float("nan") for k in FFT_FEATURE_KEYS}

    win = np.hanning(N)
    xw = x * win

    X = np.fft.rfft(xw)
    P = (np.abs(X) ** 2).astype(np.float64)
    f = _rfftfreq(N, fs).astype(np.float64)

    m = f >= float(f_low)
    f = f[m]
    P = P[m]

    if f.size < 8:
        return {k: float("nan") for k in FFT_FEATURE_KEYS}

    P_sum = float(P.sum())
    if not np.isfinite(P_sum) or P_sum <= 0:
        return {k: float("nan") for k in FFT_FEATURE_KEYS}

    w = P / P_sum

    i_peak = int(np.argmax(P))
    f_peak = float(f[i_peak])

    f_mean = float((w * f).sum())
    f_var = float((w * (f - f_mean) ** 2).sum())
    f_std = float(np.sqrt(max(f_var, 0.0)))

    f_median = _weighted_quantile(f, w, 0.50)
    f_05 = _weighted_quantile(f, w, 0.05)
    f_95 = _weighted_quantile(f, w, 0.95)
    f_25 = _weighted_quantile(f, w, 0.25)
    f_75 = _weighted_quantile(f, w, 0.75)

    f_iqr = float(f_75 - f_25) if (np.isfinite(f_75) and np.isfinite(f_25)) else float("nan")
    bandwidth = float(f_95 - f_05) if (np.isfinite(f_95) and np.isfinite(f_05)) else float("nan")

    K = int(max(1, round(0.05 * w.size)))
    w_sorted = np.sort(w)[::-1]
    signal_concentration = float(w_sorted[:K].sum())

    medP = float(np.median(P))
    peak_prominence = float(P[i_peak] / (medP + 1e-30))
    freq_asymmetry = float((f_mean - f_median) / (f_std + 1e-12)) if np.isfinite(f_median) else float("nan")

    return {
        "f_peak": f_peak,
        "f_median": float(f_median),
        "f_mean": f_mean,
        "f_std": f_std,
        "f_iqr": float(f_iqr),
        "bandwidth": float(bandwidth),
        "f_05": float(f_05),
        "f_95": float(f_95),
        "signal_concentration": signal_concentration,
        "peak_prominence": peak_prominence,
        "freq_asymmetry": freq_asymmetry,
    }


# -----------------------------------------------------------------------------
# Model loading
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


# -----------------------------------------------------------------------------
# PyCBC match utilities
# -----------------------------------------------------------------------------

def _pycbc_available():
    try:
        import pycbc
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
# Metadata conditioning
# -----------------------------------------------------------------------------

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

    last_err = None
    for k in candidates:
        try:
            k_res = _resolve_one_key(h5, k)
            v = np.asarray(h5[k_res][idx], dtype=np.float32).reshape(-1)
            if v.size >= 1:
                return float(v[0]), k_res
        except Exception as e:
            last_err = e

    if last_err is not None:
        _warn("failed reading f_median meta; using 0.0")
    return 0.0, None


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
    if stack is None:
        return None, None
    if stack.ndim != 2:
        return None, None
    N = int(stack.shape[0])
    if N < 2:
        return None, None

    mode = str(mode).lower().strip()
    if mode == "std":
        mu = stack.mean(axis=0)
        s = stack.std(axis=0, ddof=1)
        lo = mu - float(unc_scale) * s
        hi = mu + float(unc_scale) * s
        return lo.astype(np.float64), hi.astype(np.float64)

    if mode == "quantile":
        qlo = float(np.clip(q_lo, 0.0, 1.0))
        qhi = float(np.clip(q_hi, 0.0, 1.0))
        if qhi < qlo:
            qlo, qhi = qhi, qlo
        lo = np.quantile(stack, qlo, axis=0)
        hi = np.quantile(stack, qhi, axis=0)
        return lo.astype(np.float64), hi.astype(np.float64)

    if mode == "envelope":
        lo = stack.min(axis=0)
        hi = stack.max(axis=0)
        return lo.astype(np.float64), hi.astype(np.float64)

    return None, None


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
    sigma_x0=1.0,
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
        sigma_x0 = float(sigma_x0)
        if not np.isfinite(sigma_x0) or sigma_x0 <= 0.0:
            raise ValueError("sigma_x0 must be finite and positive")
        variance_t0 = a_bar[t0] * (sigma_x0 ** 2) + (1.0 - a_bar[t0])
        x_t = torch.sqrt(variance_t0).view(1, 1, 1) * z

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
# Plotting
# -----------------------------------------------------------------------------

def _plot_psd(outpath, P, fs, f_low, title="PSD"):
    P = np.asarray(P, dtype=np.float64).reshape(-1)
    L = (P.size - 1) * 2
    freqs = _rfftfreq(L, fs)
    fig, ax = plt.subplots(figsize=(8.5, 3.5))
    ax.plot(freqs, P, lw=1.0)
    ax.axvline(float(f_low), lw=1.0)
    ax.set_title(title)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("PSD (one-sided)")
    ax.grid(True, ls=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(outpath, dpi=140, bbox_inches="tight")
    plt.close(fig)


def _plot_spectrum_compare(outpath, fs, f_low, clean_td=None, noisy_td=None, recon_td=None, clean_w=None, noisy_w=None, recon_w=None, title="Spectrum"):
    fig, ax = plt.subplots(figsize=(8.5, 3.5))
    ax.set_title(title)

    def _plot_one(x, label):
        x = np.asarray(x, dtype=np.float64).reshape(-1)
        if x.size < 8:
            return
        X = np.fft.rfft(x * np.hanning(x.size))
        f = _rfftfreq(x.size, fs)
        ax.plot(f, np.abs(X) + 1e-30, lw=1.0, label=label)

    if clean_td is not None:
        _plot_one(clean_td, "clean_td")
    if noisy_td is not None:
        _plot_one(noisy_td, "noisy_td")
    if recon_td is not None:
        _plot_one(recon_td, "recon_td")

    if clean_w is not None:
        _plot_one(clean_w, "clean_w")
    if noisy_w is not None:
        _plot_one(noisy_w, "noisy_w")
    if recon_w is not None:
        _plot_one(recon_w, "recon_w")

    ax.axvline(float(f_low), lw=1.0)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Magnitude (windowed abs FFT)")
    ax.set_yscale("log")
    ax.grid(True, ls=":", alpha=0.5)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(outpath, dpi=140, bbox_inches="tight")
    plt.close(fig)


def _cli_flag_present(*names: str) -> bool:
    for token in sys.argv[1:]:
        for name in names:
            if token == name or token.startswith(name + "="):
                return True
    return False


def _apply_standardised_plot_preset(args):
    if not bool(getattr(args, "standardised_plot", False)):
        return args

    def set_if_absent(attr, value, *flags):
        if not _cli_flag_present(*flags):
            setattr(args, attr, value)

    # Apply the publication-grid defaults used for the ET-B figures.
    set_if_absent("plot_domain", "w", "--plot_domain", "--plot-domain")
    set_if_absent("plot_mode", "cr", "--plot_mode", "--plot-mode")
    set_if_absent("uncertainty", "envelope", "--uncertainty")
    set_if_absent("n_avg", 16, "--n_avg", "--n-avg")

    set_if_absent("grid_width", 17.0, "--grid_width", "--grid-width")
    if str(args.figure_mode).lower().strip() == "grid3x3":
        set_if_absent("grid_height", 9.6, "--grid_height", "--grid-height")
    elif str(args.figure_mode).lower().strip() == "grid1x3":
        set_if_absent("grid_height", 4.6, "--grid_height", "--grid-height")

    set_if_absent("grid_top", 0.875, "--grid_top", "--grid-top")
    set_if_absent("grid_bottom", 0.095, "--grid_bottom", "--grid-bottom")
    set_if_absent("grid_left", 0.06, "--grid_left", "--grid-left")
    set_if_absent("grid_right", 0.992, "--grid_right", "--grid-right")
    set_if_absent("grid_wspace", 0.08, "--grid_wspace", "--grid-wspace")
    set_if_absent("grid_hspace", 0.44, "--grid_hspace", "--grid-hspace")
    set_if_absent("grid_title_size", 24.0, "--grid_title_size", "--grid-title-size")
    set_if_absent("grid_title_y", 0.985, "--grid_title_y", "--grid-title-y")
    set_if_absent("grid_panel_title_size", 16.0, "--grid_panel_title_size", "--grid-panel-title-size")
    set_if_absent("grid_panel_title_band_ratio", 0.25, "--grid_panel_title_band_ratio", "--grid-panel-title-band-ratio")
    set_if_absent("grid_panel_title_text_y", 0.56, "--grid_panel_title_text_y", "--grid-panel-title-text-y")
    set_if_absent("grid_axis_label_size", 16.0, "--grid_axis_label_size", "--grid-axis-label-size")
    set_if_absent("grid_legend_size", 14.0, "--grid_legend_size", "--grid-legend-size")
    set_if_absent("grid_legend_bbox_y", -0.02, "--grid_legend_bbox_y", "--grid-legend-bbox-y")
    set_if_absent("grid_column_header_size", 18.0, "--grid_column_header_size", "--grid-column-header-size")
    set_if_absent("grid_column_header_y_offset", 0.040, "--grid_column_header_y_offset", "--grid-column-header-y-offset")
    set_if_absent("grid_xlabel", "Time from merger (s)", "--grid_xlabel", "--grid-xlabel")
    set_if_absent("grid_measurement_lw", 1.0, "--grid_measurement_lw", "--grid-measurement-lw")
    set_if_absent("grid_measurement_alpha", 0.65, "--grid_measurement_alpha", "--grid-measurement-alpha")
    set_if_absent("grid_band_alpha", 0.30, "--grid_band_alpha", "--grid-band-alpha")
    set_if_absent("grid_recon_lw", 1.6, "--grid_recon_lw", "--grid-recon-lw")
    set_if_absent("grid_clean_lw", 1.0, "--grid_clean_lw", "--grid-clean-lw")
    set_if_absent("grid_clean_alpha", 0.85, "--grid_clean_alpha", "--grid-clean-alpha")
    return args


# -----------------------------------------------------------------------------
# Command-line interface and inference workflow
# -----------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser("DDIM inference for GW diffusion models.")

    ap.add_argument("--ckpt", required=True, type=str)
    ap.add_argument("--data", required=True, type=str)

    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--t0", type=int, default=800)
    ap.add_argument("--schedule", type=str, default="cosine", choices=["linear", "cosine"])
    ap.add_argument("--init", type=str, default="noise", choices=["noise", "y2t"])
    ap.add_argument(
        "--sigma_x0",
        type=float,
        default=1.0,
        help="Mean clean-training standard deviation used by variance-matched noise initialisation.",
    )
    ap.add_argument("--n_avg", type=int, default=1)
    ap.add_argument("--selfcond_ema", type=float, default=0.95)
    ap.add_argument("--eta_lowt", type=float, default=0.0)
    ap.add_argument("--eta_tcut", type=int, default=100)

    ap.add_argument("--sigma_mode", type=str, default="std", choices=["std", "mad", "fixed"])
    ap.add_argument("--sigma_fixed", type=float, default=1.0)
    ap.add_argument("--clamp_inputs", type=float, default=None)

    ap.add_argument("--idx", type=int, default=0)
    ap.add_argument("--idx_list", type=str, default=None)
    ap.add_argument("--idx_every", type=int, default=None)
    ap.add_argument("--idx_max", type=int, default=None)

    ap.add_argument("--outdir", type=str, required=True)
    ap.add_argument("--metrics_csv", type=str, default=None)
    ap.add_argument("--fft_csv", type=str, default=None)

    ap.add_argument("--plot_every", type=int, default=0)
    ap.add_argument("--plot_mode", type=str, default="cr", choices=["all", "cr", "r"])
    ap.add_argument("--plot_domain", type=str, default="td", choices=["norm", "td", "w", "tri"])
    ap.add_argument("--save_npy_every", type=int, default=0)

    ap.add_argument(
        "--plot_title",
        type=str,
        default=None,
        help="Custom plot title."
    )
    ap.add_argument(
        "--title_metric",
        type=str,
        default="snr",
        choices=["snr", "match", "both", "none"],
        help="Default title metric.",
    )
    ap.add_argument(
        "--title_mass_mode",
        type=str,
        default="m1m2",
        choices=["m1m2", "m1q", "compact"],
        help="Default mass text.",
    )
    ap.add_argument(
        "--figure_mode",
        "--figure-mode",
        dest="figure_mode",
        type=str,
        default="single",
        choices=["single", "grid1x3", "grid3x3"],
        help=(
            "Figure layout. Grid modes use --idx_list in exact row-major order: "
            "3 indices for 1x3 or 9 for 3x3 (or an integer multiple to make several grids)."
        ),
    )
    ap.add_argument(
        "--grid_group_size", "--grid-group-size", dest="grid_group_size",
        type=int, default=None,
        help="Records per grid. Normally omitted: 3 for grid1x3 and 9 for grid3x3.",
    )
    ap.add_argument(
        "--grid_group_labels", "--grid-group-labels", dest="grid_group_labels",
        type=str, default="", help="Optional comma-separated labels for multiple grids.",
    )
    ap.add_argument(
        "--grid_col_labels", "--grid-col-labels", dest="grid_col_labels",
        type=str, default="", help="Optional comma-separated shared column headings.",
    )
    ap.add_argument(
        "--grid_row_labels", "--grid-row-labels", dest="grid_row_labels",
        type=str, default="", help="Optional comma-separated shared row headings.",
    )
    ap.add_argument(
        "--grid_column_snr_headers", "--grid-column-snr-headers",
        dest="grid_column_snr_headers", action="store_true",
        help="Derive shared SNR headings above the columns.",
    )
    ap.add_argument(
        "--grid_snr_label", "--grid-snr-label", dest="grid_snr_label",
        type=str, default="SNR", help="Label used by --grid-column-snr-headers.",
    )
    ap.add_argument("--grid_title", "--grid-title", dest="grid_title", type=str, default="", help="Optional whole-grid title.")
    ap.add_argument("--grid_outname", "--grid-outname", dest="grid_outname", type=str, default="", help="Grid filename.")
    ap.add_argument("--grid_dpi", "--grid-dpi", dest="grid_dpi", type=int, default=220, help="Grid DPI.")

    # Publication-grid presentation controls.
    ap.add_argument("--grid_width", "--grid-width", dest="grid_width", type=float, default=14.0)
    ap.add_argument("--grid_height", "--grid-height", dest="grid_height", type=float, default=None)
    ap.add_argument("--grid_title_size", "--grid-title-size", dest="grid_title_size", type=float, default=16.0)
    ap.add_argument("--grid_title_y", "--grid-title-y", dest="grid_title_y", type=float, default=0.96)
    ap.add_argument("--grid_panel_title_size", "--grid-panel-title-size", dest="grid_panel_title_size", type=float, default=10.5)
    ap.add_argument(
        "--grid_panel_labels", "--grid-panel-labels", dest="grid_panel_labels",
        type=str, default="", help="Optional comma-separated panel labels, e.g. '(a),(b),(c)'.",
    )
    ap.add_argument("--grid_panel_label_size", "--grid-panel-label-size", dest="grid_panel_label_size", type=float, default=12.0)
    ap.add_argument("--grid_panel_label_x", "--grid-panel-label-x", dest="grid_panel_label_x", type=float, default=0.015)
    ap.add_argument("--grid_panel_label_y", "--grid-panel-label-y", dest="grid_panel_label_y", type=float, default=0.97)
    ap.add_argument("--grid_axis_label_size", "--grid-axis-label-size", dest="grid_axis_label_size", type=float, default=11.0)
    ap.add_argument("--grid_legend_size", "--grid-legend-size", dest="grid_legend_size", type=float, default=9.5)
    ap.add_argument("--grid_legend_location", "--grid-legend-location", dest="grid_legend_location", type=str, default="lower center")
    ap.add_argument("--grid_legend_columns", "--grid-legend-columns", dest="grid_legend_columns", type=int, default=4)
    ap.add_argument("--grid_legend_bbox_y", "--grid-legend-bbox-y", dest="grid_legend_bbox_y", type=float, default=0.015)
    ap.add_argument("--grid_left", "--grid-left", dest="grid_left", type=float, default=0.065)
    ap.add_argument("--grid_right", "--grid-right", dest="grid_right", type=float, default=0.99)
    ap.add_argument("--grid_bottom", "--grid-bottom", dest="grid_bottom", type=float, default=0.12)
    ap.add_argument("--grid_top", "--grid-top", dest="grid_top", type=float, default=0.88)
    ap.add_argument("--grid_wspace", "--grid-wspace", dest="grid_wspace", type=float, default=0.11)
    ap.add_argument("--grid_hspace", "--grid-hspace", dest="grid_hspace", type=float, default=0.28)
    ap.add_argument("--grid_share_x", "--grid-share-x", dest="grid_share_x", action="store_true", default=True)
    ap.add_argument("--no_grid_share_x", "--no-grid-share-x", dest="grid_share_x", action="store_false")
    ap.add_argument("--grid_share_y", "--grid-share-y", dest="grid_share_y", action="store_true", default=False)
    ap.add_argument("--grid_column_header_size", "--grid-column-header-size", dest="grid_column_header_size", type=float, default=13.0)
    ap.add_argument("--grid_column_header_y_offset", "--grid-column-header-y-offset", dest="grid_column_header_y_offset", type=float, default=0.035)
    ap.add_argument("--grid_row_header_size", "--grid-row-header-size", dest="grid_row_header_size", type=float, default=12.0)
    ap.add_argument("--grid_row_header_x_offset", "--grid-row-header-x-offset", dest="grid_row_header_x_offset", type=float, default=0.012)
    ap.add_argument("--grid_row_header_rotation", "--grid-row-header-rotation", dest="grid_row_header_rotation", type=float, default=90.0)
    ap.add_argument("--grid_panel_title_band_ratio", "--grid-panel-title-band-ratio", dest="grid_panel_title_band_ratio", type=float, default=0.25)
    ap.add_argument("--grid_panel_title_text_y", "--grid-panel-title-text-y", dest="grid_panel_title_text_y", type=float, default=0.56)
    ap.add_argument("--grid_xlabel", "--grid-xlabel", dest="grid_xlabel", type=str, default="Time (s)")
    ap.add_argument("--grid_measurement_lw", "--grid-measurement-lw", dest="grid_measurement_lw", type=float, default=0.75)
    ap.add_argument("--grid_measurement_alpha", "--grid-measurement-alpha", dest="grid_measurement_alpha", type=float, default=0.45)
    ap.add_argument("--grid_band_alpha", "--grid-band-alpha", dest="grid_band_alpha", type=float, default=0.30)
    ap.add_argument("--grid_recon_lw", "--grid-recon-lw", dest="grid_recon_lw", type=float, default=1.6)
    ap.add_argument("--grid_clean_lw", "--grid-clean-lw", dest="grid_clean_lw", type=float, default=1.0)
    ap.add_argument("--grid_clean_alpha", "--grid-clean-alpha", dest="grid_clean_alpha", type=float, default=0.85)
    ap.add_argument("--standardised_plot", "--standardised-plot", "--standardized_plot", "--standardized-plot", dest="standardised_plot", action="store_true", help="Apply the ET-B-style publication-grid preset.")


    ap.add_argument(
        "--plot_clean_td",
        type=str,
        default="raw",
        choices=["raw", "filt", "both"],
        help="Clean TD mode.",
    )

    ap.add_argument(
        "--uncertainty",
        type=str,
        default="none",
        choices=["none", "auto", "std", "quantile", "envelope"],
        help="Ensemble uncertainty band.",
    )
    ap.add_argument("--unc_scale", type=float, default=1.0, help="Std band scale.")
    ap.add_argument("--unc_q_lo", type=float, default=0.05, help="Lower quantile.")
    ap.add_argument("--unc_q_hi", type=float, default=0.95, help="Upper quantile.")

    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--meta_stats", type=str, default=None)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--print_every", type=int, default=0, help="Print per-index progress every N samples.")
    ap.add_argument("--no_tqdm", "--no-tqdm", action="store_true", help="Disable tqdm.")
    ap.add_argument("--quiet", action="store_true", help="Reduce terminal output.")
    ap.add_argument("--verbose", action="store_true", help="Print extra paths and setup info.")

    ap.add_argument("--snr_eps", type=float, default=0.0, help="SNR denominator epsilon.")
    ap.add_argument("--snr_demean", action="store_true", help="Demean before metrics.")

    ap.add_argument("--match_psd", type=str, default="dataset", choices=["dataset", "aligo"])

    ap.add_argument(
        "--domain_check",
        action="store_true",
        help="Print domain checks.",
    )
    ap.add_argument(
        "--domain_check_save_idx",
        type=int,
        default=None,
        help="Save debug arrays for idx.",
    )

    ap.add_argument("--plot_psd", action="store_true", help="Save PSD plots.")
    ap.add_argument("--plot_spectrum", action="store_true", help="Save spectrum plots.")
    ap.add_argument("--plot_fit_scale", action="store_true", help="Plot scaled recon.")
    ap.add_argument("--metrics_extra", action="store_true", help="Extra metric columns.")

    ap.add_argument(
        "--glitch_highlight",
        type=str,
        default="auto",
        choices=["none", "auto", "meta", "data"],
        help="Highlight glitches.",
    )
    ap.add_argument("--glitch_win_sigma", type=float, default=6.0, help="Glitch window scale.")
    ap.add_argument("--glitch_thr_frac", type=float, default=0.2, help="Glitch threshold.")
    ap.add_argument("--glitch_highlight_alpha", type=float, default=0.15, help="Glitch shade alpha.")
    ap.add_argument("--plot_glitch_trace", action="store_true", help="Plot glitch trace.")
    ap.add_argument("--glitch_trace_frac", type=float, default=0.30, help="Glitch trace scale.")
    ap.add_argument("--xlim_min", type=float, default=None, help="Min x limit.")
    ap.add_argument("--xlim_max", type=float, default=None, help="Max x limit.")

    args = ap.parse_args()
    args = _apply_standardised_plot_preset(args)

    global LOG_QUIET, LOG_VERBOSE
    LOG_QUIET = bool(args.quiet)
    LOG_VERBOSE = bool(args.verbose)

    # Resolve the requested sample indices.

    idxs = _parse_idx_list(args.idx_list)
    if idxs is None:
        if args.idx_every is not None and args.idx_max is not None:
            step = int(args.idx_every)
            mx = int(args.idx_max)
            idxs = list(range(0, mx, step))
        else:
            idxs = [int(args.idx)]

    # Resolve output paths and create output directories.

    outdir = _resolve_path(args.outdir)
    args.ckpt = _resolve_path(args.ckpt)
    args.data = _resolve_path(args.data)
    plots_dir = os.path.join(outdir, "plots")
    npy_dir = os.path.join(outdir, "npy")
    dbg_dir = os.path.join(outdir, "debug")
    _ensure_dir(outdir)
    _ensure_dir(plots_dir)
    _ensure_dir(npy_dir)
    _ensure_dir(dbg_dir)

    metrics_csv = _resolve_path(args.metrics_csv) if args.metrics_csv else os.path.join(outdir, "metrics_all.csv")
    fft_csv = _resolve_path(args.fft_csv) if args.fft_csv else os.path.join(outdir, "fft_features_all.csv")

    _log("[setup] outputs")

    # Recover completed indices when resume mode is enabled.

    done = set()
    if args.resume and os.path.exists(metrics_csv):
        try:
            with open(metrics_csv, "r", newline="") as f:
                r = csv.DictReader(f)
                for row in r:
                    if "idx" in row:
                        try:
                            done.add(int(row["idx"]))
                        except Exception:
                            pass
            _log("[resume] %d completed rows" % len(done))
        except Exception as e:
            _warn("failed reading metrics csv; resume ignored")

    _log("[model] loading checkpoint")

    # Load the trained model and preprocessing contract.

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    amp_enabled = bool(args.amp and device.type == "cuda")

    ckpt = torch.load(args.ckpt, map_location=device)
    model, args_in, meta_dim_ckpt = build_model_from_ckpt(ckpt, device)
    T = int(args_in.get("T", ckpt.get("preproc_contract", {}).get("T", 1000)))
    diffusion = CustomDiffusion(T=T, device=str(device))

    preproc = ckpt.get("preproc_contract", {}) or {}
    whiten_scale = str(preproc.get("whiten_scale", "none"))
    if whiten_scale not in ("none", "sqrt_4df"):
        _warn("unknown whiten_scale '%s'; using none" % whiten_scale)
        whiten_scale = "none"

    vec_keys = list(preproc.get("meta_vec_keys", []))
    sca_keys = list(preproc.get("meta_scalar_keys", []))
    meta_dim_train = int(preproc.get("meta_dim", meta_dim_ckpt))
    meta_enabled = (meta_dim_train > 0)

    if meta_enabled and meta_dim_train != 1:
        raise RuntimeError(
            "This inference script is for f_median-only checkpoints. Found meta_dim=%d." % meta_dim_train
        )

    meta_mean = None
    meta_std = None
    stats_path = _find_meta_stats_path(args.ckpt, args.meta_stats)
    if meta_enabled and stats_path and os.path.exists(stats_path):
        try:
            st = np.load(stats_path, allow_pickle=True)
            meta_mean = np.asarray(st["mean"], dtype=np.float32).reshape(-1)
            meta_std = np.asarray(st["std"], dtype=np.float32).reshape(-1)
            if meta_mean.size != meta_dim_train or meta_std.size != meta_dim_train:
                _warn("meta_stats dims mismatch; using raw meta")
                meta_mean = None
                meta_std = None
            else:
                _vlog("[meta] %s" % stats_path)
        except Exception as e:
            _warn("failed loading meta_stats")

    have_pycbc = _pycbc_available()
    if have_pycbc:
        match_metric = "pycbc_match"
    else:
        match_metric = "corr_match"
        _warn("PyCBC not available; using corr_match")

    # Save the resolved inference configuration.

    run_cfg = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "ckpt": args.ckpt,
        "data": args.data,
        "inference": {
            "device": str(device),
            "amp": bool(amp_enabled),
            "steps": int(args.steps),
            "t0": int(args.t0),
            "schedule": str(args.schedule),
            "init": str(args.init),
            "sigma_x0": float(args.sigma_x0),
            "n_avg": int(args.n_avg),
            "selfcond_ema": float(args.selfcond_ema),
            "eta_lowt": float(args.eta_lowt),
            "eta_tcut": int(args.eta_tcut),
            "sigma_mode": str(args.sigma_mode),
            "sigma_fixed": float(args.sigma_fixed),
            "clamp_inputs": float(args.clamp_inputs) if args.clamp_inputs is not None else None,
            "seed": int(args.seed),
        },
        "preproc_contract": {
            "whiten_mode": str(preproc.get("whiten_mode", "")),
            "whiten_scale": str(whiten_scale),
            "pad_side": str(preproc.get("pad_side", "left")),
            "whiten_psd_source": str(preproc.get("whiten_psd_source", "")),
            "psd_required_at_inference": bool(preproc.get("psd_required_at_inference", False)),
            "training_detector_mode": str(preproc.get("training_detector_mode", "")),
            "training_psd_model_kind": str(preproc.get("training_psd_model_kind", "")),
        },
        "uncertainty": {
            "mode": str(args.uncertainty),
            "unc_scale": float(args.unc_scale),
            "unc_q_lo": float(args.unc_q_lo),
            "unc_q_hi": float(args.unc_q_hi),
            "note": "Resolved per-idx based on n_avg and computed in plot domain.",
        },
        "conditioning": {
            "meta_enabled": bool(meta_enabled),
            "meta_dim": int(meta_dim_train),
            "meta_scalar_key_expected": "f_median",
            "meta_scalar_keys_from_ckpt": sca_keys,
            "meta_vec_keys_from_ckpt": vec_keys,
        },
        "metrics": {
            "plot_domain": str(args.plot_domain),
            "td_reference": str(args.plot_clean_td),
            "snr_definition": "mean(clean^2) / mean((other-clean)^2)",
            "snr_eps": float(args.snr_eps),
            "snr_demean": bool(args.snr_demean),
            "match_metric": match_metric,
            "match_psd": str(args.match_psd),
            "metrics_extra": bool(args.metrics_extra),
        },
        "outputs": {
            "outdir": outdir,
            "metrics_csv": metrics_csv,
            "fft_csv": fft_csv,
            "plot_every": int(args.plot_every),
            "plot_mode": str(args.plot_mode),
            "plot_domain": str(args.plot_domain),
            "plot_clean_td": str(args.plot_clean_td),
            "plot_title": None if args.plot_title is None else str(args.plot_title),
            "title_metric": str(args.title_metric),
            "title_mass_mode": str(args.title_mass_mode),
            "figure_mode": str(args.figure_mode),
            "grid_group_size": None if args.grid_group_size is None else int(args.grid_group_size),
            "grid_group_labels": str(args.grid_group_labels),
            "grid_col_labels": str(args.grid_col_labels),
            "grid_row_labels": str(args.grid_row_labels),
            "grid_panel_labels": str(args.grid_panel_labels),
            "grid_column_snr_headers": bool(args.grid_column_snr_headers),
            "grid_snr_label": str(args.grid_snr_label),
            "grid_title": str(args.grid_title),
            "grid_outname": str(args.grid_outname),
            "grid_dpi": int(args.grid_dpi),
            "plot_psd": bool(args.plot_psd),
            "plot_spectrum": bool(args.plot_spectrum),
            "plot_fit_scale": bool(args.plot_fit_scale),
            "plot_glitch_trace": bool(args.plot_glitch_trace),
            "glitch_highlight": str(args.glitch_highlight),
            "glitch_win_sigma": float(args.glitch_win_sigma),
            "glitch_thr_frac": float(args.glitch_thr_frac),
            "glitch_highlight_alpha": float(args.glitch_highlight_alpha),
            "glitch_trace_frac": float(args.glitch_trace_frac),
            "xlim_min": None if args.xlim_min is None else float(args.xlim_min),
            "xlim_max": None if args.xlim_max is None else float(args.xlim_max),
            "save_npy_every": int(args.save_npy_every),
            "resume": bool(args.resume),
        },
        "domain_check": {
            "enabled": bool(args.domain_check),
            "save_idx": None if args.domain_check_save_idx is None else int(args.domain_check_save_idx),
        },
    }
    with open(os.path.join(outdir, "run_config.json"), "w") as f:
        json.dump(run_cfg, f, indent=2)
    _vlog("[config] %s" % os.path.join(outdir, "run_config.json"))

    # Define the metric and frequency-feature output schemas.

    metrics_fields = [
        "idx",
        "m1",
        "m2",
        "snr_noisy",
        "snr_recon",
        "snr_improve",
        "mse_noisy",
        "mse_recon",
        "match_noisy",
        "match_recon",
        "f_median_used_key",
        "f_median_raw",
        "f_median_norm",
    ]
    if args.metrics_extra:
        metrics_fields += [
            "sigma",
            "clamp",
            "frac_sat_noisy_norm",
            "frac_sat_recon_norm",
            "rms_clean_td",
            "rms_clean_filt_td",
            "rms_recon_td",
            "rms_clean_w",
            "rms_recon_w",
            "alpha_td_fit_to_clean_filt",
            "alpha_w_fit_to_clean_w",
            "corr_td_to_clean_filt",
            "corr_w_to_clean_w",
            "inv_relerr_recon_w",
            "psd_min",
            "psd_max",
            "psd_mean",
            "psd_std",
            "frac_bins_killed",
            "frac_psd_bad",
        ]

    fft_fields = ["idx", "m1", "m2", "f_low_hz"]
    for k in FFT_FEATURE_KEYS:
        fft_fields += [
            "clean_%s" % k,
            "noisy_%s" % k,
            "recon_%s" % k,
            "noisy_minus_clean_%s" % k,
            "recon_minus_clean_%s" % k,
        ]

    # Run inference over the selected dataset samples.

    t_all0 = time.time()
    grid_records = []

    _log("[data] opening H5")

    with h5py.File(args.data, "r") as f:
        if "noisy" not in f:
            raise KeyError("HDF5 missing 'noisy' dataset")

        n_total = int(f["noisy"].shape[0])
        idxs = [int(i) for i in idxs if int(i) >= 0]
        idxs = [int(i) for i in idxs if int(i) < n_total]
        grid_mode = str(args.figure_mode).lower().strip() in ("grid1x3", "grid3x3")
        if grid_mode:
            # Grid rendering requires reconstructed traces in memory, so rerun
            # the explicitly requested samples even when --resume is enabled.
            pending = list(idxs)
        else:
            pending = [int(i) for i in idxs if int(i) not in done]

        if len(pending) == 0:
            _log("[done] nothing to do")
            _vlog("[out] metrics_csv: %s" % metrics_csv)
            _vlog("[out] fft_csv: %s" % fft_csv)
            _vlog("[out] run_config: %s" % os.path.join(outdir, "run_config.json"))
            return

        if grid_mode:
            nrows_grid, ncols_grid = _grid_shape_from_figure_mode(args.figure_mode)
            nper_grid = int(nrows_grid * ncols_grid)
            if len(idxs) < nper_grid or (len(idxs) % nper_grid) != 0:
                raise ValueError(
                    "--figure_mode %s requires %d indices per grid in --idx_list; got %d"
                    % (str(args.figure_mode), nper_grid, len(idxs))
                )

        fs_attr = float(f.attrs.get("sampling_rate", 4096.0))
        f_low_attr = float(f.attrs.get("f_lower", 20.0))
        pad_side = str(preproc.get("pad_side", "left"))

        in_ch_ckpt = int(args_in.get("in_ch", 4))
        cond_in_ch_ckpt = int(args_in.get("cond_in_ch", max(in_ch_ckpt - 2, 1)))

        if tqdm is not None and not bool(args.no_tqdm):
            iterator = tqdm(pending, total=len(pending), desc="inference", dynamic_ncols=True)
        else:
            iterator = pending
            _log("[infer] running %d samples" % len(pending))

        processed_ok = 0
        for it, idx in enumerate(iterator):
            t0_wall = time.time()
            set_seed(int(args.seed) + int(idx))

            # Load the waveform sample and associated metadata.

            noisy = np.asarray(f["noisy"][idx], dtype=np.float64).reshape(-1)
            clean = np.asarray(f["signal"][idx], dtype=np.float64).reshape(-1) if "signal" in f else None
            noise_raw = np.asarray(f["noise"][idx], dtype=np.float64).reshape(-1) if "noise" in f else None
            times = np.asarray(f["times"][idx], dtype=np.float64).reshape(-1) if "times" in f else None
            glitch_raw = np.asarray(f["glitch"][idx], dtype=np.float64).reshape(-1) if "glitch" in f else None

            fs = float(f.attrs.get("sampling_rate", fs_attr))
            m1 = _safe_item(f["mass1"][idx]) if "mass1" in f else float("nan")
            m2 = _safe_item(f["mass2"][idx]) if "mass2" in f else float("nan")
            snr_inj = _safe_item(f["snr"][idx]) if "snr" in f else float("nan")

            if "psd_f_lower" in f:
                f_low = _safe_item(f["psd_f_lower"][idx], default=f_low_attr)
            else:
                f_low = f_low_attr

            # Resolve the detector PSD used for preprocessing and metrics.
            #
            # Checkpoints can explicitly require the detector PSD saved in the
            # inference HDF5 file, preventing detector-specific preprocessing
            # from silently falling back to aLIGO or a flat PSD.
            psd_key_used = None
            if "psd_model" in f:
                psd_key_used = "psd_model"
                P = np.asarray(f["psd_model"][idx], dtype=np.float64).reshape(-1)
            elif "psd" in f:
                psd_key_used = "psd"
                P = np.asarray(f["psd"][idx], dtype=np.float64).reshape(-1)
            else:
                whiten_mode = str(preproc.get("whiten_mode", "")).lower()
                whiten_psd_source = str(preproc.get("whiten_psd_source", "")).lower().strip()
                psd_required = bool(preproc.get("psd_required_at_inference", False))
                if whiten_psd_source == "dataset_saved":
                    psd_required = True

                if psd_required:
                    raise RuntimeError(
                        "Checkpoint requires a dataset-saved PSD at inference, but H5 '%s' "
                        "contains neither 'psd_model' nor 'psd'. Refusing to substitute an "
                        "aLIGO or flat PSD. Regenerate the test set with --save-psd."
                        % args.data
                    )

                # Retain the analytic aLIGO fallback for legacy checkpoints.
                if ("aligo" in whiten_mode) and have_pycbc:
                    try:
                        from pycbc.psd import aLIGOZeroDetHighPower
                        df = float(fs) / float(noisy.size)
                        psd = aLIGOZeroDetHighPower(noisy.size // 2 + 1, df, float(f_low))
                        P = np.asarray(psd, dtype=np.float64).reshape(-1)
                        psd_key_used = "legacy_aligo_model"
                    except Exception:
                        _warn("failed to build legacy aLIGO PSD; using ones PSD")
                        P = np.ones(noisy.size // 2 + 1, dtype=np.float64)
                        psd_key_used = "legacy_ones_fallback"
                else:
                    if "aligo" in whiten_mode and (not have_pycbc):
                        _warn("aLIGO whitening requested but PyCBC missing; using ones PSD")
                    P = np.ones(noisy.size // 2 + 1, dtype=np.float64)
                    psd_key_used = "legacy_ones_fallback"

            P = _interp_psd_to_length(P, noisy.size, fs)

            # Restrict arrays to the valid waveform region.

            mask = _load_mask_or_lengths(f, idx, noisy.size, pad_side=pad_side)
            sl = _mask_to_slice(mask)

            noisy_sl = noisy[sl]
            clean_sl = clean[sl] if clean is not None else None
            noise_sl = noise_raw[sl] if noise_raw is not None else None
            times_sl = times[sl] if (times is not None and times.size == noisy.size) else None

            glitch_sl = None
            if glitch_raw is not None:
                if glitch_raw.size == noisy.size:
                    glitch_sl = glitch_raw[sl]
                elif glitch_raw.size == noisy_sl.size:
                    glitch_sl = glitch_raw
                else:
                    glitch_sl = None

            # Load glitch metadata when available.

            glitch_meta_list = _read_glitch_meta_list(f, idx)
            glitch_meta_dom = None
            if glitch_meta_list is None:
                glitch_meta_dom = _dominant_glitch_meta_from_scalars(f, idx)

            P_sl = _interp_psd_to_length(P, noisy_sl.size, fs)

            # Apply the whitening convention stored with the checkpoint.

            noisy_w, psd_info = whiten_with_psd_safe(noisy_sl, P_sl, fs=fs, f_low=f_low, scale=whiten_scale)
            clean_w = None
            if clean_sl is not None:
                clean_w, _ = whiten_with_psd_safe(clean_sl, P_sl, fs=fs, f_low=f_low, scale=whiten_scale)
            noise_w = None
            if noise_sl is not None:
                noise_w, _ = whiten_with_psd_safe(noise_sl, P_sl, fs=fs, f_low=f_low, scale=whiten_scale)

            # Compute the per-sample normalisation scale.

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
            clean_norm = np.clip(clean_w / sigma, -clamp_val, clamp_val) if clean_w is not None else None

            # Assemble the measurement and metadata conditioning channels.

            f_median_raw, f_median_key = (0.0, None)
            f_median_norm = 0.0
            meta_t = None

            L = noisy_norm.shape[0]
            y_t = torch.from_numpy(noisy_norm[None, None, :]).to(device).float()

            if meta_enabled:
                f_median_raw, f_median_key = _read_f_median_scalar(f, idx, preferred_keys=sca_keys)

                meta_asmb = np.asarray([f_median_raw], dtype=np.float32)
                meta_asmb = np.nan_to_num(meta_asmb, nan=0.0, posinf=0.0, neginf=0.0)

                if meta_mean is not None and meta_std is not None:
                    meta_vec = (meta_asmb - meta_mean) / (meta_std + 1e-8)
                else:
                    meta_vec = meta_asmb

                f_median_norm = float(meta_vec[0])

                meta_t = torch.from_numpy(meta_vec[None]).to(device).float()
                fft_channels = meta_t.view(1, 1, 1).expand(-1, -1, L)
                cond = torch.cat([y_t, fft_channels], dim=1)
            else:
                meta_t = None
                cond = y_t

            cond_ch = int(cond.shape[1])
            if cond_ch != cond_in_ch_ckpt:
                raise RuntimeError(
                    "cond channels mismatch: cond has %d ch but ckpt cond_in_ch=%d"
                    % (cond_ch, cond_in_ch_ckpt)
                )
            if (cond_ch + 2) != in_ch_ckpt:
                raise RuntimeError(
                    "model input channels mismatch: (1 + cond_ch + 1)=%d but ckpt in_ch=%d"
                    % (cond_ch + 2, in_ch_ckpt)
                )

            # Generate the requested diffusion reconstruction ensemble.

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
                    sigma_x0=float(args.sigma_x0),
                    schedule=str(args.schedule),
                    eta_lowt=float(args.eta_lowt),
                    eta_tcut=int(args.eta_tcut),
                    selfcond_ema=float(args.selfcond_ema),
                    amp_enabled=amp_enabled,
                )
                outs.append(out.astype(np.float64))

            stack_norm = np.stack(outs, axis=0).astype(np.float64)
            recon_norm = stack_norm.mean(axis=0).astype(np.float64)

            unc_mode = _resolve_uncertainty_mode(args.uncertainty, int(stack_norm.shape[0]))

            stack_w = stack_norm * sigma
            recon_w = stack_w.mean(axis=0).astype(np.float64)

            recon_norm_lo, recon_norm_hi = None, None
            recon_w_lo, recon_w_hi = None, None
            recon_td_lo, recon_td_hi = None, None
            stack_td = None

            if unc_mode != "none" and int(stack_norm.shape[0]) >= 2:
                if str(args.plot_domain).lower() in ("norm", "tri"):
                    recon_norm_lo, recon_norm_hi = _compute_band_from_stack(
                        stack_norm, unc_mode, float(args.unc_scale), float(args.unc_q_lo), float(args.unc_q_hi)
                    )
                if str(args.plot_domain).lower() in ("w", "tri"):
                    recon_w_lo, recon_w_hi = _compute_band_from_stack(
                        stack_w, unc_mode, float(args.unc_scale), float(args.unc_q_lo), float(args.unc_q_hi)
                    )

            # Convert the ensemble reconstruction back to the time domain.

            recon_td = unwhiten_with_psd_safe(recon_w, P_sl, fs=fs, f_low=f_low, scale=whiten_scale)

            if unc_mode != "none" and int(stack_norm.shape[0]) >= 2 and str(args.plot_domain).lower() in ("td", "tri"):
                td_list = []
                for k in range(int(stack_w.shape[0])):
                    recon_td_k = unwhiten_with_psd_safe(stack_w[k], P_sl, fs=fs, f_low=f_low, scale=whiten_scale)
                    td_list.append(np.asarray(recon_td_k, dtype=np.float64))
                stack_td = np.stack(td_list, axis=0)
                recon_td_lo, recon_td_hi = _compute_band_from_stack(
                    stack_td, unc_mode, float(args.unc_scale), float(args.unc_q_lo), float(args.unc_q_hi)
                )

            clean_td_filt = None
            info_dbg = None
            if clean_sl is not None:
                clean_w_dbg, info_dbg = whiten_with_psd_safe(clean_sl, P_sl, fs=fs, f_low=f_low, scale=whiten_scale)
                clean_td_filt = unwhiten_with_psd_safe(clean_w_dbg, P_sl, fs=fs, f_low=f_low, scale=whiten_scale)

            noisy_td_filt = unwhiten_with_psd_safe(noisy_w, P_sl, fs=fs, f_low=f_low, scale=whiten_scale)
            recon_td_blend = _blend_recon_with_noisy_on_killed_bins(recon_td, noisy_sl, P_sl, fs, f_low)

            recon_w_check, info_r = whiten_with_psd_safe(recon_td, P_sl, fs=fs, f_low=f_low, scale=whiten_scale)
            err_recon_w = recon_w_check - recon_w
            inv_relerr = float(_rms(err_recon_w) / max(_rms(recon_w), 1e-300))

            frac_sat_noisy_norm = _frac_saturated(noisy_norm, clamp_val)
            frac_sat_recon_norm = _frac_saturated(recon_norm, clamp_val)

            alpha_td = float("nan")
            corr_td = float("nan")
            if clean_td_filt is not None:
                alpha_td = _fit_scale(recon_td, clean_td_filt)
                corr_td = _corr(recon_td, clean_td_filt)

            alpha_w = float("nan")
            corr_w = float("nan")
            if clean_w is not None:
                alpha_w = _fit_scale(recon_w, clean_w)
                corr_w = _corr(recon_w, clean_w)

            # Optionally report preprocessing and domain-consistency diagnostics.

            if bool(args.domain_check):
                if clean_sl is not None and clean_td_filt is not None and info_dbg is not None:
                    diff = clean_sl - clean_td_filt
                    print(
                        "[domain-check] idx=%d RMS(clean_raw)=%.3e RMS(clean_filt)=%.3e RMS(diff)=%.3e frac_bins_killed=%.3f frac_psd_bad=%.3f"
                        % (idx, _rms(clean_sl), _rms(clean_td_filt), _rms(diff), info_dbg["frac_bins_killed"], info_dbg["frac_psd_bad"])
                    )

                print(
                    "[domain-check] idx=%d RMS(recon_w)=%.3e RMS(whiten(recon_td))=%.3e RMS(err)=%.3e relerr=%.3e frac_bins_killed=%.3f"
                    % (idx, _rms(recon_w), _rms(recon_w_check), _rms(err_recon_w), inv_relerr, info_r["frac_bins_killed"])
                )

                P_dbg = np.asarray(P_sl, dtype=np.float64).reshape(-1)
                print(
                    "[psd-check] idx=%d P_min=%.3e P_max=%.3e P_mean=%.3e P_std=%.3e"
                    % (idx, np.nanmin(P_dbg), np.nanmax(P_dbg), np.nanmean(P_dbg), np.nanstd(P_dbg))
                )

                print(
                    "[sigma-check] idx=%d sigma=%.6g clamp=%.3g frac_sat_noisy_norm=%.4f frac_sat_recon_norm=%.4f"
                    % (idx, sigma, clamp_val, frac_sat_noisy_norm, frac_sat_recon_norm)
                )

                if clean_td_filt is not None:
                    print(
                        "[shape-check] idx=%d alpha_td_fit=%.4g corr_td=%.4f rms_clean_filt_td=%.3e rms_recon_td=%.3e"
                        % (idx, alpha_td, corr_td, _rms(clean_td_filt), _rms(recon_td))
                    )
                if clean_w is not None:
                    print(
                        "[shape-check] idx=%d alpha_w_fit=%.4g corr_w=%.4f rms_clean_w=%.3e rms_recon_w=%.3e"
                        % (idx, alpha_w, corr_w, _rms(clean_w), _rms(recon_w))
                    )

                if args.domain_check_save_idx is not None and int(args.domain_check_save_idx) == int(idx):
                    freqs, bad, low, kill = _kill_mask_from_psd(P_sl, noisy_sl.size, fs, f_low)
                    np.save(os.path.join(dbg_dir, "debug_idx_%d_clean_raw.npy" % idx), np.asarray(clean_sl, dtype=np.float32) if clean_sl is not None else np.zeros(1, dtype=np.float32))
                    np.save(os.path.join(dbg_dir, "debug_idx_%d_clean_filt.npy" % idx), np.asarray(clean_td_filt, dtype=np.float32) if clean_td_filt is not None else np.zeros(1, dtype=np.float32))
                    np.save(os.path.join(dbg_dir, "debug_idx_%d_noisy_raw.npy" % idx), np.asarray(noisy_sl, dtype=np.float32))
                    np.save(os.path.join(dbg_dir, "debug_idx_%d_noisy_td_filt.npy" % idx), np.asarray(noisy_td_filt, dtype=np.float32))
                    np.save(os.path.join(dbg_dir, "debug_idx_%d_noisy_w.npy" % idx), np.asarray(noisy_w, dtype=np.float32))
                    np.save(os.path.join(dbg_dir, "debug_idx_%d_noisy_norm.npy" % idx), np.asarray(noisy_norm, dtype=np.float32))
                    np.save(os.path.join(dbg_dir, "debug_idx_%d_recon_td.npy" % idx), np.asarray(recon_td, dtype=np.float32))
                    np.save(os.path.join(dbg_dir, "debug_idx_%d_recon_td_blend.npy" % idx), np.asarray(recon_td_blend, dtype=np.float32))
                    np.save(os.path.join(dbg_dir, "debug_idx_%d_recon_w.npy" % idx), np.asarray(recon_w, dtype=np.float32))
                    np.save(os.path.join(dbg_dir, "debug_idx_%d_recon_w_check.npy" % idx), np.asarray(recon_w_check, dtype=np.float32))
                    np.save(os.path.join(dbg_dir, "debug_idx_%d_recon_norm.npy" % idx), np.asarray(recon_norm, dtype=np.float32))
                    np.save(os.path.join(dbg_dir, "debug_idx_%d_psd.npy" % idx), np.asarray(P_sl, dtype=np.float64))
                    np.save(os.path.join(dbg_dir, "debug_idx_%d_freqs.npy" % idx), np.asarray(freqs, dtype=np.float64))
                    np.save(os.path.join(dbg_dir, "debug_idx_%d_killmask.npy" % idx), np.asarray(kill.astype(np.int8), dtype=np.int8))
                    with open(os.path.join(dbg_dir, "debug_idx_%d_scalars.json" % idx), "w") as jf:
                        json.dump(
                            {
                                "idx": int(idx),
                                "fs": float(fs),
                                "f_low": float(f_low),
                                "sigma": float(sigma),
                                "clamp": float(clamp_val),
                                "alpha_td_fit_to_clean_filt": float(alpha_td),
                                "alpha_w_fit_to_clean_w": float(alpha_w),
                                "corr_td_to_clean_filt": float(corr_td),
                                "corr_w_to_clean_w": float(corr_w),
                                "inv_relerr_recon_w": float(inv_relerr),
                                "psd_info_noisy": psd_info,
                                "psd_info_reconcheck": info_r,
                            },
                            jf,
                            indent=2,
                        )
                    _log("[domain-check] saved debug arrays -> %s" % dbg_dir)

            # Select the time-domain reference used for plotting and metrics.

            td_mode = str(args.plot_clean_td).lower().strip()
            if td_mode == "raw":
                td_clean_ref = clean_sl
                td_noisy_ref = noisy_sl
                td_recon_ref = recon_td_blend
            else:
                td_clean_ref = clean_td_filt if clean_td_filt is not None else clean_sl
                td_noisy_ref = noisy_td_filt
                td_recon_ref = recon_td

            td_recon_lo_ref = recon_td_lo
            td_recon_hi_ref = recon_td_hi
            if td_mode == "raw" and stack_td is not None and unc_mode != "none":
                td_ref_list = []
                for k in range(int(stack_td.shape[0])):
                    td_ref_list.append(
                        _blend_recon_with_noisy_on_killed_bins(stack_td[k], noisy_sl, P_sl, fs, f_low)
                    )
                stack_td_ref = np.stack(td_ref_list, axis=0)
                td_recon_lo_ref, td_recon_hi_ref = _compute_band_from_stack(
                    stack_td_ref, unc_mode, float(args.unc_scale), float(args.unc_q_lo), float(args.unc_q_hi)
                )

            # Compute reconstruction metrics.

            snr_noisy = float("nan")
            snr_recon = float("nan")
            mse_noisy = float("nan")
            mse_recon = float("nan")

            if clean_sl is not None:
                eps = float(args.snr_eps)
                demean = bool(args.snr_demean)
                dom = str(args.plot_domain).lower()

                if dom == "td" or dom == "tri":
                    if td_clean_ref is not None:
                        snr_noisy, mse_noisy = snr_and_mse(td_clean_ref, td_noisy_ref, eps=eps, demean=demean)
                        snr_recon, mse_recon = snr_and_mse(td_clean_ref, td_recon_ref, eps=eps, demean=demean)
                elif dom == "w":
                    if clean_w is not None:
                        snr_noisy, mse_noisy = snr_and_mse(clean_w, noisy_w, eps=eps, demean=demean)
                        snr_recon, mse_recon = snr_and_mse(clean_w, recon_w, eps=eps, demean=demean)
                else:
                    if clean_norm is not None:
                        snr_noisy, mse_noisy = snr_and_mse(clean_norm, noisy_norm, eps=eps, demean=demean)
                        snr_recon, mse_recon = snr_and_mse(clean_norm, recon_norm, eps=eps, demean=demean)

            snr_improve = float("nan")
            if np.isfinite(snr_recon) and np.isfinite(snr_noisy):
                snr_improve = float(snr_recon / max(snr_noisy, 1e-300))

            match_noisy = float("nan")
            match_recon = float("nan")
            if clean_sl is not None:
                if have_pycbc:
                    try:
                        match_noisy = _pycbc_match(td_clean_ref, td_noisy_ref, P_sl, fs, f_low, psd_mode=args.match_psd)
                    except Exception:
                        match_noisy = float("nan")
                    try:
                        match_recon = _pycbc_match(td_clean_ref, td_recon_ref, P_sl, fs, f_low, psd_mode=args.match_psd)
                    except Exception:
                        match_recon = float("nan")
                else:
                    match_noisy = _match_corr(td_clean_ref, td_noisy_ref)
                    match_recon = _match_corr(td_clean_ref, td_recon_ref)

            # Append per-sample reconstruction metrics.

            row_metrics = {
                "idx": int(idx),
                "m1": float(m1),
                "m2": float(m2),
                "snr_noisy": float(snr_noisy),
                "snr_recon": float(snr_recon),
                "snr_improve": float(snr_improve),
                "mse_noisy": float(mse_noisy),
                "mse_recon": float(mse_recon),
                "match_noisy": float(match_noisy),
                "match_recon": float(match_recon),
                "f_median_used_key": str(f_median_key) if (f_median_key is not None) else "",
                "f_median_raw": float(f_median_raw),
                "f_median_norm": float(f_median_norm),
            }
            if args.metrics_extra:
                P_dbg = np.asarray(P_sl, dtype=np.float64).reshape(-1)
                row_metrics.update(
                    {
                        "sigma": float(sigma),
                        "clamp": float(clamp_val),
                        "frac_sat_noisy_norm": float(frac_sat_noisy_norm),
                        "frac_sat_recon_norm": float(frac_sat_recon_norm),
                        "rms_clean_td": float(_rms(clean_sl)) if clean_sl is not None else float("nan"),
                        "rms_clean_filt_td": float(_rms(clean_td_filt)) if clean_td_filt is not None else float("nan"),
                        "rms_recon_td": float(_rms(td_recon_ref)) if td_recon_ref is not None else float("nan"),
                        "rms_clean_w": float(_rms(clean_w)) if clean_w is not None else float("nan"),
                        "rms_recon_w": float(_rms(recon_w)),
                        "alpha_td_fit_to_clean_filt": float(alpha_td),
                        "alpha_w_fit_to_clean_w": float(alpha_w),
                        "corr_td_to_clean_filt": float(corr_td),
                        "corr_w_to_clean_w": float(corr_w),
                        "inv_relerr_recon_w": float(inv_relerr),
                        "psd_min": float(np.nanmin(P_dbg)),
                        "psd_max": float(np.nanmax(P_dbg)),
                        "psd_mean": float(np.nanmean(P_dbg)),
                        "psd_std": float(np.nanstd(P_dbg)),
                        "frac_bins_killed": float(psd_info["frac_bins_killed"]),
                        "frac_psd_bad": float(psd_info["frac_psd_bad"]),
                    }
                )
            _append_csv_row(metrics_csv, metrics_fields, row_metrics)

            # Append frequency-domain diagnostic features.

            if clean_sl is not None and td_clean_ref is not None and td_noisy_ref is not None and td_recon_ref is not None:
                feat_clean = compute_fft_features_td(td_clean_ref, fs=fs, f_low=f_low)
                feat_noisy = compute_fft_features_td(td_noisy_ref, fs=fs, f_low=f_low)
                feat_recon = compute_fft_features_td(td_recon_ref, fs=fs, f_low=f_low)

                row = {
                    "idx": int(idx),
                    "m1": float(m1),
                    "m2": float(m2),
                    "f_low_hz": float(f_low),
                }
                for k in FFT_FEATURE_KEYS:
                    c = float(feat_clean.get(k, float("nan")))
                    n = float(feat_noisy.get(k, float("nan")))
                    r = float(feat_recon.get(k, float("nan")))
                    row["clean_%s" % k] = c
                    row["noisy_%s" % k] = n
                    row["recon_%s" % k] = r
                    row["noisy_minus_clean_%s" % k] = float(n - c) if (np.isfinite(n) and np.isfinite(c)) else float("nan")
                    row["recon_minus_clean_%s" % k] = float(r - c) if (np.isfinite(r) and np.isfinite(c)) else float("nan")

                _append_csv_row(fft_csv, fft_fields, row)

            # Cache traces required for composite grid figures.

            if str(args.figure_mode).lower().strip() in ("grid1x3", "grid3x3"):
                dom_grid = str(args.plot_domain).lower().strip()
                if dom_grid == "tri":
                    dom_grid = "td"

                x_grid = (np.arange(noisy_sl.size) / fs) if (times_sl is None) else times_sl
                meas_grid = None
                clean_grid = None
                recon_grid = None
                lo_grid = None
                hi_grid = None

                if dom_grid == "td":
                    meas_grid = td_noisy_ref
                    clean_grid = td_clean_ref
                    recon_grid = td_recon_ref
                    lo_grid = td_recon_lo_ref
                    hi_grid = td_recon_hi_ref
                elif dom_grid == "w":
                    meas_grid = noisy_w
                    clean_grid = clean_w
                    recon_grid = recon_w
                    lo_grid = recon_w_lo
                    hi_grid = recon_w_hi
                else:
                    dom_grid = "norm"
                    meas_grid = noisy_norm
                    clean_grid = clean_norm
                    recon_grid = recon_norm
                    lo_grid = recon_norm_lo
                    hi_grid = recon_norm_hi

                if meas_grid is not None and recon_grid is not None:
                    grid_records.append(
                        {
                            "idx": int(idx),
                            "m1": float(m1),
                            "m2": float(m2),
                            "q": float(_mass_ratio_q(m1, m2)),
                            "snr": float(snr_inj),
                            "match": float(match_recon),
                            "domain": str(dom_grid),
                            "x": np.asarray(x_grid, dtype=np.float64).copy(),
                            "measurement": np.asarray(meas_grid, dtype=np.float64).copy(),
                            "clean": np.asarray(clean_grid, dtype=np.float64).copy() if clean_grid is not None else None,
                            "recon": np.asarray(recon_grid, dtype=np.float64).copy(),
                            "lo": np.asarray(lo_grid, dtype=np.float64).copy() if lo_grid is not None else None,
                            "hi": np.asarray(hi_grid, dtype=np.float64).copy() if hi_grid is not None else None,
                            "show_measurement": bool(str(args.plot_mode).lower().strip() == "all"),
                        }
                    )

            # Save per-sample diagnostic figures when requested.

            should_plot = int(args.plot_every) > 0 and (int(idx) % int(args.plot_every) == 0)
            if should_plot:
                dom = str(args.plot_domain).lower()
                x = (np.arange(noisy_sl.size) / fs) if (times_sl is None) else times_sl

                spans = []
                centers = []
                labels = []

                gh = str(args.glitch_highlight).lower().strip()
                if gh != "none":
                    use_meta = (gh in ("auto", "meta"))
                    use_data = (gh in ("auto", "data"))

                    if use_meta:
                        meta_use = glitch_meta_list
                        if meta_use is None:
                            meta_use = glitch_meta_dom
                        spans, centers, labels = _spans_from_meta_list(meta_use, win_sigma=float(args.glitch_win_sigma))

                    if (len(spans) == 0) and use_data and (glitch_sl is not None):
                        spans = _infer_spans_from_glitch_waveform(x, glitch_sl, thr_frac=float(args.glitch_thr_frac))
                        centers = []
                        labels = []

                glitch_td = None
                glitch_w = None
                glitch_norm = None
                glitch_td_plot = None
                if args.plot_glitch_trace and (glitch_sl is not None):
                    glitch_td = np.asarray(glitch_sl, dtype=np.float64)
                    glitch_w, _ = whiten_with_psd_safe(glitch_td, P_sl, fs=fs, f_low=f_low, scale=whiten_scale)
                    glitch_norm = np.clip(glitch_w / sigma, -clamp_val, clamp_val)
                    if td_mode == "raw":
                        glitch_td_plot = glitch_td
                    else:
                        glitch_td_plot = unwhiten_with_psd_safe(glitch_w, P_sl, fs=fs, f_low=f_low, scale=whiten_scale)

                if args.plot_psd:
                    _plot_psd(
                        os.path.join(plots_dir, "idx_%d_psd.png" % idx),
                        P_sl,
                        fs=fs,
                        f_low=f_low,
                        title="idx=%d PSD (mode=%s scale=%s)" % (idx, str(preproc.get("whiten_mode", "")), whiten_scale),
                    )

                if args.plot_spectrum:
                    _plot_spectrum_compare(
                        os.path.join(plots_dir, "idx_%d_spectrum.png" % idx),
                        fs=fs,
                        f_low=f_low,
                        clean_td=td_clean_ref,
                        noisy_td=td_noisy_ref,
                        recon_td=td_recon_ref,
                        clean_w=clean_w,
                        noisy_w=noisy_w,
                        recon_w=recon_w,
                        title="idx=%d spectrum compare (td_ref=%s)" % (idx, td_mode),
                    )

                if dom == "tri":
                    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)

                    ax = axes[0]
                    _apply_glitch_highlight(ax, spans, centers=centers, labels=labels, alpha=float(args.glitch_highlight_alpha))
                    if args.plot_mode == "all":
                        ax.plot(x, td_noisy_ref, lw=1.0, label="Measurement", alpha=0.65, color="tab:green", zorder=1)
                    if td_recon_lo_ref is not None and td_recon_hi_ref is not None:
                        ax.fill_between(
                            x, td_recon_lo_ref, td_recon_hi_ref,
                            alpha=0.38,
                            label="Diffusion uncertainty",
                            color="tab:orange",
                            zorder=2
                        )
                    ax.plot(x, td_recon_ref, lw=1.8, label="Diffusion model prediction", color="tab:orange", zorder=4)

                    if clean_sl is not None and args.plot_mode in ["all", "cr"]:
                        mode = td_mode
                        if mode in ("raw", "both"):
                            ax.plot(x, clean_sl, lw=1.0, label="Clean waveform", alpha=0.75, color="tab:purple", zorder=5)
                        if mode in ("filt", "both") and clean_td_filt is not None:
                            ax.plot(x, clean_td_filt, lw=1.0, label="Filtered clean waveform", alpha=0.70, color="tab:purple", zorder=5)

                    if args.plot_fit_scale and clean_td_filt is not None and np.isfinite(alpha_td):
                        ax.plot(x, alpha_td * recon_td, lw=1.0, label="Scaled reconstruction (alpha=%.3g)" % alpha_td, alpha=0.9)

                    if args.plot_glitch_trace and (glitch_td_plot is not None) and args.plot_mode == "all":
                        gplot, fac = _scale_trace_to_fraction(glitch_td_plot, td_noisy_ref, frac=float(args.glitch_trace_frac))
                        ax.plot(x, gplot, lw=1.4, label="Glitch", alpha=0.9)

                    ax.set_ylabel("Strain")
                    ax.grid(True, ls=":", alpha=0.5)
                    ax.legend(frameon=False, fontsize=9)

                    ax = axes[1]
                    _apply_glitch_highlight(ax, spans, centers=centers, labels=labels, alpha=float(args.glitch_highlight_alpha))
                    if args.plot_mode == "all":
                        ax.plot(x, noisy_w, lw=1.0, label="Measurement", alpha=0.65, color="tab:green", zorder=1)
                    if recon_w_lo is not None and recon_w_hi is not None:
                        ax.fill_between(
                            x, recon_w_lo, recon_w_hi,
                            alpha=0.38,
                            label="Diffusion uncertainty",
                            color="tab:orange",
                            zorder=2
                        )
                    ax.plot(x, recon_w, lw=1.8, label="Diffusion model prediction", color="tab:orange", zorder=4)
                    ax.plot(x, recon_w_check, lw=1.0, label="Whitened reconstruction check", alpha=0.8)
                    if clean_w is not None and args.plot_mode in ["all", "cr"]:
                        ax.plot(x, clean_w, lw=1.0, label="Clean waveform", alpha=0.75, color="tab:purple", zorder=5)
                    if args.plot_fit_scale and clean_w is not None and np.isfinite(alpha_w):
                        ax.plot(x, alpha_w * recon_w, lw=1.0, label="Scaled whitened reconstruction (alpha=%.3g)" % alpha_w, alpha=0.9)
                    if args.plot_glitch_trace and (glitch_w is not None) and args.plot_mode == "all":
                        gplot, fac = _scale_trace_to_fraction(glitch_w, noisy_w, frac=float(args.glitch_trace_frac))
                        ax.plot(x, gplot, lw=1.4, label="Glitch", alpha=0.9)
                    ax.set_ylabel("Whitened")
                    ax.grid(True, ls=":", alpha=0.5)
                    ax.legend(frameon=False, fontsize=9)

                    ax = axes[2]
                    _apply_glitch_highlight(ax, spans, centers=centers, labels=labels, alpha=float(args.glitch_highlight_alpha))
                    if args.plot_mode == "all":
                        ax.plot(x, noisy_norm, lw=1.0, label="Measurement", alpha=0.65, color="tab:green", zorder=1)
                    if recon_norm_lo is not None and recon_norm_hi is not None:
                        ax.fill_between(
                            x, recon_norm_lo, recon_norm_hi,
                            alpha=0.38,
                            label="Diffusion uncertainty",
                            color="tab:orange",
                            zorder=2
                        )
                    ax.plot(x, recon_norm, lw=1.8, label="Diffusion model prediction", color="tab:orange", zorder=4)
                    if clean_norm is not None and args.plot_mode in ["all", "cr"]:
                        ax.plot(x, clean_norm, lw=1.0, label="Clean waveform", alpha=0.75, color="tab:purple", zorder=5)
                    if args.plot_glitch_trace and (glitch_norm is not None) and args.plot_mode == "all":
                        gplot, fac = _scale_trace_to_fraction(glitch_norm, noisy_norm, frac=float(args.glitch_trace_frac))
                        ax.plot(x, gplot, lw=1.4, label="Glitch", alpha=0.9)
                    ax.set_ylabel("Normalised")
                    ax.set_xlabel("Time (s)")
                    ax.grid(True, ls=":", alpha=0.5)
                    ax.legend(frameon=False, fontsize=9)

                    title_meta = glitch_meta_list if (glitch_meta_list is not None and len(glitch_meta_list) > 0) else glitch_meta_dom
                    ttl = _build_plot_title(
                        args.plot_title,
                        idx=idx,
                        m1=m1,
                        m2=m2,
                        snr_inj=snr_inj,
                        match_recon=match_recon,
                        title_metric=args.title_metric,
                        title_mass_mode=args.title_mass_mode,
                        **_build_glitch_title_context(title_meta)
                    )
                    fig.suptitle(ttl)

                    if args.xlim_min is not None or args.xlim_max is not None:
                        for ax_i in axes:
                            ax_i.set_xlim(left=args.xlim_min, right=args.xlim_max)

                    fig.tight_layout(rect=[0, 0, 1, 0.97])
                    outp = os.path.join(plots_dir, "idx_%d_tri.png" % idx)
                    fig.savefig(outp, dpi=140, bbox_inches="tight")
                    plt.close(fig)

                else:
                    fig, ax = plt.subplots(figsize=(10, 4))
                    _apply_glitch_highlight(ax, spans, centers=centers, labels=labels, alpha=float(args.glitch_highlight_alpha))

                    if dom == "td":
                        if args.plot_mode == "all":
                            ax.plot(x, td_noisy_ref, lw=1.0, label="Measurement", alpha=0.65, color="tab:green", zorder=1)
                        if td_recon_lo_ref is not None and td_recon_hi_ref is not None:
                            ax.fill_between(
                                x, td_recon_lo_ref, td_recon_hi_ref,
                                alpha=0.38,
                                label="Diffusion uncertainty",
                                color="tab:orange",
                                zorder=2
                            )
                        ax.plot(x, td_recon_ref, lw=1.8, label="Diffusion model prediction", color="tab:orange", zorder=4)

                        if clean_sl is not None and args.plot_mode in ["all", "cr"]:
                            mode = td_mode
                            if mode in ("raw", "both"):
                                ax.plot(x, clean_sl, lw=1.0, label="Clean waveform", alpha=0.75, color="tab:purple", zorder=5)
                            if mode in ("filt", "both") and clean_td_filt is not None:
                                ax.plot(x, clean_td_filt, lw=1.0, label="Filtered clean waveform", alpha=0.70, color="tab:purple", zorder=5)

                        if args.plot_fit_scale and clean_td_filt is not None and np.isfinite(alpha_td):
                            ax.plot(x, alpha_td * recon_td, lw=1.0, label="Scaled reconstruction (alpha=%.3g)" % alpha_td, alpha=0.9)

                        if args.plot_glitch_trace and (glitch_td_plot is not None) and args.plot_mode == "all":
                            gplot, fac = _scale_trace_to_fraction(glitch_td_plot, td_noisy_ref, frac=float(args.glitch_trace_frac))
                            ax.plot(x, gplot, lw=1.4, label="Glitch", alpha=0.9)

                        ax.set_ylabel("Strain")

                    elif dom == "w":
                        if args.plot_mode == "all":
                            ax.plot(x, noisy_w, lw=1.0, label="Measurement", alpha=0.65, color="tab:green", zorder=1)
                        if recon_w_lo is not None and recon_w_hi is not None:
                            ax.fill_between(
                                x, recon_w_lo, recon_w_hi,
                                alpha=0.38,
                                label="Diffusion uncertainty",
                                color="tab:orange",
                                zorder=2
                            )
                        ax.plot(x, recon_w, lw=1.8, label="Diffusion model prediction", color="tab:orange", zorder=4)
                        ax.plot(x, recon_w_check, lw=1.0, label="Whitened reconstruction check", alpha=0.8)
                        if clean_w is not None and args.plot_mode in ["all", "cr"]:
                            ax.plot(x, clean_w, lw=1.0, label="Clean waveform", alpha=0.75, color="tab:purple", zorder=5)
                        if args.plot_fit_scale and clean_w is not None and np.isfinite(alpha_w):
                            ax.plot(x, alpha_w * recon_w, lw=1.0, label="Scaled whitened reconstruction (alpha=%.3g)" % alpha_w, alpha=0.9)
                        if args.plot_glitch_trace and (glitch_w is not None) and args.plot_mode == "all":
                            gplot, fac = _scale_trace_to_fraction(glitch_w, noisy_w, frac=float(args.glitch_trace_frac))
                            ax.plot(x, gplot, lw=1.4, label="Glitch", alpha=0.9)
                        ax.set_ylabel("Whitened amplitude")

                    else:
                        if args.plot_mode == "all":
                            ax.plot(x, noisy_norm, lw=1.0, label="Measurement", alpha=0.65, color="tab:green", zorder=1)
                        if recon_norm_lo is not None and recon_norm_hi is not None:
                            ax.fill_between(
                                x, recon_norm_lo, recon_norm_hi,
                                alpha=0.38,
                                label="Diffusion uncertainty",
                                color="tab:orange",
                                zorder=2
                            )
                        ax.plot(x, recon_norm, lw=1.8, label="Diffusion model prediction", color="tab:orange", zorder=4)
                        if clean_norm is not None and args.plot_mode in ["all", "cr"]:
                            ax.plot(x, clean_norm, lw=1.0, label="Clean waveform", alpha=0.75, color="tab:purple", zorder=5)
                        if args.plot_glitch_trace and (glitch_norm is not None) and args.plot_mode == "all":
                            gplot, fac = _scale_trace_to_fraction(glitch_norm, noisy_norm, frac=float(args.glitch_trace_frac))
                            ax.plot(x, gplot, lw=1.4, label="Glitch", alpha=0.9)
                        ax.set_ylabel("Normalised amplitude")

                    ax.set_xlabel("Time (s)")
                    title_meta = glitch_meta_list if (glitch_meta_list is not None and len(glitch_meta_list) > 0) else glitch_meta_dom
                    ttl = _build_plot_title(
                        args.plot_title,
                        idx=idx,
                        m1=m1,
                        m2=m2,
                        snr_inj=snr_inj,
                        match_recon=match_recon,
                        title_metric=args.title_metric,
                        title_mass_mode=args.title_mass_mode,
                        **_build_glitch_title_context(title_meta)
                    )
                    ax.set_title(ttl)

                    if args.xlim_min is not None or args.xlim_max is not None:
                        ax.set_xlim(left=args.xlim_min, right=args.xlim_max)

                    ax.grid(True, ls=":", alpha=0.5)
                    ax.legend(frameon=False, fontsize=9)
                    fig.tight_layout()

                    outp = os.path.join(plots_dir, "idx_%d.png" % idx)
                    fig.savefig(outp, dpi=140, bbox_inches="tight")
                    plt.close(fig)

            # Optionally save reconstructed time-domain arrays.

            if int(args.save_npy_every) > 0 and (int(idx) % int(args.save_npy_every) == 0):
                np.save(os.path.join(npy_dir, "idx_%d.npy" % idx), np.asarray(td_recon_ref, dtype=np.float32))

            # Report per-sample progress.

            if int(args.print_every) > 0 and ((it % int(args.print_every)) == 0):
                dt = time.time() - t0_wall
                msg = (
                    "[progress] idx=%d done in %.2fs | unc=%s | SNR(noisy)=%.3g SNR(recon)=%.3g SNR_improve=%.3g | "
                    "MSE(noisy)=%.3g MSE(recon)=%.3g | match(noisy)=%.3f match(recon)=%.3f | "
                    "f_median_raw=%.4g f_median_norm=%.4g"
                    % (idx, dt, unc_mode, snr_noisy, snr_recon, snr_improve, mse_noisy, mse_recon, match_noisy, match_recon, f_median_raw, f_median_norm)
                )
                if tqdm is not None and hasattr(iterator, "write"):
                    iterator.write(msg)
                else:
                    _log(msg)

            if tqdm is not None and hasattr(iterator, "set_postfix"):
                iterator.set_postfix(
                    idx=int(idx),
                    snr=float(snr_recon) if np.isfinite(snr_recon) else float("nan"),
                    match=float(match_recon) if np.isfinite(match_recon) else float("nan"),
                    td=str(td_mode),
                )

            processed_ok += 1

    if str(args.figure_mode).lower().strip() in ("grid1x3", "grid3x3"):
        # Preserve --idx_list order exactly. No mass, q, or SNR sorting is allowed
        # here because panel position is controlled by the requested index order.
        rec_by_idx = {int(rec["idx"]): rec for rec in grid_records}
        ordered_grid_records = [rec_by_idx[int(i)] for i in idxs if int(i) in rec_by_idx]
        saved_grids = _plot_grid_records(ordered_grid_records, plots_dir, args)
        for gp in saved_grids:
            _vlog("[out] %s: %s" % (str(args.figure_mode), gp))

    # Report completion and output locations.

    _log("[done] processed %d idxs in %.2fs" % (processed_ok, time.time() - t_all0))
    _log("[out] %s" % outdir)
    _vlog("[out] metrics_csv: %s" % metrics_csv)
    _vlog("[out] fft_csv: %s" % fft_csv)
    _vlog("[out] run_config: %s" % os.path.join(outdir, "run_config.json"))


# -----------------------------------------------------------------------------
# Entry point
# -----------------------------------------------------------------------------

if __name__ == "__main__":
    main()

