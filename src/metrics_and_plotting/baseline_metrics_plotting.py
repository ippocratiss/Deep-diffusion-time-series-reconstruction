#!/usr/bin/env python3
# -----------------------------------------------------------------------------
# Baseline metric sampling, inference orchestration, and plotting
# -----------------------------------------------------------------------------

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import h5py
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors


# -----------------------------------------------------------------------------
# Paths and logging
# -----------------------------------------------------------------------------

def abs_path(path: Optional[str]) -> Optional[str]:
    if path is None:
        return None
    return str(Path(path).expanduser().resolve())


def ensure_dir(path: str) -> None:
    if path:
        Path(path).expanduser().mkdir(parents=True, exist_ok=True)


def log(args, msg: str, verbose_only: bool = False) -> None:
    if getattr(args, "quiet", False):
        return
    if verbose_only and not getattr(args, "verbose", False):
        return
    print(msg, flush=True)


# -----------------------------------------------------------------------------
# CSV utilities
# -----------------------------------------------------------------------------

def append_csv_row(path: str, fieldnames: Sequence[str], row: dict) -> None:
    ensure_dir(os.path.dirname(os.path.abspath(path)))
    exists = os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        if not exists:
            w.writeheader()
        w.writerow(row)


def load_csv_rows_by_idx(path: str) -> Dict[int, Dict[str, str]]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing csv: {path}")

    out: Dict[int, Dict[str, str]] = {}
    with open(path, "r", newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            if row is None or "idx" not in row:
                continue
            try:
                idx = int(float(row["idx"]))
            except Exception:
                continue
            out[idx] = row
    return out


# -----------------------------------------------------------------------------
# Numerical helpers
# -----------------------------------------------------------------------------

def safe_float(x, default=np.nan) -> float:
    try:
        return float(x)
    except Exception:
        return float(default)


def chirp_mass(m1: float, m2: float) -> float:
    if not (np.isfinite(m1) and np.isfinite(m2)):
        return float("nan")
    mt = float(m1 + m2)
    if mt <= 0.0:
        return float("nan")
    return float((m1 * m2) ** (3.0 / 5.0) / (mt ** (1.0 / 5.0) + 1e-300))


# -----------------------------------------------------------------------------
# HDF5 utilities
# -----------------------------------------------------------------------------

def read_masses_from_h5(h5_path: str) -> Tuple[np.ndarray, np.ndarray]:
    with h5py.File(h5_path, "r") as f:
        if ("label_m1" in f) and ("label_m2" in f):
            m1 = np.asarray(f["label_m1"][:], dtype=np.float64)
            m2 = np.asarray(f["label_m2"][:], dtype=np.float64)
        elif ("mass1" in f) and ("mass2" in f):
            m1 = np.asarray(f["mass1"][:], dtype=np.float64)
            m2 = np.asarray(f["mass2"][:], dtype=np.float64)
        else:
            raise KeyError("H5 missing masses: need label_m1,label_m2 or mass1,mass2")
    return m1, m2


def find_first_h5_key(h5: h5py.File, candidates: Sequence[str]) -> str:
    keys = set(list(h5.keys()))
    if not keys:
        raise KeyError("H5 has no datasets at root")
    lower_map = {k.lower(): k for k in keys}
    for c in candidates:
        if c in keys:
            return c
        lc = str(c).lower()
        if lc in lower_map:
            return lower_map[lc]
    raise KeyError("Could not find any of keys: %s" % str(list(candidates)))


# -----------------------------------------------------------------------------
# Column resolution
# -----------------------------------------------------------------------------

def find_first_existing_col(cols: Sequence[str], candidates: Sequence[str]) -> Optional[str]:
    cols_lower = {c.lower(): c for c in cols}
    for cand in candidates:
        if cand.lower() in cols_lower:
            return cols_lower[cand.lower()]
    return None


# -----------------------------------------------------------------------------
# Mass-combination index sampling
# -----------------------------------------------------------------------------

def cmd_make_idx_list_per_combo(args) -> None:
    ensure_dir(args.outdir)
    rng = np.random.default_rng(int(args.seed))

    m1, m2 = read_masses_from_h5(args.h5)
    N = int(m1.shape[0])

    combos: Dict[Tuple[float, float], List[int]] = {}
    for idx in range(N):
        a = float(m1[idx])
        b = float(m2[idx])
        if bool(args.unordered) and b > a:
            a, b = b, a
        a = round(a, int(args.round_dec))
        b = round(b, int(args.round_dec))
        key = (a, b)
        combos.setdefault(key, []).append(int(idx))

    keys = list(combos.keys())
    if args.max_combos is not None and len(keys) > int(args.max_combos):
        sel = rng.choice(len(keys), size=int(args.max_combos), replace=False)
        keys = [keys[int(i)] for i in sel]

    selected: List[int] = []
    rows: List[dict] = []

    for key in keys:
        idxs = combos[key]
        take = min(len(idxs), max(1, int(args.per_combo)))
        if len(idxs) <= take:
            pick = list(idxs)
        else:
            pick = list(rng.choice(idxs, size=take, replace=False))
        pick = [int(x) for x in pick]
        selected.extend(pick)
        rows.append(
            {
                "m1": key[0],
                "m2": key[1],
                "available": int(len(idxs)),
                "picked": int(len(pick)),
                "picked_indices": " ".join(str(x) for x in pick),
            }
        )

    selected = sorted(set(selected))

    idx_list_path = os.path.join(args.outdir, "idx_list.txt")
    with open(idx_list_path, "w") as f:
        f.write(",".join(str(i) for i in selected))

    csv_path = os.path.join(args.outdir, "combo_samples.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["m1", "m2", "available", "picked", "picked_indices"])
        w.writeheader()
        w.writerows(rows)

    summary = {
        "h5": abs_path(args.h5),
        "N": int(N),
        "unordered": bool(args.unordered),
        "round_dec": int(args.round_dec),
        "per_combo": int(args.per_combo),
        "max_combos": int(args.max_combos) if args.max_combos is not None else None,
        "unique_combos_considered": int(len(keys)),
        "total_indices_selected": int(len(selected)),
        "seed": int(args.seed),
        "idx_list_path": abs_path(idx_list_path),
    }
    with open(os.path.join(args.outdir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    log(args, "[done] selected %d indices from %d mass combos" % (len(selected), len(keys)))
    log(args, "[out] idx_list: %s" % idx_list_path, verbose_only=True)
    log(args, "[out] combos: %s" % csv_path, verbose_only=True)


# -----------------------------------------------------------------------------
# SNR against reconstruction match
# -----------------------------------------------------------------------------

def stratified_sample_indices(
    idx_all: np.ndarray,
    snr_all: np.ndarray,
    n_points: int,
    snr_min: float,
    snr_max: float,
    bin_width: float,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(int(seed))

    idx_all = np.asarray(idx_all, dtype=np.int64).reshape(-1)
    snr_all = np.asarray(snr_all, dtype=np.float64).reshape(-1)
    if idx_all.shape[0] != snr_all.shape[0]:
        raise ValueError("idx_all and snr_all must have the same length")

    ok = np.isfinite(snr_all) & (snr_all >= float(snr_min)) & (snr_all <= float(snr_max))
    idx_all = idx_all[ok]
    snr_all = snr_all[ok]

    if idx_all.size == 0:
        raise RuntimeError("No samples found in SNR range [%.3g, %.3g]." % (snr_min, snr_max))

    edges = np.arange(float(snr_min), float(snr_max) + float(bin_width) + 1e-12, float(bin_width))
    if edges.size < 2:
        edges = np.array([snr_min, snr_max], dtype=np.float64)

    bin_ids = np.digitize(snr_all, edges, right=False) - 1
    nbins = int(edges.size - 1)
    bin_ids = np.clip(bin_ids, 0, nbins - 1)

    per_bin: List[np.ndarray] = []
    for b in range(nbins):
        per_bin.append(idx_all[bin_ids == b])

    n_points = int(n_points)
    base = n_points // nbins
    rem = n_points - base * nbins
    targets = np.array([base] * nbins, dtype=np.int64)
    for b in range(min(rem, nbins)):
        targets[b] += 1

    chosen: List[int] = []
    chosen_bin: List[int] = []
    leftovers = 0

    for b in range(nbins):
        pool = per_bin[b]
        if pool.size == 0:
            leftovers += int(targets[b])
            continue
        take = min(int(targets[b]), int(pool.size))
        if take < int(targets[b]):
            leftovers += int(targets[b]) - take
        pick = rng.choice(pool, size=take, replace=False)
        chosen.extend([int(x) for x in pick])
        chosen_bin.extend([int(b)] * int(take))

    if leftovers > 0:
        chosen_set = set(chosen)
        remaining_bins: List[int] = []
        remaining_pools: List[np.ndarray] = []
        for b in range(nbins):
            pool = per_bin[b]
            if pool.size == 0:
                continue
            rem_pool = np.array([int(x) for x in pool if int(x) not in chosen_set], dtype=np.int64)
            if rem_pool.size > 0:
                remaining_bins.append(int(b))
                remaining_pools.append(rem_pool)

        while leftovers > 0 and len(remaining_bins) > 0:
            progress = False
            for j in range(len(remaining_bins)):
                if leftovers <= 0:
                    break
                pool = remaining_pools[j]
                if pool.size == 0:
                    continue
                pick = int(rng.choice(pool, size=1, replace=False)[0])
                chosen.append(pick)
                chosen_bin.append(int(remaining_bins[j]))
                remaining_pools[j] = pool[pool != pick]
                leftovers -= 1
                progress = True
                if leftovers <= 0:
                    break
            if not progress:
                break

    if len(chosen) < n_points:
        need = int(n_points - len(chosen))
        extra = rng.choice(idx_all, size=need, replace=True)
        chosen.extend([int(x) for x in extra])
        extra_snr = snr_all[rng.choice(np.arange(snr_all.size), size=need, replace=True)]
        extra_bins = np.digitize(extra_snr, edges, right=False) - 1
        extra_bins = np.clip(extra_bins, 0, nbins - 1)
        chosen_bin.extend([int(b) for b in extra_bins])

    perm = rng.permutation(len(chosen))
    chosen = np.asarray(chosen, dtype=np.int64)[perm][:n_points]
    chosen_bin = np.asarray(chosen_bin, dtype=np.int64)[perm][:n_points]

    return chosen, chosen_bin


def run_inference_for_indices(
    inference_script: str,
    ckpt: str,
    data: str,
    outdir_infer: str,
    idx_list: np.ndarray,
    args,
) -> None:
    ensure_dir(outdir_infer)

    idx_str = ",".join([str(int(i)) for i in idx_list.reshape(-1)])

    cmd = [
        sys.executable,
        inference_script,
        "--ckpt",
        ckpt,
        "--data",
        data,
        "--outdir",
        outdir_infer,
        "--steps",
        str(int(args.steps)),
        "--t0",
        str(int(args.t0)),
        "--schedule",
        str(args.schedule),
        "--init",
        str(args.init),
        "--n_avg",
        str(int(args.n_avg)),
        "--uncertainty",
        str(args.uncertainty),
        "--plot_domain",
        str(args.plot_domain),
        "--plot_mode",
        str(args.plot_mode),
        "--plot_clean_td",
        str(args.plot_clean_td),
        "--plot_every",
        "0",
        "--idx_list",
        idx_str,
        "--seed",
        str(int(args.seed)),
        "--resume",
    ]

    if bool(args.amp):
        cmd.append("--amp")

    if getattr(args, "match_psd", None) is not None:
        cmd += ["--match_psd", str(args.match_psd)]

    if bool(getattr(args, "no_tqdm", False)):
        cmd.append("--no_tqdm")
    log(args, "[infer] running inference")
    log(args, " ".join(cmd), verbose_only=True)
    subprocess.run(cmd, check=True)


def make_snr_vs_match_plot(
    outdir: str,
    idx_sel: np.ndarray,
    snr_map: Dict[int, float],
    m1_map: Dict[int, float],
    m2_map: Dict[int, float],
    metrics_by_idx: Dict[int, Dict[str, str]],
    args,
) -> None:
    ensure_dir(outdir)

    xs = []
    ys = []
    idx_used = []
    m1s = []
    m2s = []
    mtots = []
    mchirps = []
    match_noisy = []
    fmed_raws = []

    missing = 0
    for idx in idx_sel.reshape(-1):
        idx = int(idx)
        row = metrics_by_idx.get(idx, None)
        if row is None:
            missing += 1
            continue

        x = float(snr_map.get(idx, float("nan")))
        y = safe_float(row.get("match_recon", "nan"))
        if not (np.isfinite(x) and np.isfinite(y)):
            continue

        m1 = float(m1_map.get(idx, safe_float(row.get("m1", "nan"))))
        m2 = float(m2_map.get(idx, safe_float(row.get("m2", "nan"))))
        mt = float(m1 + m2) if (np.isfinite(m1) and np.isfinite(m2)) else float("nan")
        mc = chirp_mass(m1, m2)

        xs.append(x)
        ys.append(y)
        idx_used.append(idx)
        m1s.append(m1)
        m2s.append(m2)
        mtots.append(mt)
        mchirps.append(mc)
        match_noisy.append(safe_float(row.get("match_noisy", "nan")))
        fmed_raws.append(safe_float(row.get("f_median_raw", "nan")))

    if len(xs) == 0:
        raise RuntimeError("No valid plotted points assembled. missing_metrics=%d" % missing)

    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)
    idx_used = np.asarray(idx_used, dtype=np.int64)
    m1s = np.asarray(m1s, dtype=np.float64)
    m2s = np.asarray(m2s, dtype=np.float64)
    mtots = np.asarray(mtots, dtype=np.float64)
    mchirps = np.asarray(mchirps, dtype=np.float64)
    match_noisy = np.asarray(match_noisy, dtype=np.float64)
    fmed_raws = np.asarray(fmed_raws, dtype=np.float64)

    out_csv = os.path.join(outdir, "snr_vs_match_points.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "idx",
                "m1",
                "m2",
                "mtotal",
                "mchirp",
                "snr_measurement",
                "match_recon",
                "match_noisy",
                "f_median_raw",
            ]
        )
        for i in range(xs.size):
            w.writerow(
                [
                    int(idx_used[i]),
                    float(m1s[i]),
                    float(m2s[i]),
                    float(mtots[i]) if np.isfinite(mtots[i]) else "",
                    float(mchirps[i]) if np.isfinite(mchirps[i]) else "",
                    float(xs[i]),
                    float(ys[i]),
                    float(match_noisy[i]) if np.isfinite(match_noisy[i]) else "",
                    float(fmed_raws[i]) if np.isfinite(fmed_raws[i]) else "",
                ]
            )

    fig, ax = plt.subplots(figsize=(7.5, 4.8))

    def robust_norm(v: np.ndarray):
        v = np.asarray(v, dtype=np.float64).reshape(-1)
        v = v[np.isfinite(v)]
        if v.size < 2:
            return None
        vmin = float(np.nanpercentile(v, 2.0))
        vmax = float(np.nanpercentile(v, 98.0))
        if (not np.isfinite(vmin)) or (not np.isfinite(vmax)) or (vmax <= vmin):
            vmin = float(np.nanmin(v))
            vmax = float(np.nanmax(v))
        return colors.Normalize(vmin=vmin, vmax=vmax)

    color_by = str(args.color_by).lower().strip()
    cmap = str(args.cmap)

    if color_by == "mtotal":
        okc = np.isfinite(mtots)
        norm = robust_norm(mtots[okc])
        sc = ax.scatter(
            xs[okc],
            ys[okc],
            c=mtots[okc],
            cmap=cmap,
            norm=norm,
            s=float(args.point_size),
            alpha=float(args.point_alpha),
            edgecolors="none",
        )
        if not bool(args.no_colorbar):
            cbar = fig.colorbar(sc, ax=ax)
            cbar.set_label("Total mass")
    elif color_by == "mchirp":
        okc = np.isfinite(mchirps)
        norm = robust_norm(mchirps[okc])
        sc = ax.scatter(
            xs[okc],
            ys[okc],
            c=mchirps[okc],
            cmap=cmap,
            norm=norm,
            s=float(args.point_size),
            alpha=float(args.point_alpha),
            edgecolors="none",
        )
        if not bool(args.no_colorbar):
            cbar = fig.colorbar(sc, ax=ax)
            cbar.set_label("Chirp mass")
    else:
        ax.scatter(
            xs,
            ys,
            s=float(args.point_size),
            alpha=float(args.point_alpha),
            edgecolors="none",
        )

    trend = str(args.trend).lower().strip()
    if trend != "none":
        edges = np.arange(float(args.snr_min), float(args.snr_max) + float(args.trend_bin) + 1e-12, float(args.trend_bin))
        if edges.size < 2:
            edges = np.array([float(args.snr_min), float(args.snr_max)], dtype=np.float64)
        centers = 0.5 * (edges[:-1] + edges[1:])

        y_stat = np.full(centers.shape[0], np.nan, dtype=np.float64)
        for b in range(centers.shape[0]):
            lo = edges[b]
            hi = edges[b + 1]
            m = (xs >= lo) & (xs < hi) & np.isfinite(ys)
            if not np.any(m):
                continue
            if trend == "mean":
                y_stat[b] = float(np.mean(ys[m]))
            else:
                y_stat[b] = float(np.median(ys[m]))

        ok = np.isfinite(y_stat)
        if np.any(ok):
            ax.plot(centers[ok], y_stat[ok], lw=2.0, color="black")

    ax.set_xlabel("Measurement SNR")
    ax.set_ylabel("Match score")
    ax.set_title("Measurement SNR against reconstruction match score")
    ax.grid(True, ls=":", alpha=0.5)
    ax.set_xlim(float(args.snr_min), float(args.snr_max))
    ax.set_ylim(float(args.ymin), float(args.ymax))

    fig.tight_layout()
    out_png = os.path.join(outdir, "snr_vs_match_scatter.png")
    fig.savefig(out_png, dpi=int(args.dpi), bbox_inches="tight")
    if bool(args.save_pdf):
        out_pdf = os.path.join(outdir, "snr_vs_match_scatter.pdf")
        fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)

    log(args, "[out] plot: %s" % out_png)
    log(args, "[out] points: %s" % out_csv, verbose_only=True)
    if missing > 0:
        log(args, "[warn] %d selected indices were missing from metrics csv" % missing)


def cmd_snr_vs_matchscore(args) -> None:
    outdir = abs_path(args.outdir)
    ensure_dir(outdir)

    outdir_infer = os.path.join(outdir, "inference_run")
    ensure_dir(outdir_infer)
    metrics_csv = os.path.join(outdir_infer, "metrics_all.csv")

    with h5py.File(args.data, "r") as f:
        snr_key = find_first_h5_key(f, [args.snr_key, "snr", "SNR", "snr_inj", "injected_snr"])
        m1_key = find_first_h5_key(f, [args.m1_key, "mass1", "m1", "label_m1"])
        m2_key = find_first_h5_key(f, [args.m2_key, "mass2", "m2", "label_m2"])

        snr_arr = np.asarray(f[snr_key][:], dtype=np.float64).reshape(-1)
        m1_arr = np.asarray(f[m1_key][:], dtype=np.float64).reshape(-1)
        m2_arr = np.asarray(f[m2_key][:], dtype=np.float64).reshape(-1)

        n_total = int(snr_arr.shape[0])
        idx_all = np.arange(n_total, dtype=np.int64)

        idx_sel, _ = stratified_sample_indices(
            idx_all=idx_all,
            snr_all=snr_arr,
            n_points=int(args.n_points),
            snr_min=float(args.snr_min),
            snr_max=float(args.snr_max),
            bin_width=float(args.bin_width),
            seed=int(args.seed),
        )

        snr_map = {int(i): float(snr_arr[int(i)]) for i in idx_sel}
        m1_map = {int(i): float(m1_arr[int(i)]) for i in idx_sel}
        m2_map = {int(i): float(m2_arr[int(i)]) for i in idx_sel}

    with open(os.path.join(outdir, "sampled_indices.json"), "w") as jf:
        json.dump(
            {
                "n_points": int(args.n_points),
                "snr_min": float(args.snr_min),
                "snr_max": float(args.snr_max),
                "bin_width": float(args.bin_width),
                "seed": int(args.seed),
                "idx_list": [int(i) for i in idx_sel.reshape(-1)],
            },
            jf,
            indent=2,
        )

    log(args, "[sample] selected %d indices" % int(idx_sel.size))
    log(args, "[out] inference: %s" % outdir_infer, verbose_only=True)

    if not bool(args.skip_inference):
        run_inference_for_indices(
            inference_script=abs_path(args.inference_script),
            ckpt=abs_path(args.ckpt),
            data=abs_path(args.data),
            outdir_infer=abs_path(outdir_infer),
            idx_list=idx_sel,
            args=args,
        )
    else:
        log(args, "[skip] using existing metrics csv")

    metrics_by_idx = load_csv_rows_by_idx(metrics_csv)
    make_snr_vs_match_plot(
        outdir=outdir,
        idx_sel=idx_sel,
        snr_map=snr_map,
        m1_map=m1_map,
        m2_map=m2_map,
        metrics_by_idx=metrics_by_idx,
        args=args,
    )


# -----------------------------------------------------------------------------
# Match-score mass grid
# -----------------------------------------------------------------------------

def cmd_match_score_grid(args) -> None:
    import pandas as pd

    ensure_dir(args.outdir)
    rng = np.random.default_rng(int(args.seed))

    df = pd.read_csv(args.csv)
    cols = list(df.columns)

    match_col = args.match_col or find_first_existing_col(
        cols,
        candidates=["match_recon", "match", "matchscore", "match_score", "overlap", "match_last", "recon_match"],
    )
    if match_col is None:
        raise ValueError("Could not find a match score column. Pass --match-col explicitly.")

    m1_col = args.m1_col or find_first_existing_col(cols, candidates=["m1", "mass1", "label_m1"])
    m2_col = args.m2_col or find_first_existing_col(cols, candidates=["m2", "mass2", "label_m2"])
    idx_col = args.idx_col

    if (m1_col is None) or (m2_col is None):
        idx_col = idx_col or find_first_existing_col(cols, candidates=["idx", "index", "sample_idx"])
        if idx_col is None:
            raise ValueError("CSV lacks m1 and m2 and no idx column was found.")
        if args.h5 is None:
            raise ValueError("CSV lacks masses. Provide --h5 so masses can be loaded by idx.")
        m1_all, m2_all = read_masses_from_h5(args.h5)
        idx = np.asarray(df[idx_col].values, dtype=np.int64)
        if idx.size == 0:
            raise RuntimeError("No rows found in csv")
        if idx.min() < 0 or idx.max() >= len(m1_all):
            raise IndexError("idx values are out of range for the provided H5 masses.")
        m1 = m1_all[idx]
        m2 = m2_all[idx]
    else:
        m1 = np.asarray(df[m1_col].values, dtype=np.float64)
        m2 = np.asarray(df[m2_col].values, dtype=np.float64)

    match = np.asarray(df[match_col].values, dtype=np.float64)

    M_total = m1 + m2
    q = np.minimum(m1, m2) / np.maximum(m1, m2)

    good = np.isfinite(M_total) & np.isfinite(q) & np.isfinite(match) & (q > 0.0)
    M_total = M_total[good]
    q = q[good]
    match = match[good]

    if M_total.size == 0:
        raise RuntimeError("No valid rows after filtering NaNs.")

    n_before = int(M_total.size)
    if args.max_points is not None and n_before > int(args.max_points):
        sel = rng.choice(n_before, size=int(args.max_points), replace=False)
        M_total = M_total[sel]
        q = q[sel]
        match = match[sel]

    vmin = float(args.vmin)
    vmax = float(args.vmax)
    if bool(args.auto_range):
        finite = match[np.isfinite(match)]
        if finite.size > 0:
            vmin = float(np.percentile(finite, 5))
            vmax = float(np.percentile(finite, 95))
            if vmax <= vmin:
                vmin = float(np.min(finite))
                vmax = float(np.max(finite))

    W, H = [float(x.strip()) for x in str(args.figsize).split(",")]
    fig, ax = plt.subplots(figsize=(W, H), dpi=int(args.dpi))

    sc = ax.scatter(
        M_total,
        q,
        c=match,
        s=float(args.s),
        alpha=float(args.alpha),
        cmap=str(args.cmap),
        vmin=vmin,
        vmax=vmax,
        linewidths=0.0,
        rasterized=(str(args.fmt).lower() == "pdf"),
    )

    ax.set_title(str(args.title))
    ax.set_xlabel(str(args.xlabel))
    ax.set_ylabel(str(args.ylabel))

    if bool(args.grid):
        ax.grid(True, alpha=0.25, linewidth=0.5)

    cb = fig.colorbar(sc, ax=ax, pad=0.01, shrink=0.95)
    cb.set_label(str(args.colorbar_label))

    fig.tight_layout()
    out_fig = os.path.join(args.outdir, f"scatter_totalmass_q_match.{args.fmt}")
    fig.savefig(out_fig, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "csv": abs_path(args.csv),
        "h5": abs_path(args.h5) if args.h5 else None,
        "match_col": match_col,
        "m1_col": m1_col,
        "m2_col": m2_col,
        "idx_col": idx_col,
        "points_used": int(M_total.size),
        "points_available_after_nan_filter": int(n_before),
        "vmin": float(vmin),
        "vmax": float(vmax),
        "auto_range": bool(args.auto_range),
        "seed": int(args.seed),
    }
    with open(os.path.join(args.outdir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    log(args, "[done] wrote match grid")
    log(args, "[out] figure: %s" % out_fig, verbose_only=True)
    log(args, "[out] summary: %s" % os.path.join(args.outdir, "summary.json"), verbose_only=True)


# -----------------------------------------------------------------------------
# Command-line interface
# -----------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--quiet", action="store_true", help="Only print errors.")
    common.add_argument("--verbose", action="store_true", help="Print extra details.")

    ap = argparse.ArgumentParser(
        prog="baseline_metrics_plotting.py",
        description="Baseline metric plotting helpers.",
    )
    sub = ap.add_subparsers(dest="command", required=True)

    # Sample representative indices for each mass combination.
    ap_idx = sub.add_parser(
        "make_idx_list_per_combo",
        parents=[common],
        help="Sample indices per mass combo.",
    )
    ap_idx.add_argument("--h5", required=True)
    ap_idx.add_argument("--outdir", required=True)
    ap_idx.add_argument("--per-combo", type=int, default=3)
    ap_idx.add_argument("--seed", type=int, default=0)
    ap_idx.add_argument("--unordered", action="store_true")
    ap_idx.add_argument("--round-dec", type=int, default=6)
    ap_idx.add_argument("--max-combos", type=int, default=None)
    ap_idx.set_defaults(func=cmd_make_idx_list_per_combo)

    # Run or reuse inference before plotting SNR against reconstruction match.
    ap_snr = sub.add_parser(
        "snr_vs_matchscore",
        parents=[common],
        help="Plot SNR against reconstruction match.",
    )
    ap_snr.add_argument("--ckpt", required=True, type=str)
    ap_snr.add_argument("--data", required=True, type=str)
    ap_snr.add_argument("--outdir", required=True, type=str)
    ap_snr.add_argument("--inference-script", required=True, type=str)

    ap_snr.add_argument("--n-points", type=int, default=500)
    ap_snr.add_argument("--snr-min", type=float, default=5.0)
    ap_snr.add_argument("--snr-max", type=float, default=30.0)
    ap_snr.add_argument("--bin-width", type=float, default=2.5)
    ap_snr.add_argument("--seed", type=int, default=1234)

    ap_snr.add_argument("--snr-key", type=str, default="snr")
    ap_snr.add_argument("--m1-key", type=str, default="mass1")
    ap_snr.add_argument("--m2-key", type=str, default="mass2")

    ap_snr.add_argument("--amp", action="store_true")
    ap_snr.add_argument("--steps", type=int, default=200)
    ap_snr.add_argument("--t0", type=int, default=800)
    ap_snr.add_argument("--schedule", type=str, default="cosine", choices=["linear", "cosine"])
    ap_snr.add_argument("--init", type=str, default="y2t", choices=["noise", "y2t"])
    ap_snr.add_argument("--n-avg", type=int, default=5)
    ap_snr.add_argument("--uncertainty", type=str, default="none", choices=["none", "auto", "std", "quantile", "envelope"])
    ap_snr.add_argument("--plot-domain", type=str, default="td", choices=["norm", "td", "w", "tri"])
    ap_snr.add_argument("--plot-mode", type=str, default="cr", choices=["all", "cr", "r"])
    ap_snr.add_argument("--plot-clean-td", type=str, default="raw", choices=["raw", "filt", "both"])
    ap_snr.add_argument("--match-psd", type=str, default="dataset", choices=["dataset", "aligo"])

    ap_snr.add_argument("--dpi", type=int, default=160)
    ap_snr.add_argument("--save-pdf", action="store_true")
    ap_snr.add_argument("--ymin", type=float, default=0.0)
    ap_snr.add_argument("--ymax", type=float, default=1.0)
    ap_snr.add_argument("--point-size", type=float, default=18.0)
    ap_snr.add_argument("--point-alpha", type=float, default=0.65)

    ap_snr.add_argument("--color-by", type=str, default="mtotal", choices=["none", "mtotal", "mchirp"])
    ap_snr.add_argument("--cmap", type=str, default="viridis")
    ap_snr.add_argument("--no-colorbar", action="store_true")

    ap_snr.add_argument("--trend", type=str, default="none", choices=["none", "median", "mean"])
    ap_snr.add_argument("--trend-bin", type=float, default=2.5)
    ap_snr.add_argument("--skip-inference", action="store_true")
    ap_snr.add_argument("--no-tqdm", "--no_tqdm", dest="no_tqdm", action="store_true", help="Disable inference progress bar.")
    ap_snr.set_defaults(func=cmd_snr_vs_matchscore)

    # Plot reconstruction match across total mass and mass ratio.
    ap_grid = sub.add_parser(
        "match_score_grid",
        parents=[common],
        help="Plot total mass, mass ratio, and match.",
    )
    ap_grid.add_argument("--csv", required=True)
    ap_grid.add_argument("--outdir", required=True)
    ap_grid.add_argument("--h5", default=None)

    ap_grid.add_argument("--match-col", default=None)
    ap_grid.add_argument("--idx-col", default=None)
    ap_grid.add_argument("--m1-col", default=None)
    ap_grid.add_argument("--m2-col", default=None)

    ap_grid.add_argument("--max-points", type=int, default=None)
    ap_grid.add_argument("--seed", type=int, default=0)

    ap_grid.add_argument("--title", default="Match score by mass combination")
    ap_grid.add_argument("--xlabel", default="Total mass (Msun)")
    ap_grid.add_argument("--ylabel", default="Mass Ratio")
    ap_grid.add_argument("--figsize", default="7,4")
    ap_grid.add_argument("--dpi", type=int, default=250)
    ap_grid.add_argument("--fmt", default="png", choices=["png", "pdf"])

    ap_grid.add_argument("--cmap", default="viridis")
    ap_grid.add_argument("--vmin", type=float, default=0.0)
    ap_grid.add_argument("--vmax", type=float, default=1.0)
    ap_grid.add_argument("--auto-range", action="store_true")
    ap_grid.add_argument("--s", type=float, default=10.0)
    ap_grid.add_argument("--alpha", type=float, default=0.85)
    ap_grid.add_argument("--grid", action="store_true")
    ap_grid.add_argument("--colorbar-label", default="Match score")
    ap_grid.set_defaults(func=cmd_match_score_grid)

    return ap


# -----------------------------------------------------------------------------
# Entry point
# -----------------------------------------------------------------------------

def main() -> None:
    ap = build_parser()
    args = ap.parse_args()

    if hasattr(args, "h5") and args.h5 is not None:
        args.h5 = abs_path(args.h5)
    if hasattr(args, "csv") and args.csv is not None:
        args.csv = abs_path(args.csv)
    if hasattr(args, "data") and args.data is not None:
        args.data = abs_path(args.data)
    if hasattr(args, "ckpt") and args.ckpt is not None:
        args.ckpt = abs_path(args.ckpt)
    if hasattr(args, "outdir") and args.outdir is not None:
        args.outdir = abs_path(args.outdir)
    if hasattr(args, "inference_script") and args.inference_script is not None:
        args.inference_script = abs_path(args.inference_script)

    args.func(args)


if __name__ == "__main__":
    main()

