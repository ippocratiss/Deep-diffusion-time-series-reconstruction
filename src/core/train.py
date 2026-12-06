#!/usr/bin/env python3
from __future__ import annotations

# -----------------------------------------------------------------------------
# Imports
# -----------------------------------------------------------------------------

import argparse
import csv
import json
import math
import os
import random
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from dataloader import make_dataloader, resolve_h5_path
from model import build_fft_unet

try:
    from torch.amp import autocast as amp_autocast
    from torch.amp import GradScaler as AmpGradScaler
    _NEW_AMP = True
except Exception:
    from torch.cuda.amp import autocast as amp_autocast
    from torch.cuda.amp import GradScaler as AmpGradScaler
    _NEW_AMP = False


# -----------------------------------------------------------------------------
# Configuration and logging fields
# -----------------------------------------------------------------------------

DEFAULT_META_M_SCALE = 80.0

CSV_FIELDS = [
    "time",
    "epoch",
    "batch",
    "batches_per_epoch",
    "step",
    "lr",
    "loss",
    "avg_loss",
    "denom",
    "t_idx_mean",
    "t_idx_min",
    "t_idx_max",
    "a_bar_t_mean",
    "eps_td_raw",
    "x0_td_raw",
    "x0_td_w_raw",
    "eps_td",
    "x0_td",
    "x0_td_w",
    "td_loss",
    "loss_recomposed",
    "loss_recompose_err",
]

ALIAS_MAP = {
    "f_50": "f_median",
    "f50": "f_median",
    "median": "f_median",
    "fmed": "f_median",
    "f_median_hz": "f_median",
}


# -----------------------------------------------------------------------------
# General utilities
# -----------------------------------------------------------------------------

def resolve_path(path: str) -> str:
    return str(Path(path).expanduser().resolve())


def ensure_dir(path: str | Path) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def log_msg(args: argparse.Namespace, msg: str) -> None:
    if not getattr(args, "quiet", False):
        print(msg)


def autocast_ctx(device: torch.device, enabled: bool):
    if device.type != "cuda":
        return nullcontext()
    if _NEW_AMP:
        return amp_autocast(device_type="cuda", enabled=enabled)
    return amp_autocast(enabled=enabled)


def set_seed(seed: int = 1234) -> None:
    import random

    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    torch.cuda.manual_seed_all(int(seed))


def clamp_tensor(x: torch.Tensor, value: Optional[float]) -> torch.Tensor:
    if value is None or value <= 0:
        return x
    return torch.clamp(x, -float(value), float(value))


def init_ema(model: torch.nn.Module) -> dict:
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def update_ema(ema_state: dict, model: torch.nn.Module, decay: float = 0.999) -> None:
    model_state = model.state_dict()
    for key in ema_state.keys():
        ema_state[key].mul_(float(decay)).add_(model_state[key], alpha=1.0 - float(decay))


def make_lr_schedule(
    optimizer: torch.optim.Optimizer,
    base_lr: float,
    total_steps: int,
    warmup_steps: int = 0,
    cosine_decay: bool = False,
    min_lr_scale: float = 0.1,
):
    def set_lr(value: float) -> None:
        for group in optimizer.param_groups:
            group["lr"] = value

    def step_fn(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            scale = float(step) / float(max(1, warmup_steps))
        elif cosine_decay:
            prog = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            prog = max(0.0, min(1.0, prog))
            scale = min_lr_scale + 0.5 * (1.0 + math.cos(math.pi * prog)) * (1.0 - min_lr_scale)
        else:
            scale = 1.0

        lr = float(base_lr) * float(scale)
        set_lr(lr)
        return lr

    return step_fn


def init_csv(path: str, fieldnames: Sequence[str]) -> None:
    ensure_dir(Path(path).parent)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()


def append_csv(path: str, fieldnames: Sequence[str], row: dict) -> None:
    clean = {key: row.get(key, "") for key in fieldnames}
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writerow(clean)


# -----------------------------------------------------------------------------
# Metadata handling
# -----------------------------------------------------------------------------

def lower_key_map(h5) -> dict:
    return {name.lower(): name for name in h5.keys()}


def resolve_h5_key(h5, key: str) -> str:
    if key in h5:
        return key

    alias = ALIAS_MAP.get(str(key).lower())
    if alias and alias in h5:
        return alias

    lowered = lower_key_map(h5)
    found = lowered.get(str(key).lower())
    if found and found in h5:
        return found

    raise KeyError("Missing meta dataset '%s'." % key)


def compute_meta_stats_fmedian_only(h5_path: str):
    import h5py

    path = resolve_h5_path(h5_path)
    with h5py.File(path, "r") as h5:
        key = resolve_h5_key(h5, "f_median")
        values = np.asarray(h5[key][:], dtype=np.float32).reshape(-1, 1)
        mean = values.mean(axis=0).astype(np.float32)
        std = values.std(axis=0).astype(np.float32)
    return 1, mean, std, [], [key]


def choose_device(requested: Optional[str]) -> torch.device:
    if requested is not None:
        device = torch.device(requested)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available.")
        return device
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def enable_cuda_fast_paths(device: torch.device) -> None:
    if device.type != "cuda":
        return
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass


# -----------------------------------------------------------------------------
# Training utilities
# -----------------------------------------------------------------------------

def sample_timesteps(
    batch_size: int,
    device: torch.device,
    T: int,
    t_min: int,
    mode: str,
    t_bins: int,
) -> torch.Tensor:
    if str(mode) == "strat":
        bins = int(t_bins)
        bin_size = max(1, math.ceil((int(T) - int(t_min)) / bins))
        b = torch.randint(0, bins, (batch_size,), device=device)
        r = torch.randint(0, bin_size, (batch_size,), device=device)
        t = int(t_min) + b * bin_size + r
        return t.clamp_(max=int(T) - 1)
    return torch.randint(int(t_min), int(T), (batch_size,), device=device)


def make_loss(pred: torch.Tensor, target: torch.Tensor, args: argparse.Namespace) -> torch.Tensor:
    if args.loss == "huber":
        return F.smooth_l1_loss(pred, target, reduction="none", beta=float(args.huber_beta))
    if args.loss == "l2":
        return (pred - target).pow(2.0)
    return (pred - target).abs()


def make_log_row(
    *,
    epoch: int,
    batch_idx: int,
    batches_per_epoch: int,
    step: int,
    lr: float,
    loss: torch.Tensor,
    avg_loss: float,
    denom: torch.Tensor,
    t_idx: torch.Tensor,
    a_bar_t: torch.Tensor,
    eps_td_raw: torch.Tensor,
    x0_td_raw: torch.Tensor,
    x0_td_w_raw: torch.Tensor,
    eps_td: torch.Tensor,
    x0_td: torch.Tensor,
    x0_td_w: torch.Tensor,
    td_loss: torch.Tensor,
    loss_recomposed: torch.Tensor,
    loss_recompose_err: torch.Tensor,
) -> dict:
    t_float = t_idx.to(dtype=torch.float32)
    return {
        "time": time.time(),
        "epoch": int(epoch),
        "batch": int(batch_idx),
        "batches_per_epoch": int(batches_per_epoch),
        "step": int(step),
        "lr": float(lr),
        "loss": float(loss.detach().cpu()),
        "avg_loss": float(avg_loss),
        "denom": float(denom.detach().cpu()),
        "t_idx_mean": float(t_float.mean().detach().cpu()),
        "t_idx_min": float(t_float.min().detach().cpu()),
        "t_idx_max": float(t_float.max().detach().cpu()),
        "a_bar_t_mean": float(a_bar_t.mean().detach().cpu()),
        "eps_td_raw": float(eps_td_raw.detach().cpu()),
        "x0_td_raw": float(x0_td_raw.detach().cpu()),
        "x0_td_w_raw": float(x0_td_w_raw.detach().cpu()),
        "eps_td": float(eps_td.detach().cpu()),
        "x0_td": float(x0_td.detach().cpu()),
        "x0_td_w": float(x0_td_w.detach().cpu()),
        "td_loss": float(td_loss.detach().cpu()),
        "loss_recomposed": float(loss_recomposed.detach().cpu()),
        "loss_recompose_err": float(loss_recompose_err.detach().cpu()),
    }


def save_json(obj: dict, path: str | Path) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)



# -----------------------------------------------------------------------------
# Training state and resume support
# -----------------------------------------------------------------------------

RESUME_COMPAT_KEYS = [
    "data",
    "sigma_mode",
    "sigma_fixed",
    "whiten_scale",
    "f_low_override",
    "pad_side",
    "T",
    "base_ch",
    "depth",
    "time_dim",
    "kernel",
    "epochs",
    "batch_size",
    "num_workers",
    "lr",
    "clip_grad",
    "clamp_inputs",
    "amp",
    "ema",
    "ema_decay",
    "t_cover",
    "t_bins",
    "t_min_frac",
    "p_selfcond",
    "loss",
    "huber_beta",
    "x0_loss_weight",
    "warmup_steps",
    "cosine_decay",
    "min_lr_scale",
    "seed",
]


def _atomic_torch_save(obj: dict, path: str | Path) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, str(tmp))
    os.replace(str(tmp), str(path))


def _capture_rng_state() -> dict:
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda_all"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(state: dict) -> None:
    if not state:
        return
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch_cpu" in state:
        torch.set_rng_state(state["torch_cpu"])
    if torch.cuda.is_available() and "torch_cuda_all" in state:
        torch.cuda.set_rng_state_all(state["torch_cuda_all"])


def _resume_compat_signature(args: argparse.Namespace) -> dict:
    raw = vars(args)
    return {k: raw.get(k, None) for k in RESUME_COMPAT_KEYS}


def _validate_resume_compat(args: argparse.Namespace, saved: dict) -> None:
    current = _resume_compat_signature(args)
    old = dict(saved or {})
    mismatches = []
    for key in RESUME_COMPAT_KEYS:
        a = current.get(key, None)
        b = old.get(key, None)
        if a != b:
            mismatches.append((key, b, a))
    if mismatches:
        details = "\n".join(
            "  %s: checkpoint=%r current=%r" % (k, old_v, new_v)
            for k, old_v, new_v in mismatches
        )
        raise RuntimeError(
            "Refusing to resume because training configuration changed:\n" + details
        )


def _save_training_state(
    *,
    path: str | Path,
    epoch: int,
    global_step: int,
    model,
    optimizer,
    scaler,
    ema_state,
    args: argparse.Namespace,
) -> None:
    obj = {
        "epoch": int(epoch),
        "global_step": int(global_step),
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scaler_state": scaler.state_dict(),
        "ema_state": ema_state,
        "rng_state": _capture_rng_state(),
        "resume_compat": _resume_compat_signature(args),
    }
    _atomic_torch_save(obj, path)


# -----------------------------------------------------------------------------
# Command-line interface
# -----------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Train the 1D diffusion model.")

    parser.add_argument("--data", required=True, type=str, help="Input H5 file.")
    parser.add_argument("--model_dir", required=True, type=str, help="Output model folder.")
    parser.add_argument(
        "--meta_stats_out",
        "--meta-stats-out",
        dest="meta_stats_out",
        type=str,
        default=None,
        help="Output meta_stats.npz path.",
    )

    parser.add_argument("--sigma_mode", type=str, default="std", choices=["std", "mad", "fixed"])
    parser.add_argument("--sigma_fixed", type=float, default=1.0)
    parser.add_argument("--whiten_scale", type=str, default="none", choices=["none", "sqrt_4df"])
    parser.add_argument("--f_low_override", type=float, default=None, help="Override whitening f_low.")
    parser.add_argument("--pad_side", type=str, default="left", choices=["left", "right"])

    parser.add_argument("--T", type=int, default=1000)
    parser.add_argument("--base_ch", type=int, default=64)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--time_dim", type=int, default=128)
    parser.add_argument("--kernel", type=int, default=3)

    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", "--batch-size", dest="batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--clip_grad", type=float, default=1.0)
    parser.add_argument("--clamp_inputs", type=float, default=6.0)
    parser.add_argument("--amp", action="store_true", help="Use mixed precision.")
    parser.add_argument("--ema", action="store_true", help="Save EMA weights.")
    parser.add_argument("--ema_decay", type=float, default=0.999)

    parser.add_argument("--t_cover", type=str, default="strat", choices=["uniform", "strat"])
    parser.add_argument("--t_bins", type=int, default=64)
    parser.add_argument("--t_min_frac", type=float, default=0.0)

    parser.add_argument("--p_selfcond", type=float, default=0.50)

    parser.add_argument("--loss", type=str, default="huber", choices=["huber", "l2", "l1"])
    parser.add_argument("--huber_beta", type=float, default=0.5)
    parser.add_argument("--x0_loss_weight", type=float, default=0.5)

    parser.add_argument("--warmup_steps", type=int, default=1000)
    parser.add_argument("--cosine_decay", action="store_true")
    parser.add_argument("--min_lr_scale", type=float, default=0.1)

    parser.add_argument("--log_interval", "--log-interval", dest="log_interval", type=int, default=10)
    parser.add_argument("--json_log", "--json-log", dest="json_log", action="store_true", help="Write logs.")
    parser.add_argument("--no_tqdm", "--no-tqdm", dest="no_tqdm", action="store_true")
    parser.add_argument("--quiet", action="store_true", help="Only show progress bars.")
    parser.add_argument("--verbose", action="store_true", help="Print extra setup info.")

    parser.add_argument("--resume", action="store_true", help="Resume from latest_model/training_state.pth.")
    parser.add_argument(
        "--checkpoint_every_epochs",
        "--checkpoint-every-epochs",
        dest="checkpoint_every_epochs",
        type=int,
        default=1,
        help="Save crash-recovery training state every N completed epochs; 0 disables.",
    )

    parser.add_argument("--device", type=str, default=None, choices=["cuda", "cpu"])
    parser.add_argument("--seed", type=int, default=1234)

    args = parser.parse_args()
    args.data = resolve_path(args.data)
    args.model_dir = resolve_path(args.model_dir)
    if args.meta_stats_out is not None:
        args.meta_stats_out = resolve_path(args.meta_stats_out)
    return args


# -----------------------------------------------------------------------------
# Training workflow
# -----------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    model_dir = Path(args.model_dir)
    latest_dir = model_dir / "latest_model"
    ensure_dir(model_dir)
    ensure_dir(latest_dir)

    device = choose_device(args.device)
    enable_cuda_fast_paths(device)
    amp_enabled = bool(args.amp and device.type == "cuda")

    log_msg(args, "[device] %s" % str(device))
    if args.verbose and device.type == "cuda":
        log_msg(args, "[device] %s" % torch.cuda.get_device_name(0))

    # Compute the metadata statistics used consistently by training and inference.
    log_msg(args, "[data] loading metadata")
    try:
        meta_dim, meta_mean, meta_std, vec_keys_res, sca_keys_res = compute_meta_stats_fmedian_only(args.data)
    except KeyError as exc:
        import h5py

        with h5py.File(resolve_h5_path(args.data), "r") as h5:
            available = sorted(list(h5.keys()))
        raise KeyError("%s\nAvailable H5 keys include: %s" % (str(exc), available[:50])) from exc

    if meta_dim != 1:
        raise RuntimeError("Expected meta_dim=1, got %d" % int(meta_dim))

    stats_path = args.meta_stats_out or str(model_dir / "meta_stats.npz")
    ensure_dir(Path(stats_path).parent)
    np.savez(
        stats_path,
        mean=meta_mean,
        std=meta_std,
        vec_keys=np.array(vec_keys_res, dtype=object),
        scalar_keys=np.array(sca_keys_res, dtype=object),
    )

    log_msg(args, "[data] building dataloader")
    loader = make_dataloader(
        h5_path=args.data,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        include_metadata=True,
        mass_scale=DEFAULT_META_M_SCALE,
        sigma_mode=args.sigma_mode,
        sigma_fixed=args.sigma_fixed,
        pad_side=args.pad_side,
        whiten_scale=args.whiten_scale,
        f_low_override=args.f_low_override,
        allow_no_signal=False,
        persistent_workers=True if args.num_workers > 0 else False,
        meta_vec_keys=vec_keys_res,
        meta_scalar_keys=sca_keys_res,
        meta_mean=meta_mean,
        meta_std=meta_std,
    )
    ds = loader.dataset

    if args.verbose:
        log_msg(args, "[data] samples=%d batches=%d" % (len(ds), len(loader)))
        log_msg(args, "[data] fs=%s sigma_mode=%s" % (str(getattr(ds, "fs", "unknown")), args.sigma_mode))
        log_msg(args, "[data] meta=%s" % str(sca_keys_res))

    # Build the conditioned U-Net, diffusion process, optimiser, and scheduler.
    log_msg(args, "[model] building")
    model, diffusion, model_cfg = build_fft_unet(
        meta_dim=meta_dim,
        base_ch=args.base_ch,
        time_dim=args.time_dim,
        depth=args.depth,
        kernel=args.kernel,
        T=args.T,
        device=str(device),
        sanity_checks=True,
    )
    alpha_bar = diffusion.alpha_bar.to(device)
    cond_in_ch = int(model_cfg["cond_in_ch"])
    in_ch = int(model_cfg["in_ch"])

    if args.verbose:
        log_msg(
            args,
            "[model] in_ch=%d cond_in_ch=%d meta_dim=%d" % (in_ch, cond_in_ch, meta_dim),
        )

    params = list(model.parameters())
    optimizer = torch.optim.AdamW(params, lr=float(args.lr))
    scaler = AmpGradScaler(enabled=amp_enabled)

    total_steps = int(args.epochs) * int(len(loader))
    lr_sched = make_lr_schedule(
        optimizer,
        args.lr,
        total_steps,
        warmup_steps=args.warmup_steps,
        cosine_decay=args.cosine_decay,
        min_lr_scale=args.min_lr_scale,
    )
    ema_state = init_ema(model) if args.ema else None

    # Restore a compatible crash-recovery checkpoint when requested.
    training_state_path = latest_dir / "training_state.pth"
    start_epoch = 1
    global_step = 0
    if args.resume:
        if not training_state_path.exists():
            raise FileNotFoundError(
                "--resume requested but no training checkpoint exists: %s" % str(training_state_path)
            )
        log_msg(args, "[resume] loading %s" % str(training_state_path))
        state = torch.load(str(training_state_path), map_location=device, weights_only=False)
        _validate_resume_compat(args, state.get("resume_compat", {}))
        model.load_state_dict(state["model_state"], strict=True)
        optimizer.load_state_dict(state["optimizer_state"])
        scaler.load_state_dict(state.get("scaler_state", {}))
        if args.ema:
            ema_loaded = state.get("ema_state", None)
            if ema_loaded is None:
                raise RuntimeError("Resume checkpoint is missing EMA state for an --ema run.")
            ema_state = ema_loaded
        _restore_rng_state(state.get("rng_state", {}))
        completed_epoch = int(state.get("epoch", 0))
        start_epoch = completed_epoch + 1
        global_step = int(state.get("global_step", 0))
        if start_epoch > int(args.epochs):
            log_msg(args, "[resume] requested training is already complete at epoch %d" % completed_epoch)
        else:
            log_msg(
                args,
                "[resume] continuing from epoch %d -> %d/%d (global_step=%d)"
                % (completed_epoch, start_epoch, int(args.epochs), global_step),
            )

    jsonl_path = str(model_dir / "train_log.jsonl") if args.json_log else None
    csv_path = str(model_dir / "train_log.csv") if args.json_log else None
    if jsonl_path:
        ensure_dir(Path(jsonl_path).parent)
        if not (args.resume and Path(jsonl_path).exists()):
            Path(jsonl_path).write_text("")
    if csv_path:
        if not (args.resume and Path(csv_path).exists()):
            init_csv(csv_path, CSV_FIELDS)

    T = int(args.T)
    t_min = int(max(0.0, min(1.0, float(args.t_min_frac))) * (T - 1))
    wall_start = time.time()

    # Optimise the noise-prediction and clean-waveform reconstruction losses.
    log_msg(args, "[train] running")
    for epoch in range(int(start_epoch), int(args.epochs) + 1):
        model.train()
        running = 0.0
        count = 0
        skipped = 0
        desc = "epoch %d/%d" % (epoch, int(args.epochs))
        iterator = loader if args.no_tqdm else tqdm(loader, total=len(loader), desc=desc, dynamic_ncols=True, leave=False)

        for batch_idx, batch in enumerate(iterator, start=1):
            x0, y, sigma, mask, meta = batch
            x0 = x0.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            sigma = sigma.to(device, non_blocking=True).view(-1, 1, 1)
            mask = mask.to(device, non_blocking=True).float()
            meta = meta.to(device, non_blocking=True)

            B, _, L = x0.shape
            x0 = clamp_tensor(x0 / sigma, args.clamp_inputs)
            y = clamp_tensor(y / sigma, args.clamp_inputs)

            feature_dim = int(meta.shape[1])
            if feature_dim != 1:
                raise RuntimeError("Expected meta feature dim=1, got %d" % feature_dim)

            fft_channels = meta.view(B, feature_dim, 1).expand(-1, -1, L)
            cond_full = torch.cat([y, fft_channels], dim=1)

            t_idx = sample_timesteps(B, device, T, t_min, args.t_cover, args.t_bins)
            a_bar_t = alpha_bar[t_idx].view(B, 1, 1)
            a_sqrt = a_bar_t.clamp_min(1e-6).sqrt()
            om_sqrt = (1.0 - a_bar_t).clamp_min(1e-6).sqrt()

            eps = torch.randn_like(x0)
            x_t = a_sqrt * x0 + om_sqrt * eps

            sc_mask = torch.rand(B, device=device) < float(args.p_selfcond)
            x0_sc = torch.zeros_like(x0)
            if sc_mask.any():
                idx = torch.nonzero(sc_mask, as_tuple=False).squeeze(1)
                with torch.no_grad():
                    inp0 = torch.cat([x_t[idx], cond_full[idx], torch.zeros_like(x_t[idx])], dim=1)
                    with autocast_ctx(device, enabled=amp_enabled):
                        eps0 = model(inp0, t_idx[idx], meta[idx])
                    x0_sc[idx] = (x_t[idx] - om_sqrt[idx] * eps0) / a_sqrt[idx].clamp_min(1e-6)

            inp = torch.cat([x_t, cond_full, x0_sc], dim=1)

            with autocast_ctx(device, enabled=amp_enabled):
                eps_hat = model(inp, t_idx, meta)
                loss_eps_per = make_loss(eps_hat, eps, args)

                x0_hat = (x_t - om_sqrt * eps_hat) / a_sqrt.clamp_min(1e-6)
                loss_x0_per = make_loss(x0_hat, x0, args)

            denom = mask.sum().clamp_min(1.0)
            eps_td_raw = (loss_eps_per * mask).sum() / denom
            x0_td_raw = (loss_x0_per * mask).sum() / denom
            x0_td_w_raw = float(args.x0_loss_weight) * x0_td_raw

            eps_td = eps_td_raw
            x0_td = x0_td_raw
            x0_td_w = x0_td_w_raw
            td_loss = eps_td + x0_td_w
            loss = td_loss
            loss_recomposed = td_loss
            loss_recompose_err = (loss - loss_recomposed).abs()

            if not torch.isfinite(loss):
                skipped += 1
                optimizer.zero_grad(set_to_none=True)
                continue

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if args.clip_grad and float(args.clip_grad) > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(params, float(args.clip_grad))
            scaler.step(optimizer)
            scaler.update()

            if ema_state is not None:
                update_ema(ema_state, model, decay=args.ema_decay)

            lr_now = lr_sched(global_step)
            global_step += 1
            running += float(loss.detach().cpu())
            count += 1
            avg_loss = running / max(1, count)

            if args.no_tqdm:
                if args.log_interval > 0 and batch_idx % int(args.log_interval) == 0:
                    print(
                        "epoch %d/%d batch %d/%d loss %.6f avg %.6f lr %.2e"
                        % (epoch, int(args.epochs), batch_idx, len(loader), float(loss.detach().cpu()), avg_loss, lr_now)
                    )
            else:
                postfix = {
                    "loss": "%.5f" % float(loss.detach().cpu()),
                    "avg": "%.5f" % avg_loss,
                    "lr": "%.1e" % lr_now,
                    "eps": "%.5f" % float(eps_td.detach().cpu()),
                    "x0w": "%.5f" % float(x0_td_w.detach().cpu()),
                }
                if skipped > 0:
                    postfix["skip"] = str(skipped)
                iterator.set_postfix(**postfix)

            if (jsonl_path or csv_path) and (args.log_interval > 0) and (
                batch_idx % int(args.log_interval) == 0 or batch_idx == len(loader)
            ):
                row = make_log_row(
                    epoch=epoch,
                    batch_idx=batch_idx,
                    batches_per_epoch=len(loader),
                    step=global_step,
                    lr=lr_now,
                    loss=loss,
                    avg_loss=avg_loss,
                    denom=denom,
                    t_idx=t_idx,
                    a_bar_t=a_bar_t,
                    eps_td_raw=eps_td_raw,
                    x0_td_raw=x0_td_raw,
                    x0_td_w_raw=x0_td_w_raw,
                    eps_td=eps_td,
                    x0_td=x0_td,
                    x0_td_w=x0_td_w,
                    td_loss=td_loss,
                    loss_recomposed=loss_recomposed,
                    loss_recompose_err=loss_recompose_err,
                )
                if jsonl_path:
                    with open(jsonl_path, "a") as f:
                        f.write(json.dumps(row) + "\n")
                if csv_path:
                    append_csv(csv_path, CSV_FIELDS, row)

        if args.verbose:
            log_msg(args, "[train] epoch %d avg %.6f skipped %d" % (epoch, running / max(1, count), skipped))

        checkpoint_every = int(args.checkpoint_every_epochs)
        if checkpoint_every > 0 and (epoch % checkpoint_every == 0 or epoch == int(args.epochs)):
            _save_training_state(
                path=training_state_path,
                epoch=epoch,
                global_step=global_step,
                model=model,
                optimizer=optimizer,
                scaler=scaler,
                ema_state=ema_state,
                args=args,
            )
            log_msg(args, "[checkpoint] saved epoch %d -> %s" % (epoch, str(training_state_path)))

    # Save the final model, preprocessing contract, and run summary.
    log_msg(args, "[save] checkpoint")
    ckpt_path = latest_dir / "model_diffusion.pth"
    ckpt_args = dict(vars(args))
    ckpt_args.update(
        {
            "in_ch": in_ch,
            "cond_in_ch": cond_in_ch,
            "meta_dim": int(meta_dim),
            "freq_feat_ch": int(model_cfg["freq_feat_ch"]),
            "meta_vec_keys": vec_keys_res,
            "meta_scalar_keys": sca_keys_res,
            "meta_M_scale": DEFAULT_META_M_SCALE,
        }
    )

    save_obj = {
        "model_state": model.state_dict(),
        "model_ema_state": ema_state if ema_state is not None else model.state_dict(),
        "args": ckpt_args,
        "preproc_contract": {
            "whiten": True,
            "whiten_mode": "psd_dataset_safe_kill",
            "whiten_scale": str(args.whiten_scale),
            "whiten_kill_rule": "kill freq<f_low and bad PSD",
            "fs_hz": getattr(ds, "fs", None),
            "f_low_attr_hz": float(getattr(ds, "_f_lower_attr", 20.0)),
            "f_low_override_hz": None if args.f_low_override is None else float(args.f_low_override),
            "sigma_mode": str(args.sigma_mode),
            "pad_side": str(args.pad_side),
            "mask_used": True,
            "meta_kind": "vector",
            "meta_dim": int(meta_dim),
            "meta_vec_keys": vec_keys_res,
            "meta_scalar_keys": sca_keys_res,
        },
    }
    torch.save(save_obj, str(ckpt_path))

    summary = {
        "model_dir": str(model_dir),
        "epochs": int(args.epochs),
        "total_steps": int(total_steps),
        "final_ckpt": str(ckpt_path),
        "wall_time_sec": float(time.time() - wall_start),
        "amp": bool(args.amp),
        "ema": bool(args.ema),
        "loss": str(args.loss),
        "huber_beta": float(args.huber_beta),
        "x0_loss_weight": float(args.x0_loss_weight),
        "p_selfcond": float(args.p_selfcond),
        "sigma_mode": str(args.sigma_mode),
        "meta_dim": int(meta_dim),
        "meta_vec_keys": vec_keys_res,
        "meta_scalar_keys": sca_keys_res,
        "meta_M_scale": DEFAULT_META_M_SCALE,
        "meta_stats": str(stats_path),
        "log_interval": int(args.log_interval),
        "train_log_jsonl": jsonl_path,
        "train_log_csv": csv_path,
    }
    summary_path = model_dir / "run_summary.json"
    save_json(summary, summary_path)

    log_msg(args, "[done] %s" % str(ckpt_path))


if __name__ == "__main__":
    main()

