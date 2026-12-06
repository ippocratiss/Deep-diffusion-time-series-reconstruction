# -----------------------------------------------------------------------------
# Imports
# -----------------------------------------------------------------------------

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import h5py
import numpy as np
import torch
from numpy.fft import irfft, rfft, rfftfreq
from torch.utils.data import DataLoader, Dataset


# -----------------------------------------------------------------------------
# Path handling
# -----------------------------------------------------------------------------

def resolve_h5_path(path: str) -> str:
    if path is None:
        raise ValueError("h5_path is None")
    return str(Path(path).expanduser().resolve())


def ensure_dir(path: str) -> None:
    if path:
        Path(path).expanduser().mkdir(parents=True, exist_ok=True)


def _decode_attr(value, default: str = "") -> str:
    """Decode a scalar HDF5 attribute into a plain string."""
    try:
        if isinstance(value, (bytes, np.bytes_)):
            return value.decode("utf-8", errors="ignore")
        if value is None:
            return str(default)
        return str(value)
    except Exception:
        return str(default)


# -----------------------------------------------------------------------------
# HDF5 dataset keys
# -----------------------------------------------------------------------------

_DEFAULT_FREQ_SCALAR_KEYS = ("f_median",)

_KEY_ALIASES = {
    "m1": "mass1",
    "m2": "mass2",
    "label_m1": "mass1",
    "label_m2": "mass2",
    "fmed": "f_median",
    "f_50": "f_median",
    "f50": "f_median",
    "median": "f_median",
    "f_median_hz": "f_median",
}


def _lower_key_map(f: h5py.File) -> Dict[str, str]:
    return {str(k).lower(): str(k) for k in f.keys()}


def _resolve_one_key(f: h5py.File, key: str) -> str:
    if key is None:
        raise KeyError("Key is None")

    key_req = str(key).strip()
    if not key_req:
        raise KeyError("Empty key")

    key_req = _KEY_ALIASES.get(key_req.lower(), key_req)
    if key_req in f:
        return key_req

    low_map = _lower_key_map(f)
    key_found = low_map.get(key_req.lower())
    if key_found is not None:
        return key_found

    raise KeyError("Missing H5 dataset '%s'" % key_req)


def _first_existing_key(f: h5py.File, candidates: Sequence[str]) -> Optional[str]:
    for key in candidates:
        try:
            return _resolve_one_key(f, key)
        except KeyError:
            pass
    return None


# -----------------------------------------------------------------------------
# NumPy helpers
# -----------------------------------------------------------------------------

def _to_numpy(x) -> np.ndarray:
    return np.asarray(x, dtype=np.float64)


def _interp_psd_to_length(P: np.ndarray, L_tgt: int, fs: float) -> np.ndarray:
    P = _to_numpy(P).reshape(-1)
    k_tgt = int(L_tgt) // 2 + 1
    if P.shape[-1] == k_tgt:
        return P

    L_src = (int(P.shape[-1]) - 1) * 2
    f_src = rfftfreq(L_src, d=1.0 / float(fs))
    f_tgt = rfftfreq(int(L_tgt), d=1.0 / float(fs))
    return np.interp(f_tgt, f_src, P, left=P[0], right=P[-1]).astype(np.float64, copy=False)


def aligo_psd_for(L: int, fs: float, f_low: float) -> np.ndarray:
    try:
        from pycbc.psd import aLIGOZeroDetHighPower
    except Exception as exc:
        raise RuntimeError("PyCBC is needed to build an aLIGO PSD fallback") from exc

    df = float(fs) / float(L)
    psd = aLIGOZeroDetHighPower(int(L) // 2 + 1, df, float(f_low))
    return np.asarray(psd, dtype=np.float64).reshape(-1)


# -----------------------------------------------------------------------------
# Whitening
# -----------------------------------------------------------------------------

def _whiten_fft_safe(
    y: np.ndarray,
    P_onesided: np.ndarray,
    fs: float,
    f_low: float,
    scale: str = "none",
) -> Tuple[np.ndarray, Dict[str, float]]:
    y = _to_numpy(y).reshape(-1)
    L = int(y.shape[0])
    if L < 2:
        return y.astype(np.float32, copy=False), {"df": float("nan"), "frac_bins_killed": 1.0}

    P = _to_numpy(P_onesided).reshape(-1)
    if P.shape[-1] != (L // 2 + 1):
        raise ValueError("PSD length mismatch: got %d expected %d" % (P.shape[-1], L // 2 + 1))

    freqs = rfftfreq(L, d=1.0 / float(fs))
    df = float(fs) / float(L)

    bad = (~np.isfinite(P)) | (P <= 0.0)
    low = freqs < float(f_low)
    kill = bad | low
    ok = ~kill

    Y = rfft(y)
    Yw = np.zeros_like(Y)
    if np.any(ok):
        Yw[ok] = Y[ok] / np.sqrt(P[ok])
        if scale == "sqrt_4df":
            Yw[ok] *= np.sqrt(4.0 * df)
        elif scale != "none":
            raise ValueError("Unknown whiten_scale '%s'" % scale)

    yw = irfft(Yw, n=L).astype(np.float32, copy=False)
    info = {
        "df": float(df),
        "psd_min": float(np.nanmin(P)),
        "psd_max": float(np.nanmax(P)),
        "frac_psd_bad": float(np.mean(bad)),
        "frac_bins_killed": float(np.mean(kill)),
    }
    return yw, info


def _sigma_from(x: np.ndarray, mode: str, sigma_fixed: float) -> float:
    mode = str(mode).lower().strip()
    if mode == "fixed":
        return float(sigma_fixed)

    x64 = np.asarray(x, dtype=np.float64).reshape(-1)
    if x64.size < 4:
        return 1.0

    if mode == "std":
        s = float(np.std(x64))
    elif mode == "mad":
        med = float(np.median(x64))
        s = float(1.4826 * np.median(np.abs(x64 - med)))
    else:
        raise ValueError("Unknown sigma_mode '%s'" % mode)

    if not np.isfinite(s) or s < 1e-12:
        s = 1.0
    return s


# -----------------------------------------------------------------------------
# Metadata
# -----------------------------------------------------------------------------

def _build_meta_from_h5(
    f: h5py.File,
    idx: int,
    vec_keys: Sequence[str],
    scalar_keys: Sequence[str],
    nan_to_num: bool = True,
) -> np.ndarray:
    parts: List[np.ndarray] = []

    for key in vec_keys:
        parts.append(np.asarray(f[key][idx], dtype=np.float32).reshape(-1))

    for key in scalar_keys:
        parts.append(np.asarray(f[key][idx], dtype=np.float32).reshape(1))

    if parts:
        out = np.concatenate(parts, axis=0).astype(np.float32, copy=False)
    else:
        out = np.zeros((0,), dtype=np.float32)

    if nan_to_num:
        out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    return out


def _normalize_meta(meta: np.ndarray, mean: Optional[np.ndarray], std: Optional[np.ndarray]) -> np.ndarray:
    if mean is None or std is None:
        return meta

    mean = np.asarray(mean, dtype=np.float32).reshape(-1)
    std = np.asarray(std, dtype=np.float32).reshape(-1)
    if mean.shape[0] != meta.shape[0] or std.shape[0] != meta.shape[0]:
        return meta

    return ((meta - mean) / np.maximum(std, 1e-8)).astype(np.float32, copy=False)


# -----------------------------------------------------------------------------
# Masks
# -----------------------------------------------------------------------------

def _load_mask_or_lengths(f: h5py.File, idx: int, L: int, pad_side: str = "left") -> np.ndarray:
    for key in ("mask", "waveform_mask"):
        if key in f:
            try:
                m = np.asarray(f[key][idx], dtype=np.float32).reshape(-1)
                if m.size == L:
                    m = np.nan_to_num(m, nan=0.0, posinf=0.0, neginf=0.0)
                    return np.clip(m, 0.0, 1.0).astype(np.float32, copy=False)
            except Exception:
                pass

    if "lengths" in f:
        try:
            ln = int(np.asarray(f["lengths"][idx]).item())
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


# -----------------------------------------------------------------------------
# Dataset
# -----------------------------------------------------------------------------

class NoisyWaveDataset(Dataset):
    def __init__(
        self,
        h5_path: str,
        sigma_mode: str = "std",
        sigma_fixed: float = 1.0,
        allow_no_signal: bool = False,
        include_metadata: bool = True,
        meta_vec_keys: Optional[Sequence[str]] = None,
        meta_scalar_keys: Optional[Sequence[str]] = None,
        meta_mean: Optional[np.ndarray] = None,
        meta_std: Optional[np.ndarray] = None,
        mass_scale: float = 80.0,
        pad_side: str = "left",
        whiten_scale: str = "none",
        f_low_override: Optional[float] = None,
        require_saved_psd: Optional[bool] = None,
    ):
        super().__init__()
        self.h5_path = resolve_h5_path(h5_path)
        self.h5: Optional[h5py.File] = None

        self.sigma_mode = str(sigma_mode).lower().strip()
        self.sigma_fixed = float(sigma_fixed)
        self.allow_no_signal = bool(allow_no_signal)
        self.include_metadata = bool(include_metadata)

        self.meta_vec_keys_req = list(meta_vec_keys) if meta_vec_keys is not None else []
        self.meta_scalar_keys_req = list(meta_scalar_keys) if meta_scalar_keys is not None else []
        self.meta_mean = None if meta_mean is None else np.asarray(meta_mean, dtype=np.float32)
        self.meta_std = None if meta_std is None else np.asarray(meta_std, dtype=np.float32)
        self.mass_scale = float(mass_scale)

        self.pad_side = str(pad_side).lower().strip()
        if self.pad_side not in ("left", "right"):
            raise ValueError("pad_side must be 'left' or 'right'")

        self.whiten_scale = str(whiten_scale).lower().strip()
        if self.whiten_scale not in ("none", "sqrt_4df"):
            raise ValueError("whiten_scale must be 'none' or 'sqrt_4df'")

        self.f_low_override = None if f_low_override is None else float(f_low_override)

        # Infer the saved-PSD requirement from HDF5 provenance by default.
        # ET-derived datasets must use their saved detector PSD, while legacy
        # aLIGO datasets may retain the analytic aLIGO fallback.
        self.require_saved_psd = None if require_saved_psd is None else bool(require_saved_psd)
        self._requires_saved_psd = False
        self.detector_mode = "unknown"
        self.psd_model_kind = "unknown"
        self.psd_source = "unknown"
        self.psd_key = ""

        self.N = 0
        self.fs = 4096.0
        self._f_lower_attr = 20.0

        self._noisy = None
        self._signal = None
        self._noise = None
        self._psd_model = None
        self._psd_f_lower = None
        self._analysis_f_lower = None

        self.meta_vec_keys_res: List[str] = []
        self.meta_scalar_keys_res: List[str] = []
        self._ensure_open()

    def __getstate__(self):
        state = dict(self.__dict__)
        state["h5"] = None
        state["_noisy"] = None
        state["_signal"] = None
        state["_noise"] = None
        state["_psd_model"] = None
        state["_psd_f_lower"] = None
        state["_analysis_f_lower"] = None
        return state

    def _ensure_open(self) -> None:
        if self.h5 is not None:
            return

        try:
            self.h5 = h5py.File(self.h5_path, "r", swmr=True)
        except Exception:
            self.h5 = h5py.File(self.h5_path, "r")

        noisy_key = _first_existing_key(self.h5, ["noisy", "noisy_signal", "measurement"])
        if noisy_key is None:
            raise KeyError("H5 needs a noisy, noisy_signal, or measurement dataset")
        self._noisy = self.h5[noisy_key]

        signal_key = _first_existing_key(self.h5, ["signal", "clean", "waveform"])
        if signal_key is not None:
            self._signal = self.h5[signal_key]
        elif not self.allow_no_signal:
            raise KeyError("H5 needs a signal dataset. Set allow_no_signal=True to skip it")

        noise_key = _first_existing_key(self.h5, ["noise"])
        psd_key = _first_existing_key(self.h5, ["psd_model", "psd", "full_psd", "psd_onesided"])
        self._noise = None if noise_key is None else self.h5[noise_key]
        self._psd_model = None if psd_key is None else self.h5[psd_key]
        self._psd_f_lower = self.h5.get("psd_f_lower", None)
        self._analysis_f_lower = self.h5.get("analysis_f_lower", None)

        attrs = self.h5.attrs
        self.detector_mode = _decode_attr(attrs.get("detector_mode", "unknown"), "unknown").lower().strip()
        self.psd_model_kind = _decode_attr(attrs.get("psd_model_kind", "unknown"), "unknown").strip()
        self.psd_source = _decode_attr(attrs.get("psd_source", "unknown"), "unknown").strip()
        self.psd_key = "" if psd_key is None else str(psd_key)

        # Require saved PSDs for ET-derived datasets unless the caller
        # explicitly overrides this policy.
        if self.require_saved_psd is None:
            mode = self.detector_mode
            et_like = (
                mode == "et"
                or mode == "et_noise_swap"
                or mode.startswith("et_")
                or mode.startswith("et-")
            )
            et_case = _decode_attr(attrs.get("et_case", ""), "").strip().upper()
            et_like = et_like or et_case in ("A", "B")
            self._requires_saved_psd = bool(et_like)
        else:
            self._requires_saved_psd = bool(self.require_saved_psd)

        if self._requires_saved_psd and self._psd_model is None:
            raise RuntimeError(
                "Dataset requires its saved detector PSD, but none of "
                "'psd_model', 'psd', 'full_psd', or 'psd_onesided' is present. "
                "detector_mode=%r psd_model_kind=%r. Regenerate with --save-psd "
                "rather than falling back to aLIGO whitening."
                % (self.detector_mode, self.psd_model_kind)
            )

        self.N = int(self._noisy.shape[0])
        if self._signal is not None and int(self._signal.shape[0]) != self.N:
            raise ValueError("signal and noisy have different sample counts")

        fs_attr = float(attrs.get("sampling_rate", 0.0))
        dt_attr = float(attrs.get("delta_t", 1.0 / 4096.0))
        self.fs = fs_attr if fs_attr > 0.0 else float(1.0 / dt_attr)
        self._f_lower_attr = float(attrs.get("f_lower", 20.0))

        if self.include_metadata:
            if not (self.meta_vec_keys_req or self.meta_scalar_keys_req):
                self.meta_scalar_keys_req = list(_DEFAULT_FREQ_SCALAR_KEYS)
            self.meta_vec_keys_res = [_resolve_one_key(self.h5, k) for k in self.meta_vec_keys_req]
            self.meta_scalar_keys_res = [_resolve_one_key(self.h5, k) for k in self.meta_scalar_keys_req]
        else:
            self.meta_vec_keys_res = []
            self.meta_scalar_keys_res = []

    def close(self) -> None:
        if self.h5 is not None:
            try:
                self.h5.close()
            except Exception:
                pass
        self.h5 = None

    def __enter__(self):
        self._ensure_open()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def __del__(self):
        self.close()

    def __len__(self) -> int:
        self._ensure_open()
        return int(self.N)

    def _get_f_low_for_idx(self, idx: int) -> float:
        if self.f_low_override is not None:
            return float(self.f_low_override)

        if self._psd_f_lower is not None:
            try:
                return float(np.asarray(self._psd_f_lower[idx]).item())
            except Exception:
                pass

        if self._analysis_f_lower is not None:
            try:
                return float(np.asarray(self._analysis_f_lower[idx]).item())
            except Exception:
                pass

        return float(self._f_lower_attr)

    def _fetch_model_psd_for_idx(self, idx: int, L: int) -> np.ndarray:
        f_low = self._get_f_low_for_idx(idx)
        if self._psd_model is not None:
            Pm = np.asarray(self._psd_model[idx], dtype=np.float64).reshape(-1)
            return _interp_psd_to_length(Pm, L, self.fs)

        if self._requires_saved_psd:
            raise RuntimeError(
                "Saved detector PSD is required for detector_mode=%r, but no PSD dataset is open."
                % self.detector_mode
            )

        # Retain the analytic fallback only for legacy aLIGO datasets.
        return aligo_psd_for(L, self.fs, f_low)

    def _read_meta_vector(self, idx: int) -> np.ndarray:
        if not self.include_metadata:
            return np.zeros((0,), dtype=np.float32)

        meta = _build_meta_from_h5(self.h5, idx, self.meta_vec_keys_res, self.meta_scalar_keys_res)

        if self.mass_scale and self.mass_scale > 0:
            n_vec = 0
            for key in self.meta_vec_keys_res:
                try:
                    n_vec += int(np.asarray(self.h5[key][idx]).reshape(-1).shape[0])
                except Exception:
                    pass

            for j, key in enumerate(self.meta_scalar_keys_res):
                if key in ("mass1", "mass2"):
                    pos = n_vec + j
                    if 0 <= pos < meta.shape[0]:
                        meta[pos] = meta[pos] / float(self.mass_scale)

        return _normalize_meta(meta, self.meta_mean, self.meta_std)

    def __getitem__(self, idx: int):
        self._ensure_open()

        noisy_np = np.asarray(self._noisy[idx], dtype=np.float32).reshape(-1)
        noisy_np = np.nan_to_num(noisy_np, nan=0.0, posinf=0.0, neginf=0.0)

        if self._signal is not None:
            clean_np = np.asarray(self._signal[idx], dtype=np.float32).reshape(-1)
            clean_np = np.nan_to_num(clean_np, nan=0.0, posinf=0.0, neginf=0.0)
        else:
            clean_np = np.zeros_like(noisy_np, dtype=np.float32)

        L = int(noisy_np.shape[0])
        mask_np = _load_mask_or_lengths(self.h5, idx, L, pad_side=self.pad_side)

        f_low = self._get_f_low_for_idx(idx)
        P = self._fetch_model_psd_for_idx(idx, L)

        noisy_w, _ = _whiten_fft_safe(noisy_np, P, fs=self.fs, f_low=f_low, scale=self.whiten_scale)
        clean_w, _ = _whiten_fft_safe(clean_np, P, fs=self.fs, f_low=f_low, scale=self.whiten_scale)

        if self._noise is not None:
            noise_np = np.asarray(self._noise[idx], dtype=np.float32).reshape(-1)
            if noise_np.shape[0] == L:
                noise_np = np.nan_to_num(noise_np, nan=0.0, posinf=0.0, neginf=0.0)
                noise_w, _ = _whiten_fft_safe(noise_np, P, fs=self.fs, f_low=f_low, scale=self.whiten_scale)
                base_for_sigma = noise_w
            else:
                base_for_sigma = noisy_w
        else:
            base_for_sigma = noisy_w

        sigma = _sigma_from(base_for_sigma, self.sigma_mode, self.sigma_fixed)
        meta = self._read_meta_vector(idx)

        clean_t = torch.from_numpy(clean_w).unsqueeze(0)
        noisy_t = torch.from_numpy(noisy_w).unsqueeze(0)
        sigma_t = torch.tensor([sigma], dtype=torch.float32)
        mask_t = torch.from_numpy(mask_np.astype(np.float32, copy=False)).unsqueeze(0)
        meta_t = torch.from_numpy(meta.astype(np.float32, copy=False))

        return clean_t, noisy_t, sigma_t, mask_t, meta_t


# -----------------------------------------------------------------------------
# Batch collation
# -----------------------------------------------------------------------------

def make_pad_collate(pad_side: str = "left"):
    pad_side = str(pad_side).lower().strip()
    if pad_side not in ("left", "right"):
        raise ValueError("pad_side must be 'left' or 'right'")

    def _pad(x: torch.Tensor, target: int) -> torch.Tensor:
        pad = int(target) - int(x.shape[-1])
        if pad <= 0:
            return x
        if pad_side == "left":
            return torch.nn.functional.pad(x, (pad, 0), mode="constant", value=0.0)
        return torch.nn.functional.pad(x, (0, pad), mode="constant", value=0.0)

    def _collate(
        batch: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        clean_list, noisy_list, sigma_list, mask_list, meta_list = zip(*batch)
        Lmax = int(max(x.shape[-1] for x in noisy_list))

        clean_pad = torch.stack([_pad(x, Lmax) for x in clean_list], dim=0)
        noisy_pad = torch.stack([_pad(x, Lmax) for x in noisy_list], dim=0)
        mask_pad = torch.stack([_pad(x, Lmax) for x in mask_list], dim=0)
        sigma = torch.cat(sigma_list, dim=0).view(-1, 1)
        meta = torch.stack(meta_list, dim=0)

        return clean_pad, noisy_pad, sigma, mask_pad, meta

    return _collate


# -----------------------------------------------------------------------------
# DataLoader construction
# -----------------------------------------------------------------------------

def make_dataloader(
    h5_path: str,
    batch_size: int = 16,
    shuffle: bool = True,
    num_workers: int = 4,
    prefetch_factor: int = 2,
    persistent_workers: bool = True,
    pin_memory: Optional[bool] = None,
    sigma_mode: str = "std",
    sigma_fixed: float = 1.0,
    allow_no_signal: bool = False,
    include_metadata: bool = True,
    meta_vec_keys: Optional[Sequence[str]] = None,
    meta_scalar_keys: Optional[Sequence[str]] = None,
    meta_mean: Optional[np.ndarray] = None,
    meta_std: Optional[np.ndarray] = None,
    mass_scale: float = 80.0,
    pad_side: str = "left",
    whiten_scale: str = "none",
    f_low_override: Optional[float] = None,
    require_saved_psd: Optional[bool] = None,
) -> DataLoader:
    ds = NoisyWaveDataset(
        h5_path=h5_path,
        sigma_mode=sigma_mode,
        sigma_fixed=sigma_fixed,
        allow_no_signal=allow_no_signal,
        include_metadata=include_metadata,
        meta_vec_keys=meta_vec_keys,
        meta_scalar_keys=meta_scalar_keys,
        meta_mean=meta_mean,
        meta_std=meta_std,
        mass_scale=mass_scale,
        pad_side=pad_side,
        whiten_scale=whiten_scale,
        f_low_override=f_low_override,
        require_saved_psd=require_saved_psd,
    )

    if pin_memory is None:
        pin_memory = torch.cuda.is_available()

    dl_kwargs = {
        "dataset": ds,
        "batch_size": int(batch_size),
        "shuffle": bool(shuffle),
        "num_workers": int(num_workers),
        "collate_fn": make_pad_collate(pad_side),
        "pin_memory": bool(pin_memory),
        "persistent_workers": bool(persistent_workers) if int(num_workers) > 0 else False,
        "drop_last": False,
    }

    if int(num_workers) > 0:
        dl_kwargs["prefetch_factor"] = int(prefetch_factor)

    return DataLoader(**dl_kwargs)