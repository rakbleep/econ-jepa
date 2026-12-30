"""Fork-safe lazy memmap Dataset for preprocessed SustainBench DHS shards."""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from src.data.transforms import normalize_with_stats

_CHANNEL_SUBSETS: dict[int, list[int]] = {
    3: [2, 1, 0],        # RGB (RED, GREEN, BLUE)
    4: [2, 1, 0, 7],     # RGB + NIGHTLIGHTS
    8: [0, 1, 2, 3, 4, 5, 6, 7],
}

_META_REQUIRED_KEYS = (
    "wealth",
    "country",
    "country_idx",
    "urban_rural",
    "year",
    "is_viirs",
    "lat",
    "lon",
    "cluster_id",
)


def _decode_str(val: Any) -> str:
    if isinstance(val, (bytes, np.bytes_)):
        return val.decode("utf-8")
    return str(val)


class DHSShardDataset(Dataset):
    """Dataset reading ``{split}_images.npy`` lazily via ``np.memmap``.

    Safe for multi-worker DataLoaders because the memmap handle is opened lazily
    per process ID inside ``__getitem__`` rather than before ``fork``.
    """

    def __init__(
        self,
        shard_dir: str | Path,
        split: str = "train",
        norm_stats_path: str | Path | None = None,
        in_chans: int = 8,
        transform: Callable[[torch.Tensor], Any] | None = None,
        standardize: bool = True,
    ) -> None:
        if in_chans not in _CHANNEL_SUBSETS:
            raise ValueError(f"in_chans must be one of {sorted(_CHANNEL_SUBSETS)}, got {in_chans}")

        self.shard_dir = Path(shard_dir)
        self.split = split
        self.in_chans = in_chans
        self.channel_indices = _CHANNEL_SUBSETS[in_chans]
        self.transform = transform
        self.standardize = standardize

        self.images_path = self.shard_dir / f"{split}_images.npy"
        self.meta_path = self.shard_dir / f"{split}_meta.npz"
        if not self.images_path.is_file():
            raise FileNotFoundError(f"Missing DHS image shard: {self.images_path}")
        if not self.meta_path.is_file():
            raise FileNotFoundError(f"Missing DHS metadata shard: {self.meta_path}")

        # Inspect header shape without retaining an open memmap handle across fork().
        probe = np.load(self.images_path, mmap_mode="r")
        if probe.ndim != 4:
            raise ValueError(
                f"Expected 4D array in {self.images_path}, got shape {probe.shape}"
            )
        self._shape = tuple(probe.shape)
        self._dtype = probe.dtype
        self._channels_first = self._detect_channels_first(self._shape)
        del probe

        with np.load(self.meta_path, allow_pickle=True) as meta:
            missing = [k for k in _META_REQUIRED_KEYS if k not in meta.files]
            if missing:
                raise KeyError(
                    f"Missing required keys {missing} in {self.meta_path}. "
                    f"Found: {meta.files}"
                )
            self.wealth = np.asarray(meta["wealth"], dtype=np.float32)
            self.country = np.asarray([_decode_str(c) for c in meta["country"]], dtype=object)
            self.country_idx = np.asarray(meta["country_idx"], dtype=np.int64)
            self.urban_rural = np.asarray(meta["urban_rural"], dtype=np.int64)
            self.year = np.asarray(meta["year"], dtype=np.int64)
            self.is_viirs = np.asarray(meta["is_viirs"], dtype=bool)
            self.lat = np.asarray(meta["lat"], dtype=np.float32)
            self.lon = np.asarray(meta["lon"], dtype=np.float32)
            self.cluster_id = np.asarray([_decode_str(c) for c in meta["cluster_id"]], dtype=object)

        if len(self.wealth) != self._shape[0]:
            raise ValueError(
                f"Image count ({self._shape[0]}) != metadata count ({len(self.wealth)})"
            )

        # Load train-country normalization stats if requested and available.
        self.norm_stats: dict[str, Any] | None = None
        stats_file = Path(norm_stats_path) if norm_stats_path is not None else (
            self.shard_dir / "norm_stats.json"
        )
        if self.standardize and stats_file.is_file():
            with stats_file.open("r", encoding="utf-8") as f:
                self.norm_stats = json.load(f)
        elif self.standardize and norm_stats_path is not None:
            raise FileNotFoundError(f"Requested norm_stats_path not found: {stats_file}")

        self._memmap: np.ndarray | None = None
        self._memmap_pid: int | None = None

    @staticmethod
    def _detect_channels_first(shape: tuple[int, ...]) -> bool:
        _, d1, d2, d3 = shape
        if d1 in (3, 4, 8) and d3 not in (3, 4, 8):
            return True
        if d3 in (3, 4, 8) and d1 not in (3, 4, 8):
            return False
        if d1 == 8:
            return True
        if d3 == 8:
            return False
        raise ValueError(f"Cannot unambiguously determine channel axis from shape {shape}")

    def _get_memmap(self) -> np.ndarray:
        pid = os.getpid()
        if self._memmap is None or self._memmap_pid != pid:
            self._memmap = np.load(self.images_path, mmap_mode="r")
            self._memmap_pid = pid
        return self._memmap

    def __len__(self) -> int:
        return int(self._shape[0])

    def __getitem__(self, idx: int) -> dict[str, Any]:
        arr = self._get_memmap()
        # Copy slice to a writable float32 array (avoids non-writable memmap warnings
        # and fp16 CPU/MPS Conv2d/transform bugs).
        raw = np.array(arr[idx], dtype=np.float32, copy=True)
        if not self._channels_first:
            raw = np.transpose(raw, (2, 0, 1)).copy()

        img = torch.from_numpy(raw)
        if not torch.isfinite(img).all():
            raise ValueError(
                f"Non-finite value detected in {self.images_path} at index {idx} "
                f"(cluster_id={self.cluster_id[idx]})."
            )

        if self.standardize and self.norm_stats is not None:
            if not self.norm_stats.get("already_standardized", False):
                log1p_channels = self.norm_stats.get("log1p_channels") or []
                if log1p_channels and not self.norm_stats.get("log1p_applied_in_shard", False):
                    for ch in log1p_channels:
                        ch_idx = int(ch)
                        if 0 <= ch_idx < img.shape[0]:
                            img[ch_idx] = torch.log1p(img[ch_idx].clamp_min(0.0))
                clip_bounds = self.norm_stats.get("clip_bounds")
                if clip_bounds is not None:
                    clip_bounds = (clip_bounds[0], clip_bounds[1])
                img = normalize_with_stats(
                    img,
                    mean=self.norm_stats["mean"],
                    std=self.norm_stats["std"],
                    clip_bounds=clip_bounds,
                )

        if img.shape[0] == 8 and self.in_chans != 8:
            img = img[self.channel_indices].contiguous()
        elif img.shape[0] != self.in_chans:
            raise ValueError(
                f"Shard has {img.shape[0]} channels, incompatible with in_chans={self.in_chans}"
            )

        if self.transform is not None:
            image_out = self.transform(img)
        else:
            image_out = img.contiguous()

        return {
            "image": image_out,
            "wealth": float(self.wealth[idx]),
            "country": str(self.country[idx]),
            "country_idx": int(self.country_idx[idx]),
            "urban_rural": int(self.urban_rural[idx]),
            "year": int(self.year[idx]),
            "is_viirs": bool(self.is_viirs[idx]),
            "lat": float(self.lat[idx]),
            "lon": float(self.lon[idx]),
            "cluster_id": str(self.cluster_id[idx]),
        }
