"""EuroSAT RGB wrapper with stratified splits, local zip, and Hugging Face fallbacks."""

from __future__ import annotations

import zipfile
from collections import defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any
from urllib.error import URLError

import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision.datasets import EuroSAT, ImageFolder
from torchvision.transforms.functional import pil_to_tensor

_VALID_SOURCES = ("auto", "torchvision", "hf", "local_zip")
_HF_EUROSAT_REPO = "blanchon/EuroSAT_RGB"
_IMG_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}


def build_stratified_split_indices(
    labels: Sequence[int] | np.ndarray,
    train_frac: float = 0.80,
    val_frac: float = 0.10,
    seed: int = 42,
) -> dict[str, list[int]]:
    """Build deterministic stratified train/val/test index lists."""
    if train_frac <= 0.0 or val_frac < 0.0 or train_frac + val_frac >= 1.0:
        raise ValueError(
            f"Invalid split fractions: train_frac={train_frac}, val_frac={val_frac}. "
            "Require train_frac > 0, val_frac >= 0, train_frac + val_frac < 1."
        )

    by_class: dict[int, list[int]] = defaultdict(list)
    for idx, y in enumerate(labels):
        by_class[int(y)].append(idx)

    rng = np.random.default_rng(seed)
    train_idx: list[int] = []
    val_idx: list[int] = []
    test_idx: list[int] = []

    for cls in sorted(by_class):
        cls_indices = np.asarray(by_class[cls], dtype=np.int64)
        rng.shuffle(cls_indices)
        n = len(cls_indices)
        n_train = int(round(n * train_frac))
        n_val = int(round(n * val_frac))
        # Ensure every split keeps valid bounds even on tiny mock datasets.
        if n >= 3:
            n_train = max(1, min(n - 2, n_train))
            if val_frac > 0.0:
                n_val = max(1, min(n - n_train - 1, n_val))
            else:
                n_val = 0
        else:
            n_train = min(n, max(1, n_train))
            n_val = min(n - n_train, n_val)

        train_idx.extend(cls_indices[:n_train].tolist())
        val_idx.extend(cls_indices[n_train : n_train + n_val].tolist())
        test_idx.extend(cls_indices[n_train + n_val :].tolist())

    return {
        "train": sorted(train_idx),
        "val": sorted(val_idx),
        "test": sorted(test_idx),
    }


def _to_float32_chw(sample_img: Any) -> torch.Tensor:
    if isinstance(sample_img, torch.Tensor):
        t = sample_img.to(dtype=torch.float32)
        if t.ndim != 3:
            raise ValueError(f"Expected (C, H, W) tensor, got shape {tuple(t.shape)}")
        return t.contiguous()
    # PIL Image -> float32 [0, 1] CHW
    return (pil_to_tensor(sample_img).to(dtype=torch.float32) / 255.0).contiguous()


def _dir_has_image_classes(candidate: Path) -> bool:
    if not candidate.is_dir():
        return False
    subdirs = [p for p in candidate.iterdir() if p.is_dir() and not p.name.startswith(".")]
    if not subdirs:
        return False
    for sd in subdirs:
        if any(f.is_file() and f.suffix.lower() in _IMG_SUFFIXES for f in sd.iterdir()):
            return True
    return False


def _find_image_folder_root(extract_root: Path) -> Path:
    """Locate ``2750/<class>/*.jpg`` (or direct ``<class>/*.jpg``) inside ``extract_root``."""
    for candidate in (
        extract_root / "2750",
        extract_root / "eurosat" / "2750",
        extract_root / "EuroSAT_RGB",
        extract_root,
    ):
        if _dir_has_image_classes(candidate):
            return candidate
    # Fallback shallow walk (up to depth 2).
    for child in sorted(extract_root.iterdir()):
        if child.is_dir() and _dir_has_image_classes(child):
            return child
        if child.is_dir():
            for grandchild in sorted(child.iterdir()):
                if grandchild.is_dir() and _dir_has_image_classes(grandchild):
                    return grandchild
    raise FileNotFoundError(
        f"Could not find EuroSAT class folders (e.g. '2750/<class>/*.jpg') under {extract_root}."
    )


def _extract_zip_safely(zip_path: Path, dest_dir: Path) -> None:
    """Extract a zip archive while rejecting path-traversal members."""
    dest_resolved = dest_dir.resolve()
    dest_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            target = (dest_dir / member.filename).resolve()
            if not str(target).startswith(str(dest_resolved) + "/") and target != dest_resolved:
                raise ValueError(f"Unsafe zip member path detected: {member.filename!r}")
        zf.extractall(dest_dir)


def _load_local_zip(zip_path: Path, root: Path) -> ImageFolder:
    if not zip_path.is_file():
        raise FileNotFoundError(f"local_zip_path not found: {zip_path}")
    extract_dir = root / "extracted"
    # Skip extraction if already populated with valid class folders.
    if not extract_dir.exists():
        _extract_zip_safely(zip_path, extract_dir)
    else:
        try:
            folder_root = _find_image_folder_root(extract_dir)
            return ImageFolder(root=str(folder_root))
        except FileNotFoundError:
            _extract_zip_safely(zip_path, extract_dir)
    folder_root = _find_image_folder_root(extract_dir)
    return ImageFolder(root=str(folder_root))


class _HFEuroSATAdapter(Dataset):
    """Lightweight adapter exposing ``.targets`` over a Hugging Face EuroSAT dataset."""

    def __init__(self, hf_ds: Any) -> None:
        self._ds = hf_ds
        if "label" not in hf_ds.column_names:
            raise ValueError(
                f"Expected 'label' column in {_HF_EUROSAT_REPO}, got {hf_ds.column_names}"
            )
        self.targets = [int(y) for y in hf_ds["label"]]

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, idx: int) -> tuple[Any, int]:
        row = self._ds[int(idx)]
        return row["image"], int(row["label"])


def _load_hf_eurosat() -> _HFEuroSATAdapter:
    try:
        from datasets import concatenate_datasets, load_dataset  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            f"Hugging Face fallback requires optional package 'datasets' to load "
            f"{_HF_EUROSAT_REPO}.\n"
            "Install it with:\n"
            "  pip install datasets\n"
            "Or pass local_zip_path='/path/to/EuroSAT_RGB.zip' with source='local_zip'."
        ) from exc

    ds_dict = load_dataset(_HF_EUROSAT_REPO)
    if hasattr(ds_dict, "keys"):
        splits = [ds_dict[k] for k in sorted(ds_dict.keys())]
        merged = splits[0] if len(splits) == 1 else concatenate_datasets(splits)
    else:
        merged = ds_dict
    return _HFEuroSATAdapter(merged)


class EuroSATDataset(Dataset):
    """Stratified train/val/test wrapper over EuroSAT RGB with offline/HF fallbacks."""

    def __init__(
        self,
        root: str | Path,
        split: str = "train",
        train_frac: float = 0.80,
        val_frac: float = 0.10,
        seed: int = 42,
        transform: Callable[[torch.Tensor], Any] | None = None,
        download: bool = True,
        base_dataset: Dataset | None = None,
        local_zip_path: str | Path | None = None,
        source: str = "auto",
    ) -> None:
        if split not in ("train", "val", "test"):
            raise ValueError(f"split must be 'train', 'val', or 'test', got {split!r}")
        if source not in _VALID_SOURCES:
            raise ValueError(f"source must be one of {_VALID_SOURCES}, got {source!r}")

        self.root = Path(root)
        self.split = split
        self.transform = transform
        self.source = source

        if base_dataset is not None:
            self._base = base_dataset
        elif source == "local_zip":
            if local_zip_path is None:
                raise ValueError("source='local_zip' requires local_zip_path to be set.")
            self._base = _load_local_zip(Path(local_zip_path), self.root)
        elif source == "hf":
            self._base = _load_hf_eurosat()
        elif source == "torchvision":
            self._base = self._load_torchvision(download=download)
        else:
            # source == "auto": prefer local_zip -> already-extracted cache -> torchvision -> HF.
            extracted_dir = self.root / "extracted"
            cached_folder: Path | None = None
            if local_zip_path is not None and Path(local_zip_path).is_file():
                self._base = _load_local_zip(Path(local_zip_path), self.root)
            else:
                if extracted_dir.is_dir():
                    try:
                        cached_folder = _find_image_folder_root(extracted_dir)
                    except FileNotFoundError:
                        cached_folder = None
                if cached_folder is not None:
                    self._base = ImageFolder(root=str(cached_folder))
                else:
                    try:
                        self._base = self._load_torchvision(download=download)
                    except (URLError, OSError, RuntimeError) as tv_exc:
                        if not download:
                            raise
                        try:
                            self._base = _load_hf_eurosat()
                        except Exception as hf_exc:
                            raise RuntimeError(
                                "EuroSAT failed from both torchvision and Hugging Face fallback.\n"
                                f"- torchvision error: {tv_exc}\n"
                                f"- HF ({_HF_EUROSAT_REPO}) error: {hf_exc}\n"
                                "Fix: install 'datasets' (pip install datasets) or download "
                                "EuroSAT_RGB.zip manually and pass local_zip_path=..."
                            ) from hf_exc

        targets = self._extract_targets(self._base)
        split_map = build_stratified_split_indices(
            targets, train_frac=train_frac, val_frac=val_frac, seed=seed
        )
        self.indices = split_map[split]

    def _load_torchvision(self, download: bool) -> EuroSAT:
        try:
            return EuroSAT(root=str(self.root), download=download)
        except (URLError, OSError) as exc:
            msg = str(exc)
            if "CERTIFICATE_VERIFY_FAILED" in msg or "SSL" in msg.upper():
                raise RuntimeError(
                    "EuroSAT download failed due to macOS SSL certificate verification.\n"
                    "Fix with certifi (do NOT disable SSL verification globally):\n"
                    "  export SSL_CERT_FILE=$(python -c "
                    "'import certifi; print(certifi.where())')\n"
                    f"Original error: {exc}"
                ) from exc
            raise

    @staticmethod
    def _extract_targets(ds: Dataset) -> list[int]:
        if hasattr(ds, "targets"):
            return [int(y) for y in getattr(ds, "targets")]
        return [int(ds[i][1]) for i in range(len(ds))]

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        raw_img, label = self._base[self.indices[idx]]
        img = _to_float32_chw(raw_img)
        if not torch.isfinite(img).all():
            raise ValueError(f"Non-finite pixel detected in EuroSAT sample idx={self.indices[idx]}")
        out_img = self.transform(img) if self.transform is not None else img
        return {"image": out_img, "label": int(label)}
