"""Fast offline Phase 1 verification tests for Econ-JEPA."""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pytest
import torch

from scripts.prepare_dhs_shards import build_shards, compute_train_norm_stats
from src.data.dhs_dataset import DHSShardDataset
from src.data.eurosat_dataset import EuroSATDataset
from src.data.splits import (
    BAND_NAMES,
    NTL_CHANNEL_IDX,
    assert_zero_country_overlap,
    iter_country_group_kfold,
    load_country_splits,
    make_country_split,
    save_country_splits,
)
from src.data.transforms import (
    SatelliteBasicTransform,
    SatelliteMultiCropTransform,
    apply_ntl_dropout,
    normalize_with_stats,
)
from src.utils.device import get_device_config, log_memory_stats
from src.utils.logger import JSONLLogger
from src.utils.seed import seed_everything


def test_device_config_rules() -> None:
    cpu_cfg = get_device_config("cpu")
    assert cpu_cfg.device_type == "cpu"
    assert cpu_cfg.amp_enabled is False
    assert cpu_cfg.amp_dtype == torch.float32
    assert cpu_cfg.use_grad_scaler is False
    assert cpu_cfg.num_workers == 0
    assert cpu_cfg.pin_memory is False
    assert cpu_cfg.persistent_workers is False
    assert isinstance(log_memory_stats(cpu_cfg), dict)

    if torch.backends.mps.is_available():
        mps_cfg = get_device_config("mps")
        assert mps_cfg.device_type == "mps"
        assert mps_cfg.amp_enabled is False
        assert mps_cfg.amp_dtype == torch.float32
        assert mps_cfg.use_grad_scaler is False
        assert mps_cfg.num_workers == 0
        assert mps_cfg.pin_memory is False
        assert mps_cfg.persistent_workers is False
        assert isinstance(log_memory_stats(mps_cfg), dict)

    auto_cfg = get_device_config(None)
    assert auto_cfg.device_type in {"cuda", "mps", "cpu"}
    if auto_cfg.device_type == "cuda":
        assert auto_cfg.amp_enabled is True
        assert auto_cfg.amp_dtype == torch.float16
        assert auto_cfg.use_grad_scaler is True
        assert auto_cfg.num_workers == 2
        assert auto_cfg.pin_memory is True
        assert auto_cfg.persistent_workers is True


def test_seed_and_jsonl_logger(tmp_path: Path) -> None:
    seed_everything(123)
    py_a = random.random()
    np_a = float(np.random.rand())
    th_a = float(torch.rand(1).item())

    seed_everything(123)
    assert random.random() == py_a
    assert float(np.random.rand()) == np_a
    assert float(torch.rand(1).item()) == th_a

    run_dir = tmp_path / "run_01"
    logger = JSONLLogger(run_dir, header={"exp": "phase1_test", "split_hash": "abc123"})
    logger.log({"loss": 1.25, "eRank": 42.0}, step=1)
    logger.log({"loss": 0.75}, step=2)
    logger.close()

    metrics_file = run_dir / "metrics.jsonl"
    assert metrics_file.exists()
    rows = [
        json.loads(line)
        for line in metrics_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) == 3
    assert rows[0]["exp"] == "phase1_test"
    assert rows[1]["step"] == 1 and rows[1]["loss"] == pytest.approx(1.25)
    assert rows[2]["step"] == 2 and rows[2]["loss"] == pytest.approx(0.75)


def test_country_split_zero_overlap_and_group_kfold(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    countries = np.repeat([f"C{i:02d}" for i in range(10)], 20)
    urban_rural = (rng.random(len(countries)) < 0.35).astype(np.int64)

    split_a = make_country_split(countries, urban_rural=urban_rural, test_frac=0.20, seed=42)
    split_b = make_country_split(countries, urban_rural=urban_rural, test_frac=0.20, seed=42)
    assert split_a["split_hash"] == split_b["split_hash"]
    assert_zero_country_overlap(split_a["train_countries"], split_a["test_countries"])
    assert split_a["n_train_clusters"] + split_a["n_test_clusters"] == len(countries)

    with pytest.raises(ValueError):
        assert_zero_country_overlap(["C00", "C01"], ["C01", "C02"])

    split_file = tmp_path / "country_splits.json"
    saved_hash = save_country_splits(split_a, split_file)
    loaded = load_country_splits(split_file)
    assert loaded["split_hash"] == saved_hash
    assert loaded["train_countries"] == split_a["train_countries"]
    assert loaded["test_countries"] == split_a["test_countries"]

    n_folds = 0
    for tr_idx, va_idx in iter_country_group_kfold(countries, n_splits=5):
        tr_c = set(countries[tr_idx].tolist())
        va_c = set(countries[va_idx].tolist())
        assert tr_c.isdisjoint(va_c)
        assert len(np.intersect1d(tr_idx, va_idx)) == 0
        n_folds += 1
    assert n_folds == 5


@pytest.mark.parametrize("dtype_str", ["float32", "float16"])
def test_prepare_shards_mock_float32_and_float16(tmp_path: Path, dtype_str: str) -> None:
    out_dir = tmp_path / f"shards_{dtype_str}"
    splits_path = tmp_path / f"splits_{dtype_str}" / "country_splits.json"
    manifest = build_shards(
        output_dir=out_dir,
        splits_path=splits_path,
        img_size=96,
        dtype_str=dtype_str,
        test_frac=0.20,
        seed=42,
        mock=True,
        mock_n_clusters=120,
        mock_n_countries=10,
    )

    assert manifest["dtype"] == dtype_str
    assert manifest["img_size"] == 96
    assert manifest["sanitized_nonfinite_pixels"] > 0
    assert manifest["n_train"] + manifest["n_test"] == 120
    assert_zero_country_overlap(manifest["train_countries"], manifest["test_countries"])

    train_arr = np.load(out_dir / "train_images.npy")
    test_arr = np.load(out_dir / "test_images.npy")
    assert str(train_arr.dtype) == dtype_str
    assert str(test_arr.dtype) == dtype_str
    assert train_arr.shape[1:] == (8, 96, 96)
    assert test_arr.shape[1:] == (8, 96, 96)
    assert np.isfinite(train_arr).all()
    assert np.isfinite(test_arr).all()
    if dtype_str == "float16":
        assert float(train_arr.min()) >= -10.0 and float(train_arr.max()) <= 10.0
        assert float(test_arr.min()) >= -10.0 and float(test_arr.max()) <= 10.0

    # Verify manifest split hash matches on-disk split file.
    loaded_split = load_country_splits(splits_path)
    assert loaded_split["split_hash"] == manifest["split_hash"]

    norm_stats = json.loads((out_dir / "norm_stats.json").read_text(encoding="utf-8"))
    assert norm_stats["computed_on"] == "train_countries_only"
    assert norm_stats["split_hash"] == manifest["split_hash"]
    assert norm_stats["band_names"] == BAND_NAMES
    assert len(norm_stats["mean"]) == 8 and len(norm_stats["std"]) == 8

    # Check DHSShardDataset loading across 3, 4, and 8 channels.
    expected_keys = {
        "image",
        "wealth",
        "country",
        "country_idx",
        "urban_rural",
        "year",
        "is_viirs",
        "lat",
        "lon",
        "cluster_id",
    }
    for in_chans in (3, 4, 8):
        ds = DHSShardDataset(
            shard_dir=out_dir,
            split="train",
            norm_stats_path=out_dir / "norm_stats.json",
            in_chans=in_chans,
            standardize=True,
        )
        assert len(ds) == manifest["n_train"]
        item = ds[0]
        assert expected_keys.issubset(item.keys())
        img = item["image"]
        assert isinstance(img, torch.Tensor)
        assert img.dtype == torch.float32
        assert img.shape == (in_chans, 96, 96)
        assert torch.isfinite(img).all()
        # Must be writable copy, not read-only memmap view.
        img[0, 0, 0] = img[0, 0, 0] + 1.0


def test_norm_stats_strictly_train_countries_only(tmp_path: Path) -> None:
    out_dir = tmp_path / "shards_poison"
    splits_path = tmp_path / "splits" / "country_splits.json"
    manifest = build_shards(
        output_dir=out_dir,
        splits_path=splits_path,
        img_size=32,
        dtype_str="float32",
        seed=11,
        mock=True,
        mock_n_clusters=60,
        mock_n_countries=6,
    )
    baseline_stats = json.loads((out_dir / "norm_stats.json").read_text(encoding="utf-8"))

    # Poison test split with absurd 1e6 values — train norm stats must change by 0.0.
    test_path = out_dir / "test_images.npy"
    poisoned_test = np.full_like(np.load(test_path), 1e6, dtype=np.float32)
    np.save(test_path, poisoned_test)

    train_arr = np.load(out_dir / "train_images.npy")
    train_meta = dict(np.load(out_dir / "train_meta.npz", allow_pickle=True))
    recomputed = compute_train_norm_stats(
        train_images=train_arr,
        train_meta=train_meta,
        split_hash=manifest["split_hash"],
        dtype_str="float32",
        physical_scaling_applied=False,
        seed=11,
    )
    assert recomputed["mean"] == baseline_stats["mean"]
    assert recomputed["std"] == baseline_stats["std"]
    assert recomputed["computed_on"] == "train_countries_only"


def test_transforms_and_ntl_dropout() -> None:
    x = torch.arange(1, 8 * 96 * 96 + 1, dtype=torch.float32).reshape(8, 96, 96) / 1000.0

    # normalize_with_stats guards zero std cleanly.
    normed = normalize_with_stats(x, mean=[0.0] * 8, std=[0.0] * 8, clip_bounds=(-5.0, 5.0))
    assert torch.isfinite(normed).all()
    assert float(normed.min()) >= -5.0 and float(normed.max()) <= 5.0

    # p=0.0 is identity; p=1.0 zeroes ONLY channel 7.
    out0 = apply_ntl_dropout(x, p=0.0, ntl_channel=NTL_CHANNEL_IDX)
    assert torch.equal(out0, x)

    out1 = apply_ntl_dropout(x, p=1.0, ntl_channel=NTL_CHANNEL_IDX)
    assert torch.equal(out1[:NTL_CHANNEL_IDX], x[:NTL_CHANNEL_IDX])
    assert torch.all(out1[NTL_CHANNEL_IDX] == 0.0)
    # Original input must not be mutated in place.
    assert torch.any(x[NTL_CHANNEL_IDX] != 0.0)

    # Empirical drop rate over large batch matches ~0.35 and never touches bands 0..6.
    batch = torch.ones((1000, 8, 8, 8), dtype=torch.float32)
    gen = torch.Generator().manual_seed(0)
    dropped = apply_ntl_dropout(batch, p=0.35, ntl_channel=NTL_CHANNEL_IDX, generator=gen)
    assert torch.all(dropped[:, :NTL_CHANNEL_IDX] == 1.0)
    drop_rate = float((dropped[:, NTL_CHANNEL_IDX, 0, 0] == 0.0).float().mean().item())
    assert 0.30 <= drop_rate <= 0.40

    # SatelliteBasicTransform preserves shape and returns float32.
    basic = SatelliteBasicTransform(ntl_dropout_p=0.35)
    xb = basic(x)
    assert xb.shape == (8, 96, 96) and xb.dtype == torch.float32
    assert torch.isfinite(xb).all()

    # SatelliteMultiCropTransform returns 2 globals @ 96 and 4 locals @ 48.
    mc = SatelliteMultiCropTransform(
        n_global=2,
        n_local=4,
        global_size=96,
        local_size=48,
        global_scale=(0.55, 1.0),
        local_scale=(0.30, 0.55),
        ntl_dropout_p=0.35,
    )
    views = mc(x)
    assert len(views["globals"]) == 2
    assert len(views["locals"]) == 4
    for g in views["globals"]:
        assert g.shape == (8, 96, 96) and g.dtype == torch.float32 and torch.isfinite(g).all()
    for l_crop in views["locals"]:
        assert (
            l_crop.shape == (8, 48, 48)
            and l_crop.dtype == torch.float32
            and torch.isfinite(l_crop).all()
        )


def test_eurosat_wrapper_contract(tmp_path: Path) -> None:
    class _FakeEuroSAT:
        def __init__(self, root: str, download: bool = True, transform=None) -> None:
            self.n = 100
            self.targets = [i % 10 for i in range(self.n)]
            self.transform = transform

        def __len__(self) -> int:
            return self.n

        def __getitem__(self, idx: int):
            img = torch.full((3, 64, 64), float(idx) / 100.0, dtype=torch.float32)
            if self.transform is not None:
                img = self.transform(img)
            return img, self.targets[idx]

    fake = _FakeEuroSAT(root=str(tmp_path), download=False)
    kwargs = dict(
        root=tmp_path,
        train_frac=0.80,
        val_frac=0.10,
        seed=42,
        download=False,
        base_dataset=fake,
    )
    tr = EuroSATDataset(split="train", **kwargs)
    va = EuroSATDataset(split="val", **kwargs)
    te = EuroSATDataset(split="test", **kwargs)
    tr_again = EuroSATDataset(split="train", **kwargs)

    assert len(tr) + len(va) + len(te) == 100
    assert len(tr) == 80 and len(va) == 10 and len(te) == 10

    # Splits must be disjoint and reproducible.
    tr_ids = {round(float(tr[i]["image"][0, 0, 0].item()) * 100) for i in range(len(tr))}
    va_ids = {round(float(va[i]["image"][0, 0, 0].item()) * 100) for i in range(len(va))}
    te_ids = {round(float(te[i]["image"][0, 0, 0].item()) * 100) for i in range(len(te))}
    tr_again_ids = {
        round(float(tr_again[i]["image"][0, 0, 0].item()) * 100)
        for i in range(len(tr_again))
    }
    assert tr_ids.isdisjoint(va_ids)
    assert tr_ids.isdisjoint(te_ids)
    assert va_ids.isdisjoint(te_ids)
    assert tr_ids == tr_again_ids

    sample = tr[0]
    assert set(sample.keys()) == {"image", "label"}
    assert sample["image"].shape == (3, 64, 64)
    assert isinstance(sample["label"], int)


def test_float32_and_float16_ntl_log1p_parity(tmp_path: Path) -> None:
    """Verify float32 raw + float16 physical shards produce matching log1p-scaled NTL."""
    dir_f32 = tmp_path / "shards_f32"
    dir_f16 = tmp_path / "shards_f16"
    splits_f32 = tmp_path / "splits_f32" / "country_splits.json"
    splits_f16 = tmp_path / "splits_f16" / "country_splits.json"

    m32 = build_shards(
        output_dir=dir_f32,
        splits_path=splits_f32,
        img_size=64,
        dtype_str="float32",
        seed=42,
        mock=True,
        mock_n_clusters=120,
        mock_n_countries=10,
    )
    m16 = build_shards(
        output_dir=dir_f16,
        splits_path=splits_f16,
        img_size=64,
        dtype_str="float16",
        seed=42,
        mock=True,
        mock_n_clusters=120,
        mock_n_countries=10,
    )

    ns32 = json.loads((dir_f32 / "norm_stats.json").read_text(encoding="utf-8"))
    ns16 = json.loads((dir_f16 / "norm_stats.json").read_text(encoding="utf-8"))

    # Flags recorded accurately in both norm_stats and manifest.
    assert m32["log1p_channels"] == [NTL_CHANNEL_IDX]
    assert m32["log1p_applied_in_shard"] is False
    assert ns32["log1p_channels"] == [NTL_CHANNEL_IDX]
    assert ns32["log1p_applied_in_shard"] is False

    assert m16["log1p_channels"] == [NTL_CHANNEL_IDX]
    assert m16["log1p_applied_in_shard"] is True
    assert ns16["log1p_channels"] == [NTL_CHANNEL_IDX]
    assert ns16["log1p_applied_in_shard"] is True

    # Raw on-disk float32 shard stays unscaled; float16 shard already has log1p applied.
    raw32_ntl = np.load(dir_f32 / "train_images.npy")[:, NTL_CHANNEL_IDX]
    raw16_ntl = np.load(dir_f16 / "train_images.npy")[:, NTL_CHANNEL_IDX]
    assert float(raw32_ntl.max()) > 50.0
    assert float(raw16_ntl.max()) < 10.0

    # Train-country log1p NTL mean/std match across dtypes (within float16 precision).
    assert ns32["mean"][NTL_CHANNEL_IDX] == pytest.approx(ns16["mean"][NTL_CHANNEL_IDX], abs=1e-2)
    assert ns32["std"][NTL_CHANNEL_IDX] == pytest.approx(ns16["std"][NTL_CHANNEL_IDX], abs=1e-2)

    # Dataset-loaded standardized NTL must match and avoid 21.45-sigma raw spikes.
    ds32 = DHSShardDataset(dir_f32, split="train", in_chans=8, standardize=True)
    ds16 = DHSShardDataset(dir_f16, split="train", in_chans=8, standardize=True)
    ntl32 = torch.stack([ds32[i]["image"][NTL_CHANNEL_IDX] for i in range(len(ds32))])
    ntl16 = torch.stack([ds16[i]["image"][NTL_CHANNEL_IDX] for i in range(len(ds16))])

    assert float(ntl32.abs().max()) < 6.0
    assert float(ntl16.abs().max()) < 6.0
    assert float((ntl32 - ntl16).abs().max()) < 5e-2
    assert float(ntl32.mean()) == pytest.approx(0.0, abs=1e-3)
    assert float(ntl16.mean()) == pytest.approx(0.0, abs=1e-2)
