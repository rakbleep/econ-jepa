"""Phase 4 offline verification tests for baselines, DML, robustness, ablations, and notebook."""

from __future__ import annotations

import ast
import csv
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from PIL import Image

from scripts.prepare_dhs_shards import build_shards, generate_mock_dhs
from scripts.run_ablations import (
    apply_cloud_patches,
    apply_haze_perturbation,
    apply_seasonal_shift,
)
from src.baselines import (
    compute_dark_village_mask,
    extract_band_stats_features,
    extract_viirs_features,
    run_domain_baselines,
)
from src.data.eurosat_dataset import EuroSATDataset
from src.econ.dml_sim import run_dml_benchmark

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_temp_cfg(
    base_name: str,
    dst: Path,
    shard_dir: Path,
    splits_path: Path,
    output_dir: Path,
) -> Path:
    cfg = yaml.safe_load((_REPO_ROOT / "configs" / base_name).read_text(encoding="utf-8"))
    cfg.setdefault("experiment", {})
    cfg["experiment"]["output_dir"] = str(output_dir)
    cfg.setdefault("data", {})
    cfg["data"]["shard_dir"] = str(shard_dir)
    cfg["data"]["splits_path"] = str(splits_path)
    cfg["data"]["norm_stats_path"] = str(shard_dir / "norm_stats.json")
    cfg["data"]["drop_last"] = True
    cfg.setdefault("optim", {})
    cfg["optim"]["epochs"] = 1
    cfg["optim"]["batch_size"] = 8
    if "objective" in cfg and "sigreg_slices" in cfg["objective"]:
        cfg["objective"]["sigreg_slices"] = 64
    dst.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return dst


def test_eurosat_local_zip_fallback(tmp_path: Path) -> None:
    zip_path = tmp_path / "EuroSAT_RGB.zip"
    rng = np.random.default_rng(0)
    with zipfile.ZipFile(zip_path, "w") as zf:
        for cls_idx in range(4):
            cls_name = f"Class{cls_idx}"
            for img_idx in range(10):
                arr = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
                img_file = tmp_path / f"{cls_name}_{img_idx}.jpg"
                Image.fromarray(arr).save(img_file)
                zf.write(img_file, arcname=f"2750/{cls_name}/{img_idx:03d}.jpg")

    extract_root = tmp_path / "eurosat_root"
    tr = EuroSATDataset(
        root=extract_root,
        split="train",
        train_frac=0.70,
        val_frac=0.15,
        seed=42,
        source="local_zip",
        local_zip_path=zip_path,
        download=False,
    )
    va = EuroSATDataset(
        root=extract_root,
        split="val",
        train_frac=0.70,
        val_frac=0.15,
        seed=42,
        source="local_zip",
        local_zip_path=zip_path,
        download=False,
    )
    te = EuroSATDataset(
        root=extract_root,
        split="test",
        train_frac=0.70,
        val_frac=0.15,
        seed=42,
        source="local_zip",
        local_zip_path=zip_path,
        download=False,
    )
    assert len(tr) + len(va) + len(te) == 40
    sample = tr[0]
    assert sample["image"].shape == (3, 64, 64)
    assert sample["image"].dtype == torch.float32
    assert isinstance(sample["label"], int)


def test_baselines_physical_indices_and_dark_village_no_leak(tmp_path: Path) -> None:
    out_dir = tmp_path / "shards"
    splits_path = tmp_path / "splits" / "country_splits.json"
    build_shards(
        output_dir=out_dir,
        splits_path=splits_path,
        img_size=48,
        dtype_str="float32",
        seed=42,
        mock=True,
        mock_n_clusters=120,
        mock_n_countries=10,
    )
    tr_imgs = np.load(out_dir / "train_images.npy")
    te_imgs = np.load(out_dir / "test_images.npy")
    tr_meta = dict(np.load(out_dir / "train_meta.npz", allow_pickle=True))
    te_meta = dict(np.load(out_dir / "test_meta.npz", allow_pickle=True))

    v_tr, v_names = extract_viirs_features(tr_imgs, log1p_applied=False)
    v_te, _ = extract_viirs_features(te_imgs, log1p_applied=False)
    assert v_tr.shape == (tr_imgs.shape[0], 5) and len(v_names) == 5
    assert np.isfinite(v_tr).all() and np.isfinite(v_te).all()

    b_tr, b_names = extract_band_stats_features(tr_imgs, log1p_applied=False)
    assert b_tr.shape == (tr_imgs.shape[0], 54) and len(b_names) == 54
    assert np.isfinite(b_tr).all()

    # Check NDVI / NDBI / NDWI mean & quantile features remain strictly within [-1, 1].
    for idx, name in enumerate(b_names):
        low = name.lower()
        if ("ndvi" in low or "ndbi" in low or "ndwi" in low) and "std" not in low:
            assert float(b_tr[:, idx].min()) >= -1.0 - 1e-5
            assert float(b_tr[:, idx].max()) <= 1.0 + 1e-5

    # Dark Village threshold MUST be strictly invariant to test rural NTL poisoning.
    mask_clean, thr_clean = compute_dark_village_mask(
        v_tr[:, 0], v_te[:, 0], te_meta["urban_rural"], urban_rural_train=tr_meta["urban_rural"]
    )
    v_te_poison = v_te[:, 0].copy()
    v_te_poison[te_meta["urban_rural"] == 0] = 1e6
    _, thr_poison = compute_dark_village_mask(
        v_tr[:, 0], v_te_poison, te_meta["urban_rural"], urban_rural_train=tr_meta["urban_rural"]
    )
    assert thr_poison == thr_clean
    assert mask_clean.shape == (te_imgs.shape[0],)

    res = run_domain_baselines(
        train_images=tr_imgs,
        y_train=tr_meta["wealth"],
        countries_train=tr_meta["country"],
        urban_train=tr_meta["urban_rural"],
        test_images=te_imgs,
        y_test=te_meta["wealth"],
        countries_test=te_meta["country"],
        urban_test=te_meta["urban_rural"],
        log1p_applied=False,
        fracs=(0.25, 1.0),
        seeds=(0, 1),
    )
    assert isinstance(res, dict)
    assert "dark_village_threshold" in res


def test_dml_sim_bias_reduction_and_non_circularity() -> None:
    imgs, meta = generate_mock_dhs(n_clusters=180, n_countries=12, raw_size=32, seed=7)
    # Replace NaNs simply for raw mock input.
    imgs = np.nan_to_num(imgs, nan=0.0, posinf=0.0, neginf=0.0)
    rng = np.random.default_rng(7)
    fake_emb = rng.normal(size=(180, 32)).astype(np.float32)

    out = run_dml_benchmark(
        wealth=meta["wealth"],
        raw_images=imgs,
        countries=meta["country"],
        embeddings_dict={"random_vit": fake_emb},
        theta_0=1.0,
        seeds=(0, 1, 2),
        log1p_applied=False,
        n_splits=4,
    )
    methods = out.get("methods", out)
    naive = methods["naive_ols"]
    band = methods["dml_bandstats"]

    assert abs(naive["bias"]) > 0.3
    assert abs(band["bias"]) < abs(naive["bias"])
    for m_name in ("naive_ols", "dml_viirs", "dml_bandstats", "dml_random_vit"):
        assert m_name in methods
        for k in ("theta_mean", "bias", "rmse", "mean_se", "ci95_coverage"):
            val = methods[m_name][k]
            assert val is not None and np.isfinite(val), f"Bad {m_name}.{k}={val}"


def test_robustness_perturbations() -> None:
    x = torch.randn(6, 8, 32, 32, generator=torch.Generator().manual_seed(0))

    for fn in (apply_haze_perturbation, apply_cloud_patches, apply_seasonal_shift):
        id_out = fn(x, severity=0.0)
        assert torch.equal(id_out, x)

    non_opt = (5, 7)
    opt = (0, 1, 2, 3, 4, 6)

    h1 = apply_haze_perturbation(x, severity=0.25)
    h2 = apply_haze_perturbation(x, severity=0.75)
    assert torch.isfinite(h1).all() and torch.isfinite(h2).all()
    assert torch.equal(h1[:, non_opt], x[:, non_opt])
    assert torch.equal(h2[:, non_opt], x[:, non_opt])
    assert float((h2[:, opt] - x[:, opt]).abs().mean()) > float(
        (h1[:, opt] - x[:, opt]).abs().mean()
    )

    c1 = apply_cloud_patches(x, severity=0.25, seed=9)
    c1_b = apply_cloud_patches(x, severity=0.25, seed=9)
    c2 = apply_cloud_patches(x, severity=0.75, seed=9)
    assert torch.equal(c1, c1_b)
    assert torch.equal(c1[:, non_opt], x[:, non_opt])
    assert float((c2[:, opt] - x[:, opt]).abs().mean()) > float(
        (c1[:, opt] - x[:, opt]).abs().mean()
    )

    s1 = apply_seasonal_shift(x, severity=0.25, seed=5)
    s2 = apply_seasonal_shift(x, severity=0.75, seed=5)
    assert torch.equal(s1[:, non_opt], x[:, non_opt])
    assert float((s2[:, opt] - x[:, opt]).abs().mean()) > float(
        (s1[:, opt] - x[:, opt]).abs().mean()
    )


def test_run_ablations_dry_run_end_to_end(tmp_path: Path) -> None:
    shards_a = tmp_path / "shards_a"
    splits_a = tmp_path / "splits_a" / "country_splits.json"
    build_shards(
        output_dir=shards_a,
        splits_path=splits_a,
        img_size=96,
        dtype_str="float32",
        seed=42,
        mock=True,
        mock_n_clusters=100,
        mock_n_countries=10,
    )

    run_lejepa = tmp_path / "run_lejepa"
    run_mae = tmp_path / "run_mae"
    cfg_lejepa = _write_temp_cfg(
        "lejepa_dhs_t4.yaml", tmp_path / "lejepa.yaml", shards_a, splits_a, run_lejepa
    )
    cfg_mae = _write_temp_cfg("mae_dhs_t4.yaml", tmp_path / "mae.yaml", shards_a, splits_a, run_mae)

    for cfg_p, out_p in ((cfg_lejepa, run_lejepa), (cfg_mae, run_mae)):
        p = subprocess.run(
            [
                sys.executable,
                str(_REPO_ROOT / "scripts" / "train_ssl.py"),
                "--config",
                str(cfg_p),
                "--epochs",
                "1",
                "--batch-size",
                "8",
                "--device",
                "cpu",
                "--output-dir",
                str(out_p),
                "--dry-run",
            ],
            cwd=_REPO_ROOT,
            capture_output=True,
            text=True,
        )
        assert p.returncode == 0, p.stderr

    abl_out = tmp_path / "ablations"
    proc = subprocess.run(
        [
            sys.executable,
            str(_REPO_ROOT / "scripts" / "run_ablations.py"),
            "--config",
            str(cfg_lejepa),
            "--shard-dir",
            str(shards_a),
            "--output-dir",
            str(abl_out),
            "--lejepa-ckpt",
            str(run_lejepa / "last.pt"),
            "--mae-ckpt",
            str(run_mae / "last.pt"),
            "--device",
            "cpu",
            "--batch-size",
            "16",
            "--dry-run",
        ],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    expected_files = (
        "summary.json",
        "main_benchmark.csv",
        "label_efficiency.csv",
        "robustness.csv",
        "dml_benchmark.csv",
    )
    for fname in expected_files:
        fpath = abl_out / fname
        assert fpath.is_file() and fpath.stat().st_size > 0, f"Missing/empty {fname}"

    with (abl_out / "main_benchmark.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    methods = {r["method"] for r in rows}
    assert {"viirs_ridge", "bandstats_ridge", "random_vit", "mae", "lejepa"}.issubset(methods)

    # Mismatched split_hash checkpoint MUST fail loudly.
    shards_b = tmp_path / "shards_b"
    splits_b = tmp_path / "splits_b" / "country_splits.json"
    build_shards(
        output_dir=shards_b,
        splits_path=splits_b,
        img_size=96,
        dtype_str="float32",
        seed=999,
        mock=True,
        mock_n_clusters=100,
        mock_n_countries=10,
    )
    bad = subprocess.run(
        [
            sys.executable,
            str(_REPO_ROOT / "scripts" / "run_ablations.py"),
            "--config",
            str(cfg_lejepa),
            "--shard-dir",
            str(shards_b),
            "--output-dir",
            str(tmp_path / "ablations_bad"),
            "--lejepa-ckpt",
            str(run_lejepa / "last.pt"),
            "--device",
            "cpu",
            "--dry-run",
        ],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert bad.returncode != 0
    assert "split_hash" in (bad.stdout + bad.stderr).lower()


def test_colab_notebook_valid_json_and_ast() -> None:
    nb_path = _REPO_ROOT / "notebooks" / "colab_t4_runner.ipynb"
    if not nb_path.is_file():
        pytest.fail(f"Missing notebook: {nb_path}")
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb.get("nbformat") == 4
    cells = nb.get("cells", [])
    assert len(cells) >= 4

    all_text = "\n".join("".join(c.get("source", [])) for c in cells)
    for token in (
        "EuroSAT",
        "prepare_dhs_shards",
        "train_ssl",
        "run_ablations",
        "sync-dir",
        "resume",
        "fp32",
    ):
        assert token in all_text, f"Notebook missing expected reference: {token}"

    for idx, cell in enumerate(cells):
        if cell.get("cell_type") != "code":
            continue
        lines = cell.get("source", [])
        clean_lines: list[str] = []
        in_magic_cont = False
        for ln in lines:
            stripped = ln.lstrip()
            if in_magic_cont:
                in_magic_cont = ln.rstrip("\r\n").rstrip().endswith("\\")
                continue
            if stripped.startswith(("!", "%")):
                in_magic_cont = ln.rstrip("\r\n").rstrip().endswith("\\")
                continue
            clean_lines.append(ln)
        code = "".join(clean_lines)
        if code.strip():
            ast.parse(code, filename=f"colab_t4_runner.ipynb#cell{idx}")
