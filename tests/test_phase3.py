"""Phase 3 verification tests for train_ssl, probes, eval_probes, and #55 nit fixes."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from scripts.prepare_dhs_shards import build_shards
from src.diagnostics.collapse import compute_collapse_metrics
from src.diagnostics.probes import (
    fit_dhs_ridge_cv,
    fit_eurosat_logreg_cv,
    run_label_efficiency_probe,
    within_country_r2,
)
from src.models.lejepa import SIGReg
from src.models.mae import MAE
from src.models.vit_tiny import ViTTiny

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_temp_dhs_config(
    base_cfg_name: str,
    dst: Path,
    shard_dir: Path,
    splits_path: Path,
    output_dir: Path,
    *,
    lambda_sigreg: float | None = None,
) -> Path:
    cfg = yaml.safe_load((_REPO_ROOT / "configs" / base_cfg_name).read_text(encoding="utf-8"))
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
    # Keep dry-run fast on CPU/CI.
    if "objective" in cfg and isinstance(cfg["objective"], dict):
        if "sigreg_slices" in cfg["objective"]:
            cfg["objective"]["sigreg_slices"] = 64
        if lambda_sigreg is not None:
            cfg["objective"]["lambda_sigreg"] = float(lambda_sigreg)
    dst.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return dst


def _pooled_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0


def test_within_country_r2_math() -> None:
    rng = np.random.default_rng(42)
    countries = np.repeat(["C0", "C1", "C2", "C3"], 25)
    country_means = np.repeat(np.array([-3.0, -1.0, 1.0, 3.0]), 25)
    within_signal = rng.normal(0.0, 0.4, size=100)
    y_true = country_means + within_signal

    # Predicting only country means inflates pooled R^2 but yields ~0 within-country R^2.
    assert _pooled_r2(y_true, country_means) > 0.8
    assert within_country_r2(y_true, country_means, countries) == pytest.approx(0.0, abs=1e-6)

    # Predicting true signal accurately yields >0.9 on both metrics.
    y_good = y_true + rng.normal(0.0, 0.05, size=100)
    assert _pooled_r2(y_true, y_good) > 0.9
    assert within_country_r2(y_true, y_good, countries) > 0.9

    # Singleton country must not crash or yield NaN.
    countries_s = np.concatenate([countries, np.array(["SINGLETON"])])
    y_true_s = np.concatenate([y_true, np.array([10.0])])
    y_pred_s = np.concatenate([country_means, np.array([0.0])])
    wc_s = within_country_r2(y_true_s, y_pred_s, countries_s)
    assert np.isfinite(wc_s)
    assert wc_s == pytest.approx(0.0, abs=1e-6)


def test_dhs_ridge_probe_group_kfold_and_no_leakage() -> None:
    rng = np.random.default_rng(0)
    n_train, n_test, d = 60, 30, 192  # p > n regime
    X_train = rng.normal(size=(n_train, d)).astype(np.float32)
    X_test = rng.normal(size=(n_test, d)).astype(np.float32)
    w_true = rng.normal(size=(d,)).astype(np.float32) / np.sqrt(d)

    countries_train = np.repeat([f"TR{i}" for i in range(6)], 10)
    countries_test = np.repeat([f"TE{i}" for i in range(3)], 10)
    urban_test = (rng.random(n_test) < 0.4).astype(np.int64)

    y_train = (X_train @ w_true + rng.normal(0.0, 0.3, size=n_train)).astype(np.float32)
    y_test = (X_test @ w_true + rng.normal(0.0, 0.3, size=n_test)).astype(np.float32)

    res_clean = fit_dhs_ridge_cv(
        X_train,
        y_train,
        countries_train,
        X_test,
        y_test,
        countries_test,
        urban_rural_test=urban_test,
    )
    assert res_clean["best_alpha"] > 0.0
    for key in (
        "cv_r2",
        "pooled_r2",
        "within_country_r2",
        "spearman_rho",
        "rmse",
        "urban_r2",
        "rural_r2",
    ):
        assert key in res_clean
        assert np.isfinite(res_clean[key]), f"Non-finite metric {key}={res_clean[key]}"
    assert res_clean["n_train"] == n_train
    assert res_clean["n_test"] == n_test

    # Poisoning X_test with absurd offsets must NOT affect train CV or selected alpha.
    X_test_poison = X_test + 1e5
    res_poison = fit_dhs_ridge_cv(
        X_train,
        y_train,
        countries_train,
        X_test_poison,
        y_test,
        countries_test,
        urban_rural_test=urban_test,
    )
    assert res_poison["best_alpha"] == res_clean["best_alpha"]
    assert res_poison["cv_r2"] == pytest.approx(res_clean["cv_r2"], abs=1e-12)


def test_eurosat_logreg_probe() -> None:
    rng = np.random.default_rng(123)
    n_classes, d = 10, 32
    centers = rng.normal(0.0, 5.0, size=(n_classes, d))

    def _sample(per_class: int) -> tuple[np.ndarray, np.ndarray]:
        xs, ys = [], []
        for c in range(n_classes):
            xs.append(centers[c] + rng.normal(0.0, 0.5, size=(per_class, d)))
            ys.append(np.full(per_class, c, dtype=np.int64))
        return np.vstack(xs).astype(np.float32), np.concatenate(ys)

    X_tr, y_tr = _sample(20)
    X_te, y_te = _sample(10)

    res = fit_eurosat_logreg_cv(X_tr, y_tr, X_te, y_te, seed=42)
    assert res["accuracy"] > 0.95
    assert res["macro_f1"] > 0.95
    assert res["n_train"] == 200 and res["n_test"] == 100

    summary = run_label_efficiency_probe(
        task="eurosat",
        X_train=X_tr,
        y_train=y_tr,
        X_test=X_te,
        y_test=y_te,
        fracs=(0.10, 1.0),
        seeds=(0, 1),
    )
    assert summary["task"] == "eurosat"
    assert "fracs" in summary
    for fk in ("0.1", "1"):
        assert fk in summary["fracs"]
        entry = summary["fracs"][fk]
        assert "mean" in entry and "std" in entry and "per_seed" in entry
        assert len(entry["per_seed"]) == 2
        assert np.isfinite(entry["mean"]["accuracy"])
        assert np.isfinite(entry["mean"]["macro_f1"])


def test_train_ssl_and_eval_probes_end_to_end(tmp_path: Path) -> None:
    shard_dir = tmp_path / "shards"
    splits_path = tmp_path / "splits" / "country_splits.json"
    manifest = build_shards(
        output_dir=shard_dir,
        splits_path=splits_path,
        img_size=96,
        dtype_str="float32",
        seed=42,
        mock=True,
        mock_n_clusters=100,
        mock_n_countries=10,
    )

    runs_to_check = [
        ("lejepa", "lejepa_dhs_t4.yaml", 0.05),
        ("naive", "lejepa_dhs_t4.yaml", 0.0),
        ("mae", "mae_dhs_t4.yaml", None),
    ]
    saved_ckpts: dict[str, tuple[Path, Path]] = {}

    for label, cfg_name, lam in runs_to_check:
        run_dir = tmp_path / f"run_{label}"
        cfg_path = _write_temp_dhs_config(
            cfg_name,
            tmp_path / f"{label}.yaml",
            shard_dir,
            splits_path,
            run_dir,
            lambda_sigreg=lam,
        )
        cmd = [
            sys.executable,
            str(_REPO_ROOT / "scripts" / "train_ssl.py"),
            "--config",
            str(cfg_path),
            "--epochs",
            "1",
            "--batch-size",
            "8",
            "--device",
            "cpu",
            "--output-dir",
            str(run_dir),
            "--dry-run",
        ]
        if lam is not None:
            cmd.extend(["--lambda-sigreg", str(lam)])
        proc = subprocess.run(cmd, cwd=_REPO_ROOT, capture_output=True, text=True)
        assert proc.returncode == 0, (
            f"{label} failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )

        ckpt_path = run_dir / "last.pt"
        metrics_path = run_dir / "metrics.jsonl"
        assert ckpt_path.is_file(), f"Missing last.pt for {label}"
        assert metrics_path.is_file(), f"Missing metrics.jsonl for {label}"

        rows = [
            json.loads(line)
            for line in metrics_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert len(rows) >= 2
        header = rows[0]
        assert header.get("split_hash") == manifest["split_hash"]
        metric_rows = [r for r in rows if r.get("type") == "metrics"]
        assert len(metric_rows) >= 1
        assert any("effective_rank" in k for r in metric_rows for k in r)
        for r in metric_rows:
            for k, v in r.items():
                if isinstance(v, (int, float)) and k != "timestamp":
                    assert np.isfinite(v), f"Non-finite {k}={v} in {label}"

        # Resume check on LeJEPA.
        if label == "lejepa":
            resume_cmd = [
                sys.executable,
                str(_REPO_ROOT / "scripts" / "train_ssl.py"),
                "--config",
                str(cfg_path),
                "--epochs",
                "2",
                "--batch-size",
                "8",
                "--device",
                "cpu",
                "--output-dir",
                str(run_dir),
                "--resume",
                str(ckpt_path),
                "--dry-run",
            ]
            rproc = subprocess.run(resume_cmd, cwd=_REPO_ROOT, capture_output=True, text=True)
            assert rproc.returncode == 0, (
                f"resume failed:\nSTDOUT:\n{rproc.stdout}\nSTDERR:\n{rproc.stderr}"
            )

        saved_ckpts[label] = (cfg_path, ckpt_path)

    # Evaluate both checkpoint and random-init via scripts/eval_probes.py CLI.
    lejepa_cfg, lejepa_ckpt = saved_ckpts["lejepa"]
    ckpt_json = tmp_path / "eval_ckpt.json"
    rand_json = tmp_path / "eval_rand.json"

    for extra_args, out_json in (
        (["--checkpoint", str(lejepa_ckpt)], ckpt_json),
        (["--random-init"], rand_json),
    ):
        eval_cmd = [
            sys.executable,
            str(_REPO_ROOT / "scripts" / "eval_probes.py"),
            "--config",
            str(lejepa_cfg),
            "--shard-dir",
            str(shard_dir),
            "--device",
            "cpu",
            "--batch-size",
            "16",
            "--fracs",
            "0.5,1.0",
            "--n-seeds",
            "1",
            "--dry-run",
            "--output-json",
            str(out_json),
            *extra_args,
        ]
        eproc = subprocess.run(eval_cmd, cwd=_REPO_ROOT, capture_output=True, text=True)
        assert eproc.returncode == 0, (
            f"eval_probes {extra_args} failed:\nSTDOUT:\n{eproc.stdout}\nSTDERR:\n{eproc.stderr}"
        )
        assert out_json.is_file()
        report = json.loads(out_json.read_text(encoding="utf-8"))
        assert isinstance(report, dict) and len(report) > 0


def test_phase2_nits_fixed() -> None:
    enc = ViTTiny(
        in_chans=8,
        patch_size=8,
        embed_dim=192,
        depth=6,
        num_heads=4,
        mlp_hidden_dim=512,
        num_registers=4,
        rope_base=5000.0,
        qk_norm=False,
    )
    assert enc.rope_base == 5000.0
    assert enc.qk_norm is False

    mae = MAE(enc, mask_ratio=0.75, decoder_dim=96, decoder_depth=2, decoder_num_heads=4)
    dup_mask = torch.zeros((2, 108), dtype=torch.long)  # duplicate index 0
    with pytest.raises(ValueError):
        mae(torch.randn(2, 8, 96, 96), mask_indices=dup_mask)

    sigreg = SIGReg(num_slices=64)
    z = torch.randn(32, 192, generator=torch.Generator().manual_seed(3))
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        val = sigreg(z, generator=torch.Generator().manual_seed(4))
    assert val.dtype == torch.float32
    assert torch.isfinite(val).item()


def test_eval_probes_rejects_split_hash_mismatch(tmp_path: Path) -> None:
    """Evaluating a checkpoint against shards from a different country split must fail."""
    shards_a = tmp_path / "shards_seed42"
    splits_a = tmp_path / "splits_seed42" / "country_splits.json"
    shards_b = tmp_path / "shards_seed999"
    splits_b = tmp_path / "splits_seed999" / "country_splits.json"

    m_a = build_shards(
        output_dir=shards_a,
        splits_path=splits_a,
        img_size=96,
        dtype_str="float32",
        seed=42,
        mock=True,
        mock_n_clusters=80,
        mock_n_countries=10,
    )
    m_b = build_shards(
        output_dir=shards_b,
        splits_path=splits_b,
        img_size=96,
        dtype_str="float32",
        seed=999,
        mock=True,
        mock_n_clusters=80,
        mock_n_countries=10,
    )
    assert m_a["split_hash"] != m_b["split_hash"]

    run_dir = tmp_path / "run_a"
    cfg_path = _write_temp_dhs_config(
        "lejepa_dhs_t4.yaml",
        tmp_path / "cfg_a.yaml",
        shards_a,
        splits_a,
        run_dir,
        lambda_sigreg=0.05,
    )
    train_proc = subprocess.run(
        [
            sys.executable,
            str(_REPO_ROOT / "scripts" / "train_ssl.py"),
            "--config",
            str(cfg_path),
            "--epochs",
            "1",
            "--batch-size",
            "8",
            "--device",
            "cpu",
            "--output-dir",
            str(run_dir),
            "--dry-run",
        ],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert train_proc.returncode == 0, train_proc.stderr

    eval_proc = subprocess.run(
        [
            sys.executable,
            str(_REPO_ROOT / "scripts" / "eval_probes.py"),
            "--config",
            str(cfg_path),
            "--checkpoint",
            str(run_dir / "last.pt"),
            "--shard-dir",
            str(shards_b),
            "--device",
            "cpu",
            "--batch-size",
            "16",
            "--fracs",
            "1.0",
            "--n-seeds",
            "1",
            "--dry-run",
        ],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert eval_proc.returncode != 0, "eval_probes.py silently accepted mismatched split_hash!"
    combined = (eval_proc.stdout + "\n" + eval_proc.stderr).lower()
    assert "split_hash" in combined or "mismatch" in combined


def test_reg_to_patch_norm_ratio_uses_per_token_norm() -> None:
    """Verify reg_to_patch_norm_ratio uses mean per-token patch L2 norm, not pooled norm."""
    b, d = 8, 32
    u = torch.zeros(d, dtype=torch.float32)
    u[0] = 2.0  # ||u||_2 = 2.0

    # Opposing +u / -u tokens: mean(||tok||_2) == 2.0, while ||mean(tok)||_2 == 0.0.
    patch_tokens = torch.stack([u, -u], dim=0).unsqueeze(0).expand(b, 2, d).clone()
    pooled = patch_tokens.mean(dim=1)  # all zeros!
    assert float(pooled.norm(dim=-1).max().item()) == 0.0

    reg_vec = torch.zeros(d, dtype=torch.float32)
    reg_vec[1] = 6.0  # ||reg||_2 = 6.0
    register_tokens = reg_vec.view(1, 1, d).expand(b, 4, d).clone()

    metrics = compute_collapse_metrics(
        pooled,
        register_tokens=register_tokens,
        patch_tokens=patch_tokens,
        compute_svd=False,
    )
    assert metrics["reg_to_patch_norm_ratio"] == pytest.approx(3.0, abs=1e-4)


def test_naive_jepa_collapses_vs_lejepa() -> None:
    """Verify lambda_sigreg=0 collapses to a constant point vs lambda_sigreg=0.05.

    NOTE: Centered SVD effective_rank alone is scale-invariant and stays high on
    tiny isotropic residuals around a collapsed constant mean! Monitoring
    std_mean + cos_sim_rand + SIGReg together catches uniform collapse reliably.
    """
    from src.models.lejepa import LeJEPA

    gen_data = torch.Generator().manual_seed(7)
    base_imgs = torch.randn(32, 3, 32, 32, generator=gen_data)
    g1 = base_imgs + 0.1 * torch.randn(32, 3, 32, 32, generator=gen_data)
    g2 = base_imgs + 0.1 * torch.randn(32, 3, 32, 32, generator=gen_data)
    locals_v = [
        torch.nn.functional.interpolate(
            base_imgs + 0.1 * torch.randn(32, 3, 32, 32, generator=gen_data),
            size=(16, 16),
            mode="bilinear",
            align_corners=False,
        )
        for _ in range(4)
    ]
    views = {"globals": [g1, g2], "locals": locals_v}

    def _run_short(lam: float) -> tuple[dict, float, float]:
        torch.manual_seed(0)
        enc = ViTTiny(
            in_chans=3,
            patch_size=8,
            embed_dim=64,
            depth=2,
            num_heads=4,
            mlp_hidden_dim=128,
            num_registers=4,
        )
        model = LeJEPA(enc, lambda_sigreg=lam, proj_dim=64, proj_hidden_dim=128, num_slices=128)
        opt = torch.optim.AdamW(model.param_groups(0.05), lr=3e-3)
        last_sig = 0.0
        erank_mid = 0.0
        last_z = None
        for step in range(1, 51):
            opt.zero_grad(set_to_none=True)
            out = model(views)
            out["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            last_sig = float(out["sigreg_loss"].detach().item())
            last_z = out["z_global"].detach()
            if step == 10:
                erank_mid = float(compute_collapse_metrics(last_z)["effective_rank"])
        assert last_z is not None
        metrics = compute_collapse_metrics(last_z)
        return metrics, last_sig, erank_mid

    m_naive, sig_naive, _ = _run_short(0.0)
    m_lejepa, sig_lejepa, erank_lejepa_10 = _run_short(0.05)

    # Naive JEPA collapses: tiny std, near-1 cosine sim, SIGReg pinned at ~0.402 * B.
    assert m_naive["std_mean"] < 0.025
    assert m_naive["cos_sim_rand"] > 0.90
    assert m_naive["is_collapsed"] is True
    assert sig_naive > 10.0

    # LeJEPA stays healthy: unit-scale std, near-0 cosine sim, SIGReg -> ~1.05 null, eRank rising.
    assert m_lejepa["std_mean"] > 0.70
    assert m_lejepa["cos_sim_rand"] < 0.10
    assert m_lejepa["is_collapsed"] is False
    assert sig_lejepa < 2.5
    assert m_lejepa["effective_rank"] > erank_lejepa_10
