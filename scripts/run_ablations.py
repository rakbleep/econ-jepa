"""Unified Econ-JEPA ablation & benchmark runner.

Produces JSON + CSV tables for all four evaluation axes:
  (a) main_benchmark.csv   — zero-shot held-out country benchmark at frac=1.0
  (b) label_efficiency.csv — 1% / 5% / 10% / 100% x N seeds (mean & std)
  (c) robustness.csv       — haze, cloud-patch, and seasonal-shift stress tests
  (d) dml_benchmark.csv    — semi-synthetic known-theta_0 DML benchmark

Perturbation convention:
  Cloud/haze/seasonal perturbations are applied in *standardized* float32
  feature space (after log1p + train-country z-scoring) using bounded bright
  veil/cloud levels (e.g. +2.5 sigma), so behavior is consistent across both
  raw ``float32`` shards and physically scaled ``float16`` shards.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.baselines import (  # noqa: E402
    compute_dark_village_mask,
    extract_band_stats_features,
    extract_viirs_features,
    fit_tabular_baseline,
)
from src.data.dhs_dataset import DHSShardDataset  # noqa: E402
from src.data.transforms import SatelliteEvalTransform  # noqa: E402
from src.diagnostics.probes import _stratified_subsample, extract_features  # noqa: E402
from src.econ.dml_sim import run_dml_benchmark  # noqa: E402
from src.models.vit_tiny import ViTTiny  # noqa: E402
from src.utils.device import DeviceConfig, get_device_config  # noqa: E402
from src.utils.seed import seed_everything  # noqa: E402

OPTICAL_CHANS: tuple[int, ...] = (0, 1, 2, 3, 4, 6)


def _apply_optical_check(images: torch.Tensor) -> tuple[torch.Tensor, bool]:
    if images.ndim == 3:
        return images.unsqueeze(0), True
    if images.ndim == 4:
        return images, False
    raise ValueError(f"Expected 3D (C,H,W) or 4D (N,C,H,W) tensor, got {tuple(images.shape)}.")


def apply_haze_perturbation(
    images: torch.Tensor,
    severity: float,
    optical_chans: tuple[int, ...] = OPTICAL_CHANS,
    haze_level: float = 2.5,
) -> torch.Tensor:
    """Blend optical channels toward a bright atmospheric haze veil.

    Operates on standardized float32 tensors so ``severity`` maps identically
    for both ``float32`` raw shards and physically scaled ``float16`` shards.
    Leaves non-optical channels (e.g. thermal band 5, NTL band 7) untouched.
    ``severity == 0.0`` returns an exact copy.
    """
    s = float(max(0.0, min(1.0, severity)))
    out = images.clone().to(dtype=torch.float32)
    if s == 0.0:
        return images.clone()
    batch, was_3d = _apply_optical_check(out)
    c_total = batch.shape[1]
    valid_chans = [c for c in optical_chans if 0 <= c < c_total]
    if valid_chans:
        batch[:, valid_chans] = (1.0 - s) * batch[:, valid_chans] + s * float(haze_level)
    return batch.squeeze(0) if was_3d else batch


def apply_cloud_patches(
    images: torch.Tensor,
    severity: float,
    seed: int = 42,
    optical_chans: tuple[int, ...] = OPTICAL_CHANS,
    cloud_value: float = 2.5,
) -> torch.Tensor:
    """Mask random rectangular patches on optical channels with opaque bright clouds.

    Approximately ``severity`` fraction of tile area is covered per sample using
    1-3 deterministic rectangular patches. Leaves non-optical channels untouched.
    ``severity == 0.0`` returns an exact copy.
    """
    s = float(max(0.0, min(1.0, severity)))
    if s == 0.0:
        return images.clone()
    out = images.clone().to(dtype=torch.float32)
    batch, was_3d = _apply_optical_check(out)
    n, c_total, h, w = batch.shape
    valid_chans = [c for c in optical_chans if 0 <= c < c_total]
    if not valid_chans:
        return batch.squeeze(0) if was_3d else batch

    rng = np.random.default_rng(seed)
    target_total = max(1.0, s * float(h * w))
    n_patches = 1 if s <= 0.30 else (2 if s <= 0.60 else 3)

    for i in range(n):
        if s >= 0.999:
            batch[i, valid_chans] = float(cloud_value)
            continue
        remaining = target_total
        for p_idx in range(n_patches):
            if remaining <= 0:
                break
            frac = remaining / float(n_patches - p_idx)
            aspect = float(rng.uniform(0.6, 1.6))
            ph = int(np.clip(round(math.sqrt(frac / aspect)), 1, h))
            pw = int(np.clip(round(math.sqrt(frac * aspect)), 1, w))
            y0 = int(rng.integers(0, h - ph + 1)) if h > ph else 0
            x0 = int(rng.integers(0, w - pw + 1)) if w > pw else 0
            batch[i, valid_chans, y0 : y0 + ph, x0 : x0 + pw] = float(cloud_value)
            remaining -= float(ph * pw)

    return batch.squeeze(0) if was_3d else batch


def apply_seasonal_shift(
    images: torch.Tensor,
    severity: float,
    seed: int = 42,
    optical_chans: tuple[int, ...] = OPTICAL_CHANS,
) -> torch.Tensor:
    """Apply deterministic gain + offset shifts on optical bands (phenology/sun angle).

    Leaves non-optical channels (thermal, NTL) untouched. ``severity == 0.0``
    returns an exact copy.
    """
    s = float(max(0.0, severity))
    if s == 0.0:
        return images.clone()
    out = images.clone().to(dtype=torch.float32)
    batch, was_3d = _apply_optical_check(out)
    n, c_total, _, _ = batch.shape
    valid_chans = [c for c in optical_chans if 0 <= c < c_total]
    if not valid_chans:
        return batch.squeeze(0) if was_3d else batch

    rng = np.random.default_rng(seed)
    gains = 1.0 + s * rng.normal(0.0, 0.35, size=(n, len(valid_chans), 1, 1))
    shifts = s * rng.uniform(-0.5, 0.5, size=(n, len(valid_chans), 1, 1))
    gains_t = torch.from_numpy(gains.astype(np.float32))
    shifts_t = torch.from_numpy(shifts.astype(np.float32))
    batch[:, valid_chans] = batch[:, valid_chans] * gains_t + shifts_t
    return batch.squeeze(0) if was_3d else batch


def _resolve_shard_split_hash(shard_dir: Path) -> tuple[str | None, bool]:
    """Read expected ``split_hash`` and ``log1p_applied_in_shard`` from shard_dir."""
    split_hash: str | None = None
    log1p_applied = False

    manifest_path = shard_dir / "manifest.json"
    norm_stats_path = shard_dir / "norm_stats.json"
    splits_path = shard_dir / "country_splits.json"

    if manifest_path.is_file():
        m = json.loads(manifest_path.read_text(encoding="utf-8"))
        split_hash = m.get("split_hash")
        log1p_applied = bool(m.get("log1p_applied_in_shard", False))
    if norm_stats_path.is_file():
        ns = json.loads(norm_stats_path.read_text(encoding="utf-8"))
        if split_hash is None:
            split_hash = ns.get("split_hash")
        if "log1p_applied_in_shard" in ns:
            log1p_applied = bool(ns["log1p_applied_in_shard"])
    if split_hash is None and splits_path.is_file():
        sp = json.loads(splits_path.read_text(encoding="utf-8"))
        split_hash = sp.get("split_hash")

    return split_hash, log1p_applied


def _load_encoder_from_ckpt(
    cfg: dict[str, Any],
    ckpt_path: Path,
    expected_split_hash: str | None,
    device_cfg: DeviceConfig,
) -> ViTTiny:
    """Instantiate ViTTiny, enforce strict split_hash parity, and load encoder weights."""
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ckpt_hash = ckpt.get("split_hash")
    if expected_split_hash is not None:
        if ckpt_hash is None or ckpt_hash != expected_split_hash:
            raise ValueError(
                f"split_hash mismatch for checkpoint {ckpt_path}: "
                f"ckpt={ckpt_hash!r} != shard_dir={expected_split_hash!r}"
            )

    encoder = ViTTiny.from_config(cfg)
    if "encoder_state" in ckpt:
        encoder.load_state_dict(ckpt["encoder_state"], strict=True)
    elif "model_state" in ckpt:
        ms = ckpt["model_state"]
        enc_state = {
            k.removeprefix("encoder."): v for k, v in ms.items() if k.startswith("encoder.")
        }
        if not enc_state:
            raise KeyError(f"Checkpoint {ckpt_path} has neither 'encoder_state' nor encoder keys.")
        encoder.load_state_dict(enc_state, strict=True)
    else:
        raise KeyError(f"Checkpoint {ckpt_path} missing 'encoder_state' / 'model_state'.")

    encoder.to(device_cfg.device)
    encoder.eval()
    return encoder


def _extract_tensor_features(
    encoder: ViTTiny,
    images: torch.Tensor,
    device_cfg: DeviceConfig,
    batch_size: int = 256,
) -> np.ndarray:
    """Extract frozen mean-pooled patch features from an in-memory ``(N, C, H, W)`` tensor."""
    encoder.eval()
    feats: list[np.ndarray] = []
    n = images.shape[0]
    with torch.no_grad():
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            xb = images[start:end].to(device_cfg.device, non_blocking=device_cfg.pin_memory)
            out = encoder(xb)
            feats.append(out.detach().to("cpu", dtype=torch.float32).numpy())
    return np.concatenate(feats, axis=0)


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            clean_row: dict[str, Any] = {}
            for k in fieldnames:
                v = r.get(k)
                if isinstance(v, float) and math.isnan(v):
                    clean_row[k] = ""
                elif v is None:
                    clean_row[k] = ""
                else:
                    clean_row[k] = v
            writer.writerow(clean_row)


def _aggregate_seed_metrics(
    per_seed: list[dict[str, Any]],
    metric_keys: tuple[str, ...],
) -> tuple[dict[str, float | None], dict[str, float | None]]:
    means: dict[str, float | None] = {}
    stds: dict[str, float | None] = {}
    for k in metric_keys:
        vals = [
            float(r[k])
            for r in per_seed
            if r.get(k) is not None and math.isfinite(float(r[k]))
        ]
        if vals:
            means[k] = float(np.mean(vals))
            stds[k] = float(np.std(vals))
        else:
            means[k] = None
            stds[k] = None
    return means, stds


def _load_standardized_tensors(ds: DHSShardDataset) -> torch.Tensor:
    return torch.stack([ds[i]["image"] for i in range(len(ds))], dim=0)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Econ-JEPA ablation & benchmark suite.")
    parser.add_argument("--config", type=Path, default=Path("configs/lejepa_dhs_t4.yaml"))
    parser.add_argument("--shard-dir", type=Path, default=Path("data/shards"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/ablations"))
    parser.add_argument("--lejepa-ckpt", type=Path, default=None)
    parser.add_argument("--mae-ckpt", type=Path, default=None)
    parser.add_argument("--naive-ckpt", type=Path, default=None)
    parser.add_argument("--include-random-vit", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--fracs", type=str, default="0.01,0.05,0.10,1.0")
    parser.add_argument("--n-seeds", type=int, default=5)
    parser.add_argument("--dml-seeds", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-dml", action="store_true")
    parser.add_argument("--skip-robustness", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    device_cfg = get_device_config(args.device)
    seed_everything(args.seed)

    shard_dir = args.shard_dir
    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    expected_split_hash, log1p_applied = _resolve_shard_split_hash(shard_dir)
    img_size = int(cfg.get("data", {}).get("img_size", 96))
    in_chans = int(cfg.get("data", {}).get("in_chans", 8))

    if args.dry_run:
        fracs = [0.25, 1.0]
        seeds = [0, 1]
        dml_seeds = [0, 1]
        severities = [0.0, 0.5]
    else:
        fracs = [float(f.strip()) for f in args.fracs.split(",") if f.strip()]
        seeds = list(range(args.n_seeds))
        dml_seeds = list(range(args.dml_seeds))
        severities = [0.0, 0.25, 0.50, 0.75]

    # Ensure 1.0 is present for the main benchmark table.
    if 1.0 not in fracs:
        fracs_with_full = sorted(set(fracs) | {1.0})
    else:
        fracs_with_full = fracs

    # 1. Load raw unstandardized tiles (for physical spectral indices, Dark Village, and DML).
    raw_train_imgs = np.asarray(np.load(shard_dir / "train_images.npy"), dtype=np.float32)
    raw_test_imgs = np.asarray(np.load(shard_dir / "test_images.npy"), dtype=np.float32)
    train_meta = dict(np.load(shard_dir / "train_meta.npz", allow_pickle=True))
    test_meta = dict(np.load(shard_dir / "test_meta.npz", allow_pickle=True))

    y_train = np.asarray(train_meta["wealth"], dtype=np.float32)
    y_test = np.asarray(test_meta["wealth"], dtype=np.float32)
    c_train = np.asarray([str(c) for c in train_meta["country"]], dtype=object)
    c_test = np.asarray([str(c) for c in test_meta["country"]], dtype=object)
    u_train = np.asarray(train_meta["urban_rural"], dtype=np.int64)
    u_test = np.asarray(test_meta["urban_rural"], dtype=np.int64)

    # 2. Extract physical-space tabular baselines & leak-free Dark Village mask.
    x_viirs_tr, _ = extract_viirs_features(raw_train_imgs, log1p_applied=log1p_applied)
    x_viirs_te, _ = extract_viirs_features(raw_test_imgs, log1p_applied=log1p_applied)
    x_band_tr, _ = extract_band_stats_features(raw_train_imgs, log1p_applied=log1p_applied)
    x_band_te, _ = extract_band_stats_features(raw_test_imgs, log1p_applied=log1p_applied)

    # NTL mean is feature index 0 in extract_viirs_features.
    dark_mask_te, dark_thresh = compute_dark_village_mask(
        ntl_mean_train=x_viirs_tr[:, 0],
        ntl_mean_test=x_viirs_te[:, 0],
        urban_rural_test=u_test,
        urban_rural_train=u_train,
    )

    # 3. Extract standardized eval datasets & frozen encoder representations.
    norm_stats_path = shard_dir / "norm_stats.json"
    eval_tf = SatelliteEvalTransform(img_size=img_size)
    ds_train = DHSShardDataset(
        shard_dir=shard_dir,
        split="train",
        norm_stats_path=norm_stats_path if norm_stats_path.is_file() else None,
        in_chans=in_chans,
        transform=eval_tf,
        standardize=True,
    )
    ds_test = DHSShardDataset(
        shard_dir=shard_dir,
        split="test",
        norm_stats_path=norm_stats_path if norm_stats_path.is_file() else None,
        in_chans=in_chans,
        transform=eval_tf,
        standardize=True,
    )
    loader_kw = device_cfg.dataloader_kwargs()
    dl_train = DataLoader(ds_train, batch_size=args.batch_size, shuffle=False, **loader_kw)
    dl_test = DataLoader(ds_test, batch_size=args.batch_size, shuffle=False, **loader_kw)

    encoders: dict[str, ViTTiny] = {}
    if args.include_random_vit:
        seed_everything(args.seed)
        rand_enc = ViTTiny.from_config(cfg).to(device_cfg.device)
        rand_enc.eval()
        encoders["random_vit"] = rand_enc
    if args.mae_ckpt is not None:
        encoders["mae"] = _load_encoder_from_ckpt(
            cfg, args.mae_ckpt, expected_split_hash, device_cfg
        )
    if args.naive_ckpt is not None:
        encoders["naive_jepa"] = _load_encoder_from_ckpt(
            cfg, args.naive_ckpt, expected_split_hash, device_cfg
        )
    if args.lejepa_ckpt is not None:
        encoders["lejepa"] = _load_encoder_from_ckpt(
            cfg, args.lejepa_ckpt, expected_split_hash, device_cfg
        )

    encoder_feats_tr: dict[str, np.ndarray] = {}
    encoder_feats_te: dict[str, np.ndarray] = {}
    for name, enc in encoders.items():
        encoder_feats_tr[name] = extract_features(enc, dl_train, device_cfg)["features"]
        encoder_feats_te[name] = extract_features(enc, dl_test, device_cfg)["features"]

    # Unified list of (method_name, X_train, X_test, model_kind) using IDENTICAL subsampling.
    methods: list[tuple[str, np.ndarray, np.ndarray, str]] = [
        ("viirs_ridge", x_viirs_tr, x_viirs_te, "ridge"),
        ("viirs_hgbr", x_viirs_tr, x_viirs_te, "hgbr"),
        ("bandstats_ridge", x_band_tr, x_band_te, "ridge"),
        ("bandstats_hgbr", x_band_tr, x_band_te, "hgbr"),
    ]
    for name in encoders:
        methods.append((name, encoder_feats_tr[name], encoder_feats_te[name], "ridge"))

    # Precompute identical stratified (country, urban_rural) indices per (frac, seed).
    strata = [f"{str(c)}__{int(u)}" for c, u in zip(c_train, u_train)]
    subsample_map: dict[tuple[float, int], np.ndarray] = {}
    for frac in fracs_with_full:
        for s in seeds:
            subsample_map[(frac, s)] = _stratified_subsample(strata, frac=frac, seed=s)

    metric_keys = (
        "pooled_r2",
        "within_country_r2",
        "spearman_rho",
        "rmse",
        "urban_r2",
        "rural_r2",
        "dark_village_r2",
        "dark_village_within_r2",
    )

    # Tables (a) & (b): Main benchmark (frac=1.0) and label-efficiency curve.
    main_rows: list[dict[str, Any]] = []
    label_rows: list[dict[str, Any]] = []
    label_summary: dict[str, Any] = {}

    for method_name, x_tr_all, x_te_all, kind in methods:
        label_summary[method_name] = {}
        for frac in fracs_with_full:
            per_seed: list[dict[str, Any]] = []
            # At frac == 1.0, deterministic single fit matches all seeds identically.
            eff_seeds = [seeds[0]] if (frac == 1.0 and kind == "ridge") else seeds
            for s in eff_seeds:
                idx = subsample_map[(frac, s)]
                res = fit_tabular_baseline(
                    X_train=x_tr_all[idx],
                    y_train=y_train[idx],
                    countries_train=c_train[idx],
                    X_test=x_te_all,
                    y_test=y_test,
                    countries_test=c_test,
                    urban_rural_test=u_test,
                    dark_village_mask=dark_mask_te,
                    model_kind=kind,
                    n_splits=5,
                    seed=s,
                )
                res["seed"] = int(s)
                per_seed.append(res)

            means, stds = _aggregate_seed_metrics(per_seed, metric_keys)
            n_tr = int(per_seed[0]["n_train"])
            dv_n = int(per_seed[0].get("dark_village_n", int(np.sum(dark_mask_te))))
            label_summary[method_name][f"{frac:g}"] = {
                "frac": float(frac),
                "n_train": n_tr,
                "mean": means,
                "std": stds,
                "dark_village_n": dv_n,
            }

            if frac in fracs:
                row: dict[str, Any] = {
                    "method": method_name,
                    "frac": float(frac),
                    "n_train": n_tr,
                    "dark_village_n": dv_n,
                }
                for mk in metric_keys:
                    row[f"{mk}_mean"] = means[mk]
                    row[f"{mk}_std"] = stds[mk]
                label_rows.append(row)

            if frac == 1.0:
                main_row: dict[str, Any] = {
                    "method": method_name,
                    "n_train": n_tr,
                    "n_test": int(len(y_test)),
                    "dark_village_n": dv_n,
                }
                for mk in metric_keys:
                    main_row[mk] = means[mk]
                main_rows.append(main_row)

    # Table (c): Cloud / haze / seasonal robustness stress test.
    robustness_rows: list[dict[str, Any]] = []
    if not args.skip_robustness and encoders:
        from sklearn.linear_model import Ridge
        from sklearn.preprocessing import StandardScaler

        test_tensors_clean = _load_standardized_tensors(ds_test)
        perturb_fns = {
            "haze": lambda t, sev: apply_haze_perturbation(t, sev),
            "cloud": lambda t, sev: apply_cloud_patches(t, sev, seed=args.seed),
            "seasonal": lambda t, sev: apply_seasonal_shift(t, sev, seed=args.seed),
        }

        for enc_name, enc in encoders.items():
            # Fit Ridge probe strictly on CLEAN train features (CV alpha from main benchmark).
            x_tr_c = encoder_feats_tr[enc_name]
            base_fit = fit_tabular_baseline(
                X_train=x_tr_c,
                y_train=y_train,
                countries_train=c_train,
                X_test=encoder_feats_te[enc_name],
                y_test=y_test,
                countries_test=c_test,
                urban_rural_test=u_test,
                dark_village_mask=dark_mask_te,
                model_kind="ridge",
                n_splits=5,
                seed=args.seed,
            )
            alpha = float(base_fit["best_alpha"])
            scaler = StandardScaler()
            x_tr_s = scaler.fit_transform(x_tr_c)
            reg = Ridge(alpha=alpha)
            reg.fit(x_tr_s, y_train)
            base_pooled = float(base_fit["pooled_r2"])
            base_within = float(base_fit["within_country_r2"])

            for p_name, p_fn in perturb_fns.items():
                for sev in severities:
                    x_te_pert = p_fn(test_tensors_clean, float(sev))
                    feats_pert = _extract_tensor_features(
                        enc, x_te_pert, device_cfg, batch_size=args.batch_size
                    )
                    preds_pert = reg.predict(scaler.transform(feats_pert))
                    from src.baselines import evaluate_predictions

                    ev = evaluate_predictions(
                        y_test,
                        preds_pert,
                        c_test,
                        urban_rural=u_test,
                        dark_village_mask=dark_mask_te,
                    )
                    pr2 = float(ev["pooled_r2"])
                    wr2 = float(ev["within_country_r2"])
                    robustness_rows.append(
                        {
                            "method": enc_name,
                            "perturbation": p_name,
                            "severity": float(sev),
                            "pooled_r2": pr2,
                            "within_country_r2": wr2,
                            "delta_pooled_r2": pr2 - base_pooled,
                            "delta_within_r2": wr2 - base_within,
                            "dark_village_r2": ev.get("dark_village_r2"),
                            "n_test": int(len(y_test)),
                        }
                    )

    # Table (d): Semi-synthetic known-theta_0 DML benchmark (raw unstandardized tiles!).
    dml_rows: list[dict[str, Any]] = []
    dml_summary: dict[str, Any] = {}
    if not args.skip_dml:
        all_raw = np.concatenate([raw_train_imgs, raw_test_imgs], axis=0)
        all_wealth = np.concatenate([y_train, y_test], axis=0)
        all_countries = np.concatenate([c_train, c_test], axis=0)
        emb_dict: dict[str, np.ndarray] = {}
        for name in encoders:
            emb_dict[name] = np.concatenate(
                [encoder_feats_tr[name], encoder_feats_te[name]], axis=0
            )
        dml_summary = run_dml_benchmark(
            wealth=all_wealth,
            raw_images=all_raw,
            countries=all_countries,
            embeddings_dict=emb_dict,
            theta_0=1.0,
            seeds=tuple(dml_seeds),
            log1p_applied=log1p_applied,
            n_splits=min(5, len(set(all_countries.tolist()))),
        )
        methods_dml = dml_summary.get("methods", dml_summary)
        for m_name, m_stats in methods_dml.items():
            if not isinstance(m_stats, dict) or "theta_mean" not in m_stats:
                continue
            dml_rows.append(
                {
                    "method": m_name,
                    "theta_0": dml_summary.get("theta_0", 1.0),
                    "theta_mean": m_stats.get("theta_mean"),
                    "bias": m_stats.get("bias"),
                    "abs_bias": m_stats.get("abs_bias"),
                    "rmse": m_stats.get("rmse"),
                    "mean_se": m_stats.get("mean_se"),
                    "empirical_sd": m_stats.get("empirical_sd"),
                    "ci95_coverage": m_stats.get("ci95_coverage"),
                    "first_stage_r2_t": m_stats.get("first_stage_r2_t"),
                    "residual_t_var_share": m_stats.get("residual_t_var_share"),
                    "outcome_r2_y": m_stats.get("outcome_r2_y"),
                }
            )

    # Save CSVs & JSON summary.
    _write_csv(
        out_dir / "main_benchmark.csv",
        main_rows,
        [
            "method",
            "pooled_r2",
            "within_country_r2",
            "spearman_rho",
            "rmse",
            "urban_r2",
            "rural_r2",
            "dark_village_r2",
            "dark_village_within_r2",
            "dark_village_n",
            "n_train",
            "n_test",
        ],
    )
    label_fields = ["method", "frac", "n_train", "dark_village_n"]
    for mk in metric_keys:
        label_fields.extend([f"{mk}_mean", f"{mk}_std"])
    _write_csv(out_dir / "label_efficiency.csv", label_rows, label_fields)
    _write_csv(
        out_dir / "robustness.csv",
        robustness_rows,
        [
            "method",
            "perturbation",
            "severity",
            "pooled_r2",
            "within_country_r2",
            "delta_pooled_r2",
            "delta_within_r2",
            "dark_village_r2",
            "n_test",
        ],
    )
    _write_csv(
        out_dir / "dml_benchmark.csv",
        dml_rows,
        [
            "method",
            "theta_0",
            "theta_mean",
            "bias",
            "abs_bias",
            "rmse",
            "mean_se",
            "empirical_sd",
            "ci95_coverage",
            "first_stage_r2_t",
            "residual_t_var_share",
            "outcome_r2_y",
        ],
    )

    summary = {
        "split_hash": expected_split_hash,
        "log1p_applied_in_shard": bool(log1p_applied),
        "dark_village_threshold": float(dark_thresh),
        "dark_village_n": int(np.sum(dark_mask_te)),
        "fracs": fracs,
        "seeds": seeds,
        "dml_seeds": dml_seeds,
        "main_benchmark": main_rows,
        "label_efficiency": label_summary,
        "robustness": robustness_rows,
        "dml_benchmark": dml_summary,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"[run_ablations] Wrote benchmark tables -> {out_dir}")
    for row in main_rows:
        print(
            f"  {row['method']:16s} pooled_R2={row['pooled_r2']:.4f} "
            f"within_R2={row['within_country_r2']:.4f} rho={row['spearman_rho']:.4f} "
            f"dv_n={row['dark_village_n']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
