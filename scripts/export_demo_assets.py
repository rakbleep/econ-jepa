"""Export static JSON + PNG assets for the Econ-JEPA monochrome web demo."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from PIL import Image
from sklearn.decomposition import PCA

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.run_ablations import apply_cloud_patches, apply_haze_perturbation  # noqa: E402
from src.baselines import compute_dark_village_mask, extract_viirs_features  # noqa: E402
from src.data.dhs_dataset import DHSShardDataset  # noqa: E402
from src.data.splits import BAND_NAMES, load_country_splits  # noqa: E402
from src.data.transforms import SatelliteEvalTransform  # noqa: E402
from src.models.vit_tiny import ViTTiny  # noqa: E402
from src.utils.device import get_device_config  # noqa: E402
from src.utils.seed import seed_everything  # noqa: E402

BEGIN_MARKER = "<!-- BEGIN:RESULTS_SUMMARY -->"
END_MARKER = "<!-- END:RESULTS_SUMMARY -->"

VERIFIED_COLLAPSE_FINDING: list[dict[str, Any]] = [
    {
        "setting": "Naive JEPA (lambda=0.0)",
        "lambda_sigreg": 0.0,
        "std_mean": 0.0114,
        "cos_sim_rand": 0.9588,
        "erank_start": 24.77,
        "erank_end": 24.37,
        "sigreg": 12.95,
        "is_collapsed": True,
        "note": "Isotropic shrinking collapse: centered SVD eRank stays ~24.4 (scale-invariant).",
    },
    {
        "setting": "LeJEPA (lambda=0.05)",
        "lambda_sigreg": 0.05,
        "std_mean": 1.0093,
        "cos_sim_rand": -0.0286,
        "erank_start": 8.62,
        "erank_end": 13.34,
        "sigreg": 1.31,
        "is_collapsed": False,
        "note": "Healthy isotropic spread approaching theoretical N(0, I) floor (~1.05).",
    },
]


def _coerce_value(val: str) -> Any:
    if val == "" or val.lower() == "none":
        return None
    if val.lower() == "true":
        return True
    if val.lower() == "false":
        return False
    try:
        if "." in val or "e" in val.lower():
            num = float(val)
            return num if np.isfinite(num) else None
        return int(val)
    except ValueError:
        return val


def _read_csv_rows(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        return [{k: _coerce_value(v) for k, v in row.items()} for row in reader]


def _resolve_shard_info(shard_dir: Path) -> tuple[str | None, bool]:
    split_hash: str | None = None
    log1p_applied = False
    manifest = shard_dir / "manifest.json"
    norm_stats = shard_dir / "norm_stats.json"
    splits_file = shard_dir / "country_splits.json"

    if manifest.is_file():
        data = json.loads(manifest.read_text(encoding="utf-8"))
        split_hash = data.get("split_hash")
        log1p_applied = bool(data.get("log1p_applied_in_shard", False))
    if norm_stats.is_file():
        ns = json.loads(norm_stats.read_text(encoding="utf-8"))
        if split_hash is None:
            split_hash = ns.get("split_hash")
        if not log1p_applied:
            log1p_applied = bool(ns.get("log1p_applied_in_shard", False))
    if split_hash is None and splits_file.is_file():
        split_hash = load_country_splits(splits_file).get("split_hash")
    return split_hash, log1p_applied


def _load_encoder(
    cfg: dict[str, Any],
    ckpt_path: Path | None,
    expected_split_hash: str | None,
    device: torch.device,
) -> ViTTiny:
    encoder = ViTTiny.from_config(cfg)
    if ckpt_path is not None:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        ckpt_hash = ckpt.get("split_hash")
        if expected_split_hash and ckpt_hash and ckpt_hash != expected_split_hash:
            raise ValueError(
                f"Split hash mismatch for {ckpt_path}: checkpoint={ckpt_hash} "
                f"!= shards={expected_split_hash}"
            )
        if "encoder_state" in ckpt:
            encoder.load_state_dict(ckpt["encoder_state"], strict=True)
        elif "model_state" in ckpt:
            enc_state = {
                k.removeprefix("encoder."): v
                for k, v in ckpt["model_state"].items()
                if k.startswith("encoder.")
            }
            encoder.load_state_dict(enc_state, strict=True)
        else:
            encoder.load_state_dict(ckpt, strict=True)
    encoder.eval().to(device)
    return encoder


def _ensure_nchw(arr: np.ndarray) -> np.ndarray:
    if arr.ndim != 4:
        raise ValueError(f"Expected 4D array, got shape {arr.shape}")
    if arr.shape[1] == 8:
        return arr
    if arr.shape[3] == 8:
        return np.transpose(arr, (0, 3, 1, 2))
    raise ValueError(f"Expected 8-channel DHS images, got shape {arr.shape}")


def _save_rgb_png(arr_hwc: np.ndarray, path: Path, size: int = 256) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    u8 = np.clip(arr_hwc * 255.0, 0.0, 255.0).astype(np.uint8)
    img = Image.fromarray(u8, mode="RGB").resize((size, size), resample=Image.Resampling.NEAREST)
    img.save(path)


def _save_gray_png(arr_hw: np.ndarray, path: Path, size: int = 256) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    u8 = np.clip(arr_hw * 255.0, 0.0, 255.0).astype(np.uint8)
    img = Image.fromarray(u8, mode="L").resize((size, size), resample=Image.Resampling.NEAREST)
    img.save(path)


def _percentile_stretch_rgb(
    tile_chw: np.ndarray,
    bounds: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]:
    """Extract [RED(2), GREEN(1), BLUE(0)] stretched to [0, 1]."""
    rgb = np.transpose(tile_chw[[2, 1, 0]], (1, 2, 0)).astype(np.float32)
    if bounds is None:
        lo = np.percentile(rgb, 2, axis=(0, 1))
        hi = np.percentile(rgb, 98, axis=(0, 1))
    else:
        lo, hi = bounds
    denom = np.maximum(hi - lo, 1e-6)
    out = np.clip((rgb - lo) / denom, 0.0, 1.0)
    return out, (lo, hi)


def _compute_patch_pca_rgb(
    encoder: ViTTiny,
    std_batch: torch.Tensor,
    device: torch.device,
) -> list[np.ndarray]:
    """Compute PCA->RGB strictly from patch tokens (excluding the 4 register tokens)."""
    with torch.no_grad():
        out = encoder.forward_tokens(std_batch.to(device=device, dtype=torch.float32))
        patch_tokens = out["patch_tokens"].detach().cpu().numpy()  # (N, K, D)
        gh, gw = out["grid_size"]

    n, k, d = patch_tokens.shape
    flat = patch_tokens.reshape(n * k, d)
    n_comp = min(3, flat.shape[0], flat.shape[1])
    pca = PCA(n_components=n_comp)
    proj = pca.fit_transform(flat)
    if n_comp < 3:
        pad = np.zeros((proj.shape[0], 3 - n_comp), dtype=np.float32)
        proj = np.concatenate([proj, pad], axis=1)

    lo = np.percentile(proj, 2, axis=0)
    hi = np.percentile(proj, 98, axis=0)
    denom = np.maximum(hi - lo, 1e-6)
    normed = np.clip((proj - lo) / denom, 0.0, 1.0).astype(np.float32)
    maps = normed.reshape(n, gh, gw, 3)
    return [maps[i] for i in range(n)]


def _select_demo_tiles(
    dark_mask: np.ndarray,
    urban_rural: np.ndarray,
    ntl_mean: np.ndarray,
    n_tiles: int,
) -> list[int]:
    """Deterministically select half Dark Village tiles and half brighter/urban tiles."""
    n_dark_target = n_tiles // 2
    n_lit_target = n_tiles - n_dark_target

    dark_idx = np.nonzero(dark_mask)[0]
    dark_sorted = dark_idx[np.argsort(ntl_mean[dark_idx])] if len(dark_idx) > 0 else dark_idx
    chosen = dark_sorted[:n_dark_target].tolist()

    # Prefer urban / highest-NTL tiles not already selected.
    all_idx = np.arange(len(ntl_mean))
    remaining = [int(i) for i in all_idx if int(i) not in set(chosen)]
    remaining.sort(key=lambda i: (-int(urban_rural[i]), -float(ntl_mean[i]), i))
    chosen.extend(remaining[:n_lit_target])

    if len(chosen) < n_tiles:
        for i in remaining[n_lit_target:]:
            chosen.append(i)
            if len(chosen) >= n_tiles:
                break
    return chosen[:n_tiles]


def _fmt_num(val: Any, digits: int = 3) -> str:
    if val is None:
        return "n/a"
    try:
        f = float(val)
    except (TypeError, ValueError):
        return str(val)
    if not np.isfinite(f):
        return "n/a"
    return f"{f:.{digits}f}"


def _build_readme_block(summary: dict[str, Any]) -> str:
    """Format markdown results tables directly from ``summary.json``."""
    lines: list[str] = [
        BEGIN_MARKER,
        f"_Auto-generated from `summary.json` (split hash: `{summary.get('split_hash', 'n/a')}`, "
        f"dark village n={summary.get('dark_village_n', 'n/a')})._",
        "",
        "#### Main Zero-Shot Held-Out Country Benchmark",
        "",
        "| Method | Pooled R² | Within-Country R² | Spearman ρ | RMSE | Dark Village R² |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in summary.get("main_benchmark", []):
        lines.append(
            f"| `{row.get('method')}` | {_fmt_num(row.get('pooled_r2'))} | "
            f"{_fmt_num(row.get('within_country_r2'))} | {_fmt_num(row.get('spearman_rho'))} | "
            f"{_fmt_num(row.get('rmse'))} | {_fmt_num(row.get('dark_village_r2'))} |"
        )

    lines.extend(
        [
            "",
            "#### Label-Efficiency Curve (Within-Country R² mean ± std)",
            "",
            "| Method | 1% | 5% | 10% | 100% |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    le = summary.get("label_efficiency", {})
    for method, fdict in le.items():
        cells = []
        for key in ("0.01", "0.05", "0.1", "1"):
            entry = fdict.get(key)
            if not entry:
                cells.append("n/a")
            else:
                m = entry.get("mean", {}).get("within_country_r2")
                s = entry.get("std", {}).get("within_country_r2")
                cells.append(f"{_fmt_num(m)} ± {_fmt_num(s)}")
        lines.append(f"| `{method}` | " + " | ".join(cells) + " |")

    dml = summary.get("dml_benchmark", {})
    methods = dml.get("methods", {}) if isinstance(dml, dict) else {}
    if methods:
        theta0_str = _fmt_num(dml.get("theta_0", 1.0), 2)
        lines.extend(
            [
                "",
                f"#### Semi-Synthetic DML Benchmark (true θ₀ = {theta0_str})",
                "",
                "| Estimator | θ̂ Mean | Bias | RMSE | Mean SE | 95% CI Cov | 1st-Stage R²(T) |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for mname, ms in methods.items():
            lines.append(
                f"| `{mname}` | {_fmt_num(ms.get('theta_mean'))} | {_fmt_num(ms.get('bias'))} | "
                f"{_fmt_num(ms.get('rmse'))} | {_fmt_num(ms.get('mean_se'))} | "
                f"{_fmt_num(ms.get('ci95_coverage'), 2)} | {_fmt_num(ms.get('first_stage_r2_t'))} |"
            )

    lines.append(END_MARKER)
    return "\n".join(lines)


def update_readme_summary(readme_path: str | Path, summary_json_path: str | Path) -> None:
    """Replace only the block between RESULTS_SUMMARY markers inside README.md."""
    rpath = Path(readme_path)
    spath = Path(summary_json_path)
    content = rpath.read_text(encoding="utf-8")
    summary = json.loads(spath.read_text(encoding="utf-8"))

    start = content.find(BEGIN_MARKER)
    end = content.find(END_MARKER)
    if start == -1 or end == -1 or end < start:
        raise ValueError(
            f"README {rpath} must contain ordered markers {BEGIN_MARKER!r} and {END_MARKER!r}."
        )
    end_inclusive = end + len(END_MARKER)
    new_block = _build_readme_block(summary)
    updated = content[:start] + new_block + content[end_inclusive:]

    tmp = rpath.with_suffix(rpath.suffix + ".tmp")
    tmp.write_text(updated, encoding="utf-8")
    os.replace(tmp, rpath)


def main() -> int:
    parser = argparse.ArgumentParser(description="Export static demo assets for Econ-JEPA.")
    parser.add_argument("--ablation-dir", type=Path, default=Path("runs/ablations"))
    parser.add_argument("--config", type=Path, default=Path("configs/lejepa_dhs_t4.yaml"))
    parser.add_argument("--shard-dir", type=Path, default=Path("data/shards"))
    parser.add_argument("--lejepa-ckpt", type=Path, default=None)
    parser.add_argument("--mae-ckpt", type=Path, default=None)
    parser.add_argument("--random-init", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=Path("demo/assets"))
    parser.add_argument("--n-tiles", type=int, default=6)
    parser.add_argument("--severities", type=str, default="0.0,0.25,0.50,0.75")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["cuda", "mps", "cpu"], default=None)
    parser.add_argument("--update-readme", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.lejepa_ckpt is None and not args.random_init:
        parser.error("Provide --lejepa-ckpt PATH or pass --random-init for dry-run previews.")

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    device_cfg = get_device_config(args.device)
    seed_everything(args.seed)

    ablation_dir = args.ablation_dir
    shard_dir = args.shard_dir
    out_dir = args.output_dir
    tiles_dir = out_dir / "tiles"
    tiles_dir.mkdir(parents=True, exist_ok=True)

    severities = [float(s.strip()) for s in args.severities.split(",") if s.strip()]
    n_tiles = 4 if args.dry_run else int(args.n_tiles)

    expected_split_hash, log1p_applied = _resolve_shard_info(shard_dir)
    img_size = int(cfg.get("data", {}).get("img_size", 96))
    in_chans = int(cfg.get("data", {}).get("in_chans", 8))

    # Load train/test metadata & raw tiles for Dark Village selection & clean RGB/NTL display.
    raw_train = _ensure_nchw(np.asarray(np.load(shard_dir / "train_images.npy"), dtype=np.float32))
    raw_test = _ensure_nchw(np.asarray(np.load(shard_dir / "test_images.npy"), dtype=np.float32))
    train_meta = dict(np.load(shard_dir / "train_meta.npz", allow_pickle=True))
    test_meta = dict(np.load(shard_dir / "test_meta.npz", allow_pickle=True))

    viirs_tr, _ = extract_viirs_features(raw_train, log1p_applied=log1p_applied)
    viirs_te, _ = extract_viirs_features(raw_test, log1p_applied=log1p_applied)
    u_tr = np.asarray(train_meta["urban_rural"], dtype=np.int64)
    u_te = np.asarray(test_meta["urban_rural"], dtype=np.int64)
    dark_mask, dark_thresh = compute_dark_village_mask(
        ntl_mean_train=viirs_tr[:, 0],
        ntl_mean_test=viirs_te[:, 0],
        urban_rural_test=u_te,
        urban_rural_train=u_tr,
    )

    n_tiles = min(n_tiles, len(raw_test))
    chosen_idx = _select_demo_tiles(dark_mask, u_te, viirs_te[:, 0], n_tiles=n_tiles)

    # Load standardized test tiles via DHSShardDataset (for PCA & exact stress-test perturbations).
    norm_stats = shard_dir / "norm_stats.json"
    eval_tf = SatelliteEvalTransform(img_size=img_size)
    test_ds = DHSShardDataset(
        shard_dir=shard_dir,
        split="test",
        norm_stats_path=norm_stats if norm_stats.is_file() else None,
        in_chans=in_chans,
        transform=eval_tf,
        standardize=True,
    )
    std_batch = torch.stack([test_ds[i]["image"] for i in chosen_idx], dim=0)

    lejepa_enc = _load_encoder(
        cfg,
        ckpt_path=None if args.random_init else args.lejepa_ckpt,
        expected_split_hash=expected_split_hash,
        device=device_cfg.device,
    )
    pca_lejepa = _compute_patch_pca_rgb(lejepa_enc, std_batch, device_cfg.device)

    pca_mae: list[np.ndarray] | None = None
    if args.mae_ckpt is not None:
        mae_enc = _load_encoder(
            cfg,
            ckpt_path=args.mae_ckpt,
            expected_split_hash=expected_split_hash,
            device=device_cfg.device,
        )
        pca_mae = _compute_patch_pca_rgb(mae_enc, std_batch, device_cfg.device)

    # Global NTL stretch across selected tiles so dark villages remain visibly darker than cities.
    sel_ntl = [
        raw_test[i, 7] if log1p_applied else np.log1p(np.clip(raw_test[i, 7], 0.0, None))
        for i in chosen_idx
    ]
    ntl_hi = float(max(np.max(x) for x in sel_ntl)) if sel_ntl else 1.0
    ntl_hi = max(ntl_hi, 1e-6)

    tiles_out: list[dict[str, Any]] = []
    for slot, raw_i in enumerate(chosen_idx):
        stem = f"tile_{slot:02d}"
        raw_rgb, _ = _percentile_stretch_rgb(raw_test[raw_i])
        rgb_rel = f"tiles/{stem}_rgb.png"
        _save_rgb_png(raw_rgb, out_dir / rgb_rel)

        ntl_gray = np.clip(sel_ntl[slot] / ntl_hi, 0.0, 1.0)
        ntl_rel = f"tiles/{stem}_ntl.png"
        _save_gray_png(ntl_gray, out_dir / ntl_rel)

        pca_lj_rel = f"tiles/{stem}_pca_lejepa.png"
        _save_rgb_png(pca_lejepa[slot], out_dir / pca_lj_rel)

        pca_mae_rel: str | None = None
        if pca_mae is not None:
            pca_mae_rel = f"tiles/{stem}_pca_mae.png"
            _save_rgb_png(pca_mae[slot], out_dir / pca_mae_rel)

        # Standardized baseline stretch shared across cloud/haze severity frames.
        base_std = std_batch[slot]
        _, std_bounds = _percentile_stretch_rgb(base_std.numpy())
        cloud_frames: dict[str, str] = {}
        haze_frames: dict[str, str] = {}
        for sev in severities:
            s_key = f"{sev:.2f}"
            tag = s_key.replace(".", "p")
            c_pert = apply_cloud_patches(base_std, severity=sev, seed=args.seed + slot)
            c_rgb, _ = _percentile_stretch_rgb(c_pert.numpy(), bounds=std_bounds)
            c_rel = f"tiles/{stem}_cloud_{tag}.png"
            _save_rgb_png(c_rgb, out_dir / c_rel)
            cloud_frames[s_key] = c_rel

            h_pert = apply_haze_perturbation(base_std, severity=sev)
            h_rgb, _ = _percentile_stretch_rgb(h_pert.numpy(), bounds=std_bounds)
            h_rel = f"tiles/{stem}_haze_{tag}.png"
            _save_rgb_png(h_rgb, out_dir / h_rel)
            haze_frames[s_key] = h_rel

        tiles_out.append(
            {
                "id": str(test_meta["cluster_id"][raw_i]),
                "country": str(test_meta["country"][raw_i]),
                "urban_rural": "urban" if int(u_te[raw_i]) == 1 else "rural",
                "is_dark_village": bool(dark_mask[raw_i]),
                "wealth_true": float(test_meta["wealth"][raw_i]),
                "ntl_mean": float(viirs_te[raw_i, 0]),
                "rgb_png": rgb_rel,
                "ntl_png": ntl_rel,
                "pca_lejepa_png": pca_lj_rel,
                "pca_mae_png": pca_mae_rel,
                "cloud_frames": cloud_frames,
                "haze_frames": haze_frames,
            }
        )

    # Read ablation outputs and enrich label_efficiency with approx_n_villages.
    main_rows = _read_csv_rows(ablation_dir / "main_benchmark.csv")
    label_rows = _read_csv_rows(ablation_dir / "label_efficiency.csv")
    rob_rows = _read_csv_rows(ablation_dir / "robustness.csv")
    dml_rows = _read_csv_rows(ablation_dir / "dml_benchmark.csv")

    n_train_clusters = int(len(raw_train))
    n_test_clusters = int(len(raw_test))
    for row in label_rows:
        frac = row.get("frac")
        if isinstance(frac, (int, float)):
            row["approx_n_villages"] = int(round(float(frac) * n_train_clusters))
        else:
            row["approx_n_villages"] = row.get("n_train")

    model_source = "random_init" if args.random_init else str(args.lejepa_ckpt)
    data = {
        "meta": {
            "split_hash": expected_split_hash,
            "model_source": model_source,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "n_train_clusters": n_train_clusters,
            "n_test_clusters": n_test_clusters,
            "dark_village_threshold": float(dark_thresh),
            "dark_village_n": int(np.sum(dark_mask)),
            "severities": [f"{s:.2f}" for s in severities],
            "band_names": list(BAND_NAMES),
        },
        "collapse_finding": VERIFIED_COLLAPSE_FINDING,
        "main_benchmark": main_rows,
        "label_efficiency": label_rows,
        "robustness": rob_rows,
        "dml_benchmark": dml_rows,
        "tiles": tiles_out,
    }

    data_path = out_dir / "data.json"
    tmp_path = data_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, data_path)
    print(f"[export_demo_assets] Wrote {data_path} ({len(tiles_out)} tiles)")

    if args.update_readme is not None:
        summary_path = ablation_dir / "summary.json"
        if not summary_path.is_file():
            raise FileNotFoundError(f"Cannot update README: missing {summary_path}")
        update_readme_summary(args.update_readme, summary_path)
        print(f"[export_demo_assets] Updated summary block in {args.update_readme}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
