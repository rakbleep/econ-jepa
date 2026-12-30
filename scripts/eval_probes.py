"""Evaluate frozen ViT-Tiny embeddings via country-grouped Ridge / LogisticRegression probes."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import torch
import yaml
from torch.utils.data import DataLoader

from src.data.dhs_dataset import DHSShardDataset
from src.data.eurosat_dataset import EuroSATDataset
from src.data.splits import load_country_splits
from src.data.transforms import SatelliteEvalTransform
from src.diagnostics.probes import extract_features, run_label_efficiency_probe
from src.models.vit_tiny import ViTTiny
from src.utils.device import get_device_config
from src.utils.seed import seed_everything


def _parse_fracs(raw: str) -> list[float]:
    fracs = [float(part.strip()) for part in raw.split(",") if part.strip()]
    if not fracs:
        raise ValueError("--fracs must contain at least one float.")
    for f in fracs:
        if not (0.0 < f <= 1.0):
            raise ValueError(f"Each fraction in --fracs must be in (0, 1], got {f}")
    return fracs


def _fmt(mean: float | None, std: float | None) -> str:
    if mean is None:
        return "   n/a   "
    if std is None:
        return f"{mean:+.4f}"
    return f"{mean:+.3f}±{std:.3f}"


def _print_table(report: dict[str, Any]) -> None:
    task = report["task"]
    print(f"\n=== Probe Evaluation ({task.upper()}) | source={report['model_source']} ===")
    if task == "dhs":
        header = (
            f"{'frac':>6} | {'n_tr':>6} | {'pooled_R2':>13} | {'within_R2':>13} | "
            f"{'spearman':>13} | {'rmse':>13}"
        )
        print(header)
        print("-" * len(header))
        for key, entry in report["fracs"].items():
            m, s = entry["mean"], entry["std"]
            print(
                f"{key:>6} | {entry['n_train']:>6} | "
                f"{_fmt(m['pooled_r2'], s['pooled_r2']):>13} | "
                f"{_fmt(m['within_country_r2'], s['within_country_r2']):>13} | "
                f"{_fmt(m['spearman_rho'], s['spearman_rho']):>13} | "
                f"{_fmt(m['rmse'], s['rmse']):>13}"
            )
    else:
        header = f"{'frac':>6} | {'n_tr':>6} | {'accuracy':>13} | {'macro_f1':>13}"
        print(header)
        print("-" * len(header))
        for key, entry in report["fracs"].items():
            m, s = entry["mean"], entry["std"]
            print(
                f"{key:>6} | {entry['n_train']:>6} | "
                f"{_fmt(m['accuracy'], s['accuracy']):>13} | "
                f"{_fmt(m['macro_f1'], s['macro_f1']):>13}"
            )
    print()


def _load_encoder(
    cfg: dict[str, Any],
    checkpoint_path: str | None,
    random_init: bool,
    device: torch.device,
) -> tuple[ViTTiny, dict[str, Any] | None]:
    encoder = ViTTiny.from_config(cfg)
    ckpt: dict[str, Any] | None = None
    if not random_init:
        if checkpoint_path is None:
            raise ValueError("Pass either --checkpoint PATH or --random-init.")
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if "encoder_state" in ckpt:
            encoder.load_state_dict(ckpt["encoder_state"], strict=True)
        elif "model_state" in ckpt:
            enc_state = {
                k.removeprefix("encoder."): v
                for k, v in ckpt["model_state"].items()
                if k.startswith("encoder.")
            }
            if not enc_state:
                raise KeyError(f"Checkpoint {checkpoint_path} lacks 'encoder_state' keys.")
            encoder.load_state_dict(enc_state, strict=True)
        else:
            encoder.load_state_dict(ckpt, strict=True)
    encoder.eval()
    encoder.to(device)
    return encoder, ckpt


def main() -> None:
    parser = argparse.ArgumentParser(description="Frozen linear probe evaluation for Econ-JEPA.")
    parser.add_argument("--config", required=True, help="Path to YAML config file.")
    parser.add_argument("--checkpoint", default=None, help="Path to .pt checkpoint.")
    parser.add_argument(
        "--random-init",
        action="store_true",
        help="Evaluate an untrained randomly initialized ViTTiny anchor.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["cuda", "mps", "cpu"], default=None)
    parser.add_argument("--shard-dir", default=None)
    parser.add_argument("--eurosat-root", default=None)
    parser.add_argument("--fracs", default="0.01,0.05,0.10,1.0")
    parser.add_argument("--n-seeds", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Cap extracted samples and run 1 seed for fast smoke verification.",
    )
    parser.add_argument("--output-json", default=None)
    args = parser.parse_args()

    if args.checkpoint is None and not args.random_init:
        parser.error("Must specify either --checkpoint PATH or --random-init.")

    with Path(args.config).open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed_everything(args.seed)
    prefer = args.device if args.device is not None else cfg.get("device", {}).get("prefer")
    device_cfg = get_device_config(prefer=prefer)

    data_cfg = cfg["data"]
    dataset_name = str(data_cfg["dataset"]).lower()
    img_size = int(data_cfg["img_size"])
    in_chans = int(data_cfg["in_chans"])

    # Deterministic eval transform ONLY — never apply NTL dropout or random crops!
    eval_tf = SatelliteEvalTransform(img_size=img_size)
    loader_kwargs = device_cfg.dataloader_kwargs()

    encoder, ckpt = _load_encoder(
        cfg=cfg,
        checkpoint_path=args.checkpoint,
        random_init=args.random_init,
        device=device_cfg.device,
    )

    split_hash: str | None = None
    if dataset_name == "dhs":
        shard_dir = Path(args.shard_dir or data_cfg["shard_dir"])
        if args.shard_dir is not None:
            # Never fall back to cfg["data"]["splits_path"] when --shard-dir overrides it.
            if (shard_dir / "manifest.json").is_file():
                with (shard_dir / "manifest.json").open("r", encoding="utf-8") as mf:
                    split_hash = json.load(mf).get("split_hash")
            elif (shard_dir / "norm_stats.json").is_file():
                with (shard_dir / "norm_stats.json").open("r", encoding="utf-8") as nf:
                    split_hash = json.load(nf).get("split_hash")
            elif (shard_dir / "country_splits.json").is_file():
                split_hash = load_country_splits(shard_dir / "country_splits.json")["split_hash"]
            else:
                raise FileNotFoundError(
                    f"Cannot verify split_hash inside override --shard-dir {shard_dir}: "
                    "expected manifest.json, norm_stats.json, or country_splits.json."
                )
        else:
            splits_path = Path(data_cfg.get("splits_path", shard_dir / "country_splits.json"))
            if splits_path.is_file():
                split_hash = load_country_splits(splits_path)["split_hash"]
            elif (shard_dir / "manifest.json").is_file():
                with (shard_dir / "manifest.json").open("r", encoding="utf-8") as mf:
                    split_hash = json.load(mf).get("split_hash")
            elif (shard_dir / "norm_stats.json").is_file():
                with (shard_dir / "norm_stats.json").open("r", encoding="utf-8") as nf:
                    split_hash = json.load(nf).get("split_hash")

        if ckpt is not None and ckpt.get("split_hash"):
            if not split_hash or ckpt["split_hash"] != split_hash:
                raise ValueError(
                    f"Split hash mismatch! Checkpoint was trained on {ckpt['split_hash']} "
                    f"but eval shards report {split_hash!r}."
                )

        norm_stats_path = data_cfg.get("norm_stats_path")
        if args.shard_dir is not None and (shard_dir / "norm_stats.json").is_file():
            norm_stats_path = str(shard_dir / "norm_stats.json")

        train_ds = DHSShardDataset(
            shard_dir=shard_dir,
            split="train",
            norm_stats_path=norm_stats_path,
            in_chans=in_chans,
            transform=eval_tf,
            standardize=bool(data_cfg.get("standardize", True)),
        )
        test_ds = DHSShardDataset(
            shard_dir=shard_dir,
            split="test",
            norm_stats_path=norm_stats_path,
            in_chans=in_chans,
            transform=eval_tf,
            standardize=bool(data_cfg.get("standardize", True)),
        )
    elif dataset_name == "eurosat":
        root = Path(args.eurosat_root or data_cfg.get("root", "data/eurosat"))
        es_train_frac = float(data_cfg.get("train_frac", 0.80))
        es_val_frac = float(data_cfg.get("val_frac", 0.10))
        es_seed = int(cfg.get("experiment", {}).get("seed", 42))
        train_ds = EuroSATDataset(
            root=root,
            split="train",
            train_frac=es_train_frac,
            val_frac=es_val_frac,
            seed=es_seed,
            transform=eval_tf,
            download=True,
        )
        test_ds = EuroSATDataset(
            root=root,
            split="test",
            train_frac=es_train_frac,
            val_frac=es_val_frac,
            seed=es_seed,
            transform=eval_tf,
            download=True,
        )
    else:
        raise ValueError(f"Unsupported dataset in config: {dataset_name!r}")

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        **loader_kwargs,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        **loader_kwargs,
    )

    max_samples = 128 if args.dry_run else None
    train_feats = extract_features(encoder, train_loader, device_cfg, max_samples=max_samples)
    test_feats = extract_features(encoder, test_loader, device_cfg, max_samples=max_samples)

    fracs = _parse_fracs(args.fracs)
    n_seeds = 1 if args.dry_run else args.n_seeds
    seeds = list(range(n_seeds))

    report = run_label_efficiency_probe(
        task=dataset_name,
        X_train=train_feats["features"],
        y_train=train_feats["targets"],
        X_test=test_feats["features"],
        y_test=test_feats["targets"],
        fracs=fracs,
        seeds=seeds,
        countries_train=train_feats.get("countries"),
        countries_test=test_feats.get("countries"),
        urban_rural_train=train_feats.get("urban_rural"),
        urban_rural_test=test_feats.get("urban_rural"),
    )
    report["model_source"] = "random_init" if args.random_init else str(args.checkpoint)
    report["config"] = str(args.config)
    report["split_hash"] = split_hash
    report["seed"] = int(args.seed)
    report["dry_run"] = bool(args.dry_run)

    _print_table(report)

    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_suffix(out_path.suffix + ".tmp")
        with tmp.open("w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
            f.write("\n")
        os.replace(tmp, out_path)
        print(f"Saved probe report to {out_path}")


if __name__ == "__main__":
    main()
