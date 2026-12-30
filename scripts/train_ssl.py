"""Unified SSL training script for Econ-JEPA (LeJEPA + SIGReg / Naive JEPA / MAE).

Supports:
- Local Apple M2 development (``mps``, ``fp32``, ``num_workers=0``, ``pin_memory=False``)
- Cloud T4 training (``cuda``, ``fp16`` AMP + ``GradScaler``, fused ``AdamW``,
  ``num_workers=2``, ``pin_memory=True``, ``persistent_workers=True``)
- Exact atomic checkpointing (``.tmp`` + ``os.replace``) and ``--resume`` parity
- Live CPU ``float32`` collapse diagnostics via ``RollingFeatureBuffer``
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from src.data import (
    DHSShardDataset,
    EuroSATDataset,
    SatelliteBasicTransform,
    SatelliteMultiCropTransform,
)
from src.diagnostics import RollingFeatureBuffer, compute_collapse_metrics
from src.models import ViTTiny
from src.models.lejepa import LeJEPA
from src.models.mae import MAE
from src.utils import (
    DeviceConfig,
    JSONLLogger,
    get_device_config,
    log_memory_stats,
    seed_everything,
)


def _sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _capture_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    if (
        hasattr(torch, "mps")
        and hasattr(torch.backends, "mps")
        and torch.backends.mps.is_available()
    ):
        if hasattr(torch.mps, "get_rng_state"):
            try:
                state["torch_mps"] = torch.mps.get_rng_state()
            except Exception:
                pass
    return state


def _restore_rng_state(state: dict[str, Any] | None) -> None:
    if not state:
        return
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch_cpu" in state:
        torch.set_rng_state(state["torch_cpu"])
    if "torch_cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["torch_cuda"])
    if (
        "torch_mps" in state
        and hasattr(torch, "mps")
        and hasattr(torch.backends, "mps")
        and torch.backends.mps.is_available()
        and hasattr(torch.mps, "set_rng_state")
    ):
        try:
            torch.mps.set_rng_state(state["torch_mps"])
        except Exception:
            pass


def _atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def _atomic_sync_file(src: Path, sync_dir: Path) -> None:
    """Atomically copy ``src`` into ``sync_dir`` via ``.tmp`` + ``os.replace``."""
    if not src.is_file():
        return
    sync_dir.mkdir(parents=True, exist_ok=True)
    dst = sync_dir / src.name
    tmp_dst = dst.with_suffix(dst.suffix + ".tmp")
    shutil.copy2(src, tmp_dst)
    os.replace(tmp_dst, dst)


def _compute_lr(
    step: int,
    total_steps: int,
    peak_lr: float,
    warmup_frac: float,
    min_lr_ratio: float = 0.01,
) -> float:
    total_steps = max(1, int(total_steps))
    warmup_steps = max(1, int(round(warmup_frac * total_steps)))
    min_lr = peak_lr * min_lr_ratio

    if step < warmup_steps:
        return peak_lr * float(step + 1) / float(warmup_steps)

    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(max(progress, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (peak_lr - min_lr) * cosine


def _build_transform(cfg: dict[str, Any]) -> Any:
    obj_name = str(cfg.get("objective", {}).get("name", "lejepa")).lower()
    obj_cfg = cfg.get("objective", {})
    tr_cfg = cfg.get("transforms", {})
    data_cfg = cfg.get("data", {})
    ntl_dropout_p = float(obj_cfg.get("ntl_dropout_p", 0.35))
    img_size = int(data_cfg.get("img_size", 96))

    if obj_name == "lejepa":
        return SatelliteMultiCropTransform(
            n_global=int(tr_cfg.get("n_global", 2)),
            n_local=int(tr_cfg.get("n_local", 4)),
            global_size=int(tr_cfg.get("global_size", img_size)),
            local_size=int(tr_cfg.get("local_size", img_size // 2)),
            global_scale=tuple(float(v) for v in tr_cfg.get("global_scale", [0.55, 1.0])),
            local_scale=tuple(float(v) for v in tr_cfg.get("local_scale", [0.30, 0.55])),
            ntl_dropout_p=ntl_dropout_p,
        )
    if obj_name == "mae":
        return SatelliteBasicTransform(
            img_size=img_size,
            ntl_dropout_p=ntl_dropout_p,
        )
    raise ValueError(f"Unsupported objective.name={obj_name!r} (expected 'lejepa' or 'mae').")


def build_dataloaders(
    cfg: dict[str, Any],
    device_cfg: DeviceConfig,
    disable_download: bool = False,
) -> tuple[DataLoader, dict[str, Any]]:
    """Build SSL training DataLoader and provenance metadata dict."""
    data_cfg = cfg.get("data", {})
    obj_name = str(cfg.get("objective", {}).get("name", "lejepa")).lower()
    optim_cfg = cfg.get("optim", {})
    dataset_name = str(data_cfg.get("dataset", "dhs")).lower()
    batch_size = int(optim_cfg.get("batch_size", 256))
    in_chans = int(data_cfg.get("in_chans", 8 if dataset_name == "dhs" else 3))

    # Enforce drop_last=True for LeJEPA so trailing ragged batches never skew SIGReg variance.
    drop_last = bool(data_cfg.get("drop_last", True))
    if obj_name == "lejepa" and not drop_last:
        print(
            "[warn] Overriding drop_last=True for LeJEPA to prevent ragged SIGReg batches.",
            file=sys.stderr,
        )
        drop_last = True

    transform = _build_transform(cfg)
    meta: dict[str, Any] = {
        "dataset": dataset_name,
        "split_hash": None,
        "norm_stats_hash": None,
    }

    if dataset_name == "dhs":
        shard_dir = Path(data_cfg.get("shard_dir", "data/shards"))
        norm_stats_path = Path(data_cfg.get("norm_stats_path", shard_dir / "norm_stats.json"))
        manifest_path = shard_dir / "manifest.json"
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            meta["split_hash"] = manifest.get("split_hash")
        if norm_stats_path.is_file():
            meta["norm_stats_hash"] = _sha256_file(norm_stats_path)
            if meta["split_hash"] is None:
                ns = json.loads(norm_stats_path.read_text(encoding="utf-8"))
                meta["split_hash"] = ns.get("split_hash")
        train_ds = DHSShardDataset(
            shard_dir=shard_dir,
            split="train",
            norm_stats_path=norm_stats_path if norm_stats_path.is_file() else None,
            in_chans=in_chans,
            transform=transform,
            standardize=bool(data_cfg.get("standardize", True)),
        )
    elif dataset_name == "eurosat":
        root = Path(data_cfg.get("root", "data/eurosat"))
        train_ds = EuroSATDataset(
            root=root,
            split="train",
            train_frac=float(data_cfg.get("train_frac", 0.80)),
            val_frac=float(data_cfg.get("val_frac", 0.10)),
            seed=int(cfg.get("experiment", {}).get("seed", 42)),
            transform=transform,
            download=not disable_download,
        )
    else:
        raise ValueError(
            f"Unsupported data.dataset={dataset_name!r} (expected 'dhs' or 'eurosat')."
        )

    if len(train_ds) < batch_size and drop_last:
        raise ValueError(
            f"Training set size ({len(train_ds)}) < batch_size ({batch_size}) with drop_last=True. "
            "Pass a smaller --batch-size."
        )

    dl_kwargs = device_cfg.dataloader_kwargs()
    loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=drop_last,
        **dl_kwargs,
    )
    meta["n_train"] = len(train_ds)
    meta["steps_per_epoch"] = len(loader)
    return loader, meta


def _build_model(cfg: dict[str, Any]) -> LeJEPA | MAE:
    encoder = ViTTiny.from_config(cfg)
    obj_name = str(cfg.get("objective", {}).get("name", "lejepa")).lower()
    if obj_name == "lejepa":
        return LeJEPA.from_config(cfg, encoder=encoder)
    if obj_name == "mae":
        return MAE.from_config(cfg, encoder=encoder)
    raise ValueError(f"Unsupported objective.name={obj_name!r}.")


def _move_views_to_device(image_field: Any, device: torch.device, non_blocking: bool) -> Any:
    if isinstance(image_field, dict):
        return {
            k: [t.to(device=device, dtype=torch.float32, non_blocking=non_blocking) for t in v]
            for k, v in image_field.items()
        }
    if isinstance(image_field, (list, tuple)):
        return [
            t.to(device=device, dtype=torch.float32, non_blocking=non_blocking)
            for t in image_field
        ]
    return image_field.to(device=device, dtype=torch.float32, non_blocking=non_blocking)


def _apply_overrides(cfg: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    out = copy.deepcopy(cfg)
    out.setdefault("experiment", {})
    out.setdefault("data", {})
    out.setdefault("objective", {})
    out.setdefault("optim", {})
    out.setdefault("device", {})

    if args.epochs is not None:
        out["optim"]["epochs"] = int(args.epochs)
    if args.batch_size is not None:
        out["optim"]["batch_size"] = int(args.batch_size)
    if args.lr is not None:
        out["optim"]["lr"] = float(args.lr)
    if args.lambda_sigreg is not None:
        out["objective"]["lambda_sigreg"] = float(args.lambda_sigreg)
    if args.seed is not None:
        out["experiment"]["seed"] = int(args.seed)
    if args.device is not None:
        out["device"]["prefer"] = args.device
    if args.shard_dir is not None:
        out["data"]["shard_dir"] = args.shard_dir
        out["data"]["norm_stats_path"] = str(Path(args.shard_dir) / "norm_stats.json")
    if args.eurosat_root is not None:
        out["data"]["root"] = args.eurosat_root
    if args.output_dir is not None:
        out["experiment"]["output_dir"] = args.output_dir
    if args.dry_run:
        out["optim"]["epochs"] = 1
    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Econ-JEPA SSL models (LeJEPA / MAE).")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file.")
    parser.add_argument("--epochs", type=int, default=None, help="Override optim.epochs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override optim.batch_size.")
    parser.add_argument("--lr", type=float, default=None, help="Override optim.lr.")
    parser.add_argument(
        "--lambda-sigreg",
        type=float,
        default=None,
        help="Override objective.lambda_sigreg (use 0.0 for Naive JEPA ablation).",
    )
    parser.add_argument(
        "--grad-accum-steps",
        type=int,
        default=1,
        help="Gradient accumulation steps (default 1).",
    )
    parser.add_argument("--seed", type=int, default=None, help="Override experiment.seed.")
    parser.add_argument(
        "--device",
        type=str,
        choices=["auto", "cuda", "mps", "cpu"],
        default=None,
        help="Override target device.",
    )
    parser.add_argument("--shard-dir", type=str, default=None, help="Override DHS shard dir.")
    parser.add_argument("--eurosat-root", type=str, default=None, help="Override EuroSAT root.")
    parser.add_argument("--output-dir", type=str, default=None, help="Override run output dir.")
    parser.add_argument(
        "--save-every-epochs",
        type=int,
        default=None,
        help="Override logging.save_every_epochs (e.g. 5 on Colab/Kaggle).",
    )
    parser.add_argument(
        "--sync-dir",
        type=str,
        default=None,
        help="Optional persistent dir (e.g. Drive) to atomically mirror checkpoints & metrics.",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Checkpoint path to resume from, or 'auto' for <output_dir>/last.pt (or sync_dir).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run 2 batches for 1 epoch to verify wiring, collapse logging, and checkpointing.",
    )
    parser.add_argument(
        "--disable-download",
        action="store_true",
        help="Disable automatic dataset downloads (for offline testing).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.grad_accum_steps < 1:
        raise ValueError(f"--grad-accum-steps must be >= 1, got {args.grad_accum_steps}.")

    raw_cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    cfg = _apply_overrides(raw_cfg, args)

    exp_cfg = cfg["experiment"]
    optim_cfg = cfg["optim"]
    obj_cfg = cfg["objective"]
    log_cfg = cfg.get("logging", {})

    obj_name = str(obj_cfg.get("name", "lejepa")).lower()
    lambda_sigreg = float(obj_cfg.get("lambda_sigreg", 0.05))
    grad_accum = int(args.grad_accum_steps)

    if grad_accum > 1 and obj_name == "lejepa" and lambda_sigreg > 0.0:
        print(
            "[warn] grad_accum_steps > 1 with LeJEPA (lambda_sigreg > 0): plain gradient "
            "accumulation does NOT enlarge SIGReg's in-batch N. Prefer a single larger "
            "micro-batch when VRAM permits.",
            file=sys.stderr,
        )

    seed = int(exp_cfg.get("seed", 42))
    seed_everything(seed)

    prefer_device = cfg.get("device", {}).get("prefer")
    device_cfg = get_device_config(prefer_device)
    output_dir = Path(exp_cfg.get("output_dir", "runs/default"))
    output_dir.mkdir(parents=True, exist_ok=True)

    train_loader, data_meta = build_dataloaders(
        cfg, device_cfg, disable_download=args.disable_download
    )

    model = _build_model(cfg).to(device_cfg.device)
    weight_decay = float(optim_cfg.get("weight_decay", 0.05))
    peak_lr = float(optim_cfg.get("lr", 3e-4))
    betas = tuple(float(b) for b in optim_cfg.get("betas", [0.9, 0.999]))
    eps = float(optim_cfg.get("eps", 1e-8))
    grad_clip = float(optim_cfg.get("grad_clip", 1.0))
    warmup_frac = float(optim_cfg.get("warmup_frac", 0.05))
    epochs = int(optim_cfg.get("epochs", 200))
    batch_size = int(optim_cfg.get("batch_size", 256))
    save_every_epochs = int(
        args.save_every_epochs
        if args.save_every_epochs is not None
        else log_cfg.get("save_every_epochs", 20)
    )
    sync_dir = Path(args.sync_dir) if args.sync_dir is not None else None
    if sync_dir is not None:
        sync_dir.mkdir(parents=True, exist_ok=True)
    erank_every_steps = int(log_cfg.get("erank_every_steps", 0))

    use_fused = device_cfg.device_type == "cuda"
    optimizer = torch.optim.AdamW(
        model.param_groups(weight_decay=weight_decay),
        lr=peak_lr,
        betas=betas,
        eps=eps,
        fused=use_fused,
    )
    scaler = device_cfg.make_grad_scaler()

    steps_per_epoch = max(1, math.ceil(len(train_loader) / grad_accum))
    if args.dry_run:
        steps_per_epoch = max(1, math.ceil(min(2, len(train_loader)) / grad_accum))
    total_steps = max(1, epochs * steps_per_epoch)

    start_epoch = 0
    global_step = 0
    best_loss = float("inf")

    # Resolve optional resume checkpoint.
    resume_path: Path | None = None
    if args.resume is not None:
        if args.resume == "auto":
            candidate = output_dir / "last.pt"
            if candidate.is_file():
                resume_path = candidate
            elif sync_dir is not None and (sync_dir / "last.pt").is_file():
                resume_path = sync_dir / "last.pt"
        else:
            candidate = Path(args.resume)
            if not candidate.is_file():
                raise FileNotFoundError(f"Resume checkpoint not found: {candidate}")
            resume_path = candidate

    if resume_path is not None:
        ckpt = torch.load(resume_path, map_location=device_cfg.device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        if device_cfg.use_grad_scaler and ckpt.get("scaler_state") is not None:
            scaler.load_state_dict(ckpt["scaler_state"])
        start_epoch = int(ckpt.get("epoch", -1)) + 1
        global_step = int(ckpt.get("global_step", 0))
        best_loss = float(ckpt.get("best_loss", float("inf")))
        _restore_rng_state(ckpt.get("rng_state"))
        print(
            f"[resume] Loaded {resume_path} -> start_epoch={start_epoch}, "
            f"global_step={global_step}"
        )

    header = {
        "config": cfg,
        "objective": obj_name,
        "lambda_sigreg": lambda_sigreg if obj_name == "lejepa" else None,
        "split_hash": data_meta.get("split_hash"),
        "norm_stats_hash": data_meta.get("norm_stats_hash"),
        "n_train": data_meta.get("n_train"),
        "device_cfg": {
            "device_type": device_cfg.device_type,
            "amp_enabled": device_cfg.amp_enabled,
            "amp_dtype": str(device_cfg.amp_dtype),
            "use_grad_scaler": device_cfg.use_grad_scaler,
            "num_workers": device_cfg.num_workers,
            "pin_memory": device_cfg.pin_memory,
            "fused_adamw": use_fused,
        },
        "n_params_total": sum(p.numel() for p in model.parameters()),
        "n_params_encoder": sum(p.numel() for p in model.encoder.parameters()),
    }

    buffer = RollingFeatureBuffer(max_size=2048, feature_dim=model.encoder.embed_dim)
    non_blocking = device_cfg.device_type == "cuda"

    def _save_checkpoint(path: Path, epoch_idx: int) -> None:
        payload = {
            "model_state": model.state_dict(),
            "encoder_state": model.encoder.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scaler_state": scaler.state_dict() if device_cfg.use_grad_scaler else None,
            "epoch": int(epoch_idx),
            "global_step": int(global_step),
            "best_loss": float(best_loss),
            "config": cfg,
            "split_hash": data_meta.get("split_hash"),
            "norm_stats_hash": data_meta.get("norm_stats_hash"),
            "rng_state": _capture_rng_state(),
        }
        _atomic_torch_save(payload, path)
        if sync_dir is not None and path.parent.resolve() != sync_dir.resolve():
            _atomic_sync_file(path, sync_dir)

    with JSONLLogger(output_dir, header=header) as logger:
        if start_epoch >= epochs:
            print(
                f"[done] Checkpoint already at epoch {start_epoch}/{epochs}; nothing left to run."
            )
            return

        for epoch in range(start_epoch, epochs):
            model.train()
            ep_start = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)

            loss_sum = 0.0
            pred_sum = 0.0
            sigreg_sum = 0.0
            last_patch_tokens: torch.Tensor | None = None
            last_reg_tokens: torch.Tensor | None = None
            n_batches = 0
            n_samples = 0
            lr_now = peak_lr

            for batch_idx, batch in enumerate(train_loader):
                if args.dry_run and batch_idx >= 2:
                    break

                lr_now = _compute_lr(global_step, total_steps, peak_lr, warmup_frac)
                for pg in optimizer.param_groups:
                    pg["lr"] = lr_now

                inputs = _move_views_to_device(batch["image"], device_cfg.device, non_blocking)
                if isinstance(inputs, dict):
                    cur_bsz = inputs["globals"][0].shape[0]
                elif isinstance(inputs, list):
                    cur_bsz = inputs[0].shape[0]
                else:
                    cur_bsz = inputs.shape[0]

                with device_cfg.autocast_context():
                    out = model(inputs)
                    loss = out["loss"]

                if not torch.isfinite(loss):
                    raise RuntimeError(
                        f"Non-finite loss at epoch={epoch} step={global_step}: {loss}"
                    )

                scaled_loss = loss / float(grad_accum)
                if device_cfg.use_grad_scaler:
                    scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()

                is_step_boundary = (
                    ((batch_idx + 1) % grad_accum == 0)
                    or (batch_idx + 1 == len(train_loader))
                    or (args.dry_run and batch_idx + 1 >= 2)
                )
                if is_step_boundary:
                    if device_cfg.use_grad_scaler:
                        old_scale = scaler.get_scale()
                        scaler.unscale_(optimizer)
                        if grad_clip > 0.0:
                            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                        scaler.step(optimizer)
                        scaler.update()
                        stepped = scaler.get_scale() >= old_scale
                    else:
                        if grad_clip > 0.0:
                            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                        optimizer.step()
                        stepped = True

                    optimizer.zero_grad(set_to_none=True)
                    if stepped:
                        global_step += 1

                # Accumulate detached scalars without per-batch MPS sync stalls.
                loss_sum += float(loss.detach().item())
                if obj_name == "lejepa":
                    pred_sum += float(out["pred_loss"].detach().item())
                    sigreg_sum += float(out["sigreg_loss"].detach().item())
                    h_feat = out["h_global"].detach()
                    p_tok = out.get("patch_tokens_global")
                    r_tok = out.get("reg_global")
                else:
                    p_tok = out.get("patch_tokens")
                    h_feat = p_tok.detach().mean(dim=1)
                    r_tok = out.get("register_tokens")

                if p_tok is not None:
                    last_patch_tokens = p_tok.detach().to(device="cpu", dtype=torch.float32)
                if r_tok is not None and r_tok.numel() > 0:
                    last_reg_tokens = r_tok.detach().to(device="cpu", dtype=torch.float32)

                buffer.update(h_feat)
                n_batches += 1
                n_samples += cur_bsz

                if (
                    erank_every_steps > 0
                    and global_step > 0
                    and global_step % erank_every_steps == 0
                    and is_step_boundary
                    and len(buffer) >= 2
                ):
                    step_diag = compute_collapse_metrics(
                        buffer.get(),
                        register_tokens=last_reg_tokens,
                        patch_tokens=last_patch_tokens,
                    )
                    logger.log({"event": "step_diag", **step_diag}, step=global_step)

            ep_time = max(1e-6, time.perf_counter() - ep_start)
            avg_loss = loss_sum / max(1, n_batches)
            avg_pred = pred_sum / max(1, n_batches) if obj_name == "lejepa" else avg_loss
            avg_sigreg = sigreg_sum / max(1, n_batches) if obj_name == "lejepa" else 0.0
            img_per_s = n_samples / ep_time

            diag = (
                compute_collapse_metrics(
                    buffer.get(),
                    register_tokens=last_reg_tokens,
                    patch_tokens=last_patch_tokens,
                )
                if len(buffer) >= 2
                else {}
            )

            mem_stats = log_memory_stats(device_cfg)
            lr_logged = optimizer.param_groups[0]["lr"]

            metrics: dict[str, Any] = {
                "event": "epoch",
                "epoch": epoch,
                "loss": avg_loss,
                "pred": avg_pred,
                "pred_loss": avg_pred,
                "sigreg": avg_sigreg,
                "sigreg_loss": avg_sigreg,
                "lr": lr_logged,
                "batch_size": batch_size,
                "grad_accum_steps": grad_accum,
                "n_samples": n_samples,
                "epoch_sec": ep_time,
                "img_per_s": img_per_s,
                **diag,
                **mem_stats,
            }
            if "cos_sim_rand" in diag:
                metrics["cos_sim"] = diag["cos_sim_rand"]
            logger.log(metrics, step=global_step)
            if sync_dir is not None and output_dir.resolve() != sync_dir.resolve():
                _atomic_sync_file(logger.path, sync_dir)

            warns = diag.get("warnings", [])
            warn_str = f" warns={len(warns)}" if warns else ""
            reg_ratio = diag.get("reg_to_patch_norm_ratio", float("nan"))
            print(
                f"ep={epoch:03d}/{epochs:03d} step={global_step:05d} "
                f"loss={avg_loss:.4f} pred={avg_pred:.4f} sigreg={avg_sigreg:.4f} "
                f"std={diag.get('std_mean', float('nan')):.3f} "
                f"eRank={diag.get('effective_rank', float('nan')):.1f} "
                f"cos={diag.get('cos_sim_rand', float('nan')):.3f} "
                f"reg/p={reg_ratio:.2f} "
                f"lr={lr_now:.2e} {img_per_s:.0f}img/s{warn_str}"
            )

            # Save atomic checkpoints.
            if avg_loss < best_loss:
                best_loss = avg_loss
                _save_checkpoint(output_dir / "best.pt", epoch)
            _save_checkpoint(output_dir / "last.pt", epoch)
            if save_every_epochs > 0 and (epoch + 1) % save_every_epochs == 0:
                _save_checkpoint(output_dir / f"epoch_{epoch + 1:03d}.pt", epoch)


if __name__ == "__main__":
    main()
