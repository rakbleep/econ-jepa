"""Device selection, AMP rules, DataLoader defaults, and memory telemetry."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from typing import Any

import torch


@dataclass(frozen=True)
class DeviceConfig:
    """Resolved execution and DataLoader settings for the target accelerator."""

    device: torch.device
    device_type: str
    amp_enabled: bool
    amp_dtype: torch.dtype
    use_grad_scaler: bool
    num_workers: int
    pin_memory: bool
    persistent_workers: bool

    def make_grad_scaler(self) -> torch.amp.GradScaler:
        """Create a matching GradScaler (disabled on MPS/CPU)."""
        return torch.amp.GradScaler(self.device_type, enabled=self.use_grad_scaler)

    def autocast_context(self):
        """Return the configured autocast context manager."""
        return torch.amp.autocast(
            device_type=self.device_type,
            dtype=self.amp_dtype,
            enabled=self.amp_enabled,
        )

    def dataloader_kwargs(self) -> dict[str, Any]:
        """Return platform-safe DataLoader keyword arguments."""
        return {
            "num_workers": self.num_workers,
            "pin_memory": self.pin_memory,
            "persistent_workers": self.persistent_workers and self.num_workers > 0,
        }


def _resolve_device_type(prefer: str | None = None) -> str:
    if prefer is not None:
        normalized = prefer.strip().lower()
        if normalized == "auto":
            prefer = None
        elif normalized == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("Requested device 'cuda', but CUDA is not available.")
            return "cuda"
        elif normalized == "mps":
            if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
                raise RuntimeError("Requested device 'mps', but MPS is not available.")
            return "mps"
        elif normalized == "cpu":
            return "cpu"
        else:
            raise ValueError(
                f"Unsupported device preference: {prefer!r} (use cuda, mps, cpu, or auto)"
            )

    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def get_device_config(prefer: str | None = None) -> DeviceConfig:
    """Resolve Econ-JEPA runtime rules for CUDA (T4), MPS (M2), or CPU.

    Rules:
    - ``cuda`` (Colab/Kaggle T4): ``fp16`` autocast + ``GradScaler`` (NO ``bfloat16``),
      ``num_workers=2``, ``pin_memory=True``, ``persistent_workers=True``.
    - ``mps`` (Apple M2): ``fp32`` (no autocast, no GradScaler), ``num_workers=0``,
      ``pin_memory=False``, ``persistent_workers=False``.
    - ``cpu``: ``fp32``, ``num_workers=0``, ``pin_memory=False``, ``persistent_workers=False``.
    """
    device_type = _resolve_device_type(prefer)
    device = torch.device(device_type)

    if device_type == "cuda":
        return DeviceConfig(
            device=device,
            device_type="cuda",
            amp_enabled=True,
            amp_dtype=torch.float16,
            use_grad_scaler=True,
            num_workers=2,
            pin_memory=True,
            persistent_workers=True,
        )

    if device_type == "mps":
        return DeviceConfig(
            device=device,
            device_type="mps",
            amp_enabled=False,
            amp_dtype=torch.float32,
            use_grad_scaler=False,
            num_workers=0,
            pin_memory=False,
            persistent_workers=False,
        )

    return DeviceConfig(
        device=device,
        device_type="cpu",
        amp_enabled=False,
        amp_dtype=torch.float32,
        use_grad_scaler=False,
        num_workers=0,
        pin_memory=False,
        persistent_workers=False,
    )


def _read_macos_swap_mb() -> dict[str, float]:
    """Query macOS swap usage safely via sysctl; returns empty dict on failure."""
    try:
        out = subprocess.check_output(
            ["sysctl", "-n", "vm.swapusage"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2.0,
        ).strip()
    except Exception:
        return {}

    parsed: dict[str, float] = {}
    for key in ("total", "used", "free"):
        marker = f"{key} ="
        if marker in out:
            tail = out.split(marker, 1)[1].strip().split()[0]
            if tail.endswith("M"):
                try:
                    parsed[f"swap_{key}_mb"] = float(tail[:-1])
                except ValueError:
                    pass
            elif tail.endswith("G"):
                try:
                    parsed[f"swap_{key}_mb"] = float(tail[:-1]) * 1024.0
                except ValueError:
                    pass
    return parsed


def log_memory_stats(device_cfg: DeviceConfig) -> dict[str, float]:
    """Return a lightweight dict of accelerator memory stats (in MiB)."""
    mib = 1024.0 * 1024.0
    stats: dict[str, float] = {}

    if device_cfg.device_type == "cuda" and torch.cuda.is_available():
        stats["cuda_allocated_mb"] = torch.cuda.memory_allocated(device_cfg.device) / mib
        stats["cuda_reserved_mb"] = torch.cuda.memory_reserved(device_cfg.device) / mib
        stats["cuda_max_allocated_mb"] = torch.cuda.max_memory_allocated(device_cfg.device) / mib
        return stats

    if device_cfg.device_type == "mps" and hasattr(torch, "mps"):
        if hasattr(torch.mps, "current_allocated_memory"):
            try:
                stats["mps_allocated_mb"] = torch.mps.current_allocated_memory() / mib
            except Exception:
                pass
        if hasattr(torch.mps, "driver_allocated_memory"):
            try:
                stats["mps_driver_mb"] = torch.mps.driver_allocated_memory() / mib
            except Exception:
                pass
        stats.update(_read_macos_swap_mb())
        return stats

    return stats
