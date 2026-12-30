"""Physically valid multispectral satellite augmentations and normalization."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn.functional as F

from src.data.splits import NTL_CHANNEL_IDX


def _as_channel_tensor(
    values: Sequence[float] | torch.Tensor | float,
    num_channels: int,
    device: torch.device,
) -> torch.Tensor:
    if isinstance(values, torch.Tensor):
        t = values.to(device=device, dtype=torch.float32)
    else:
        t = torch.as_tensor(values, device=device, dtype=torch.float32)
    if t.ndim == 0:
        return t.expand(num_channels)
    if t.shape != (num_channels,):
        raise ValueError(
            f"Expected scalar or shape ({num_channels},) for stats, got {tuple(t.shape)}"
        )
    return t


def normalize_with_stats(
    x: torch.Tensor,
    mean: Sequence[float] | torch.Tensor | float,
    std: Sequence[float] | torch.Tensor | float,
    clip_bounds: tuple[float, float] | tuple[Sequence[float], Sequence[float]] | None = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Standardize a ``(C, H, W)`` or ``(B, C, H, W)`` tensor in float32.

    Clamps standard deviations below by ``eps`` and optionally applies scalar or
    per-channel clipping *after* standardization.
    """
    if x.ndim not in (3, 4):
        raise ValueError(f"Expected 3D (C,H,W) or 4D (B,C,H,W) tensor, got shape {tuple(x.shape)}")

    out = x.to(dtype=torch.float32)
    c_dim = 0 if out.ndim == 3 else 1
    num_channels = out.shape[c_dim]
    view_shape = (num_channels, 1, 1) if out.ndim == 3 else (1, num_channels, 1, 1)

    mean_t = _as_channel_tensor(mean, num_channels, out.device).view(view_shape)
    std_t = _as_channel_tensor(std, num_channels, out.device).clamp_min(eps).view(view_shape)
    out = (out - mean_t) / std_t

    if clip_bounds is not None:
        lo, hi = clip_bounds
        if isinstance(lo, (int, float)) and isinstance(hi, (int, float)):
            out = out.clamp(min=float(lo), max=float(hi))
        else:
            lo_t = _as_channel_tensor(lo, num_channels, out.device).view(view_shape)
            hi_t = _as_channel_tensor(hi, num_channels, out.device).view(view_shape)
            out = torch.max(torch.min(out, hi_t), lo_t)
    return out


def apply_ntl_dropout(
    x: torch.Tensor,
    p: float = 0.35,
    ntl_channel: int = NTL_CHANNEL_IDX,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Clone ``x`` and zero ``ntl_channel`` independently per sample with probability ``p``.

    Supports ``(C, H, W)`` and ``(B, C, H, W)``. Leaves bands other than
    ``ntl_channel`` completely untouched. When applied after train-country
    standardization, setting the channel to ``0.0`` acts as mean-imputation
    masking (not ``log1p(0)`` darkness). No-op clone when ``C <= ntl_channel``
    or ``p == 0.0``.
    """
    if not (0.0 <= p <= 1.0):
        raise ValueError(f"p must be in [0, 1], got {p}")
    if x.ndim not in (3, 4):
        raise ValueError(f"Expected 3D or 4D tensor, got shape {tuple(x.shape)}")

    out = x.clone()
    c_dim = 0 if out.ndim == 3 else 1
    if out.shape[c_dim] <= ntl_channel or p == 0.0:
        return out

    if out.ndim == 3:
        if p == 1.0 or float(torch.rand((), generator=generator).item()) < p:
            out[ntl_channel].zero_()
        return out

    batch_size = out.shape[0]
    if p == 1.0:
        out[:, ntl_channel].zero_()
    else:
        mask = torch.rand((batch_size,), device=out.device, generator=generator) < p
        if mask.any():
            out[mask, ntl_channel] = 0.0
    return out


def _random_d4_geom(
    x: torch.Tensor,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Apply random flips and 90-degree rotations (valid nadir D4 symmetries)."""
    if float(torch.rand((), generator=generator).item()) < 0.5:
        x = torch.flip(x, dims=(-1,))
    if float(torch.rand((), generator=generator).item()) < 0.5:
        x = torch.flip(x, dims=(-2,))
    k = int(torch.randint(0, 4, (1,), generator=generator).item())
    if k > 0:
        x = torch.rot90(x, k=k, dims=(-2, -1))
    return x


def _random_resized_crop_tensor(
    x: torch.Tensor,
    size: int,
    scale: tuple[float, float],
    aspect_ratio: tuple[float, float] = (0.75, 4.0 / 3.0),
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Pure-tensor random resized crop working on any channel count C."""
    _, h, w = x.shape
    area = float(h * w)
    log_ratio_lo = math.log(aspect_ratio[0])
    log_ratio_hi = math.log(aspect_ratio[1])

    crop_h, crop_w = h, w
    found = False
    for _ in range(10):
        target_area = area * (
            scale[0] + (scale[1] - scale[0]) * float(torch.rand((), generator=generator).item())
        )
        ratio = math.exp(
            log_ratio_lo
            + (log_ratio_hi - log_ratio_lo) * float(torch.rand((), generator=generator).item())
        )
        cw = int(round(math.sqrt(target_area * ratio)))
        ch = int(round(math.sqrt(target_area / ratio)))
        if 1 <= cw <= w and 1 <= ch <= h:
            crop_h, crop_w = ch, cw
            found = True
            break

    if not found:
        # Fallback to largest feasible square-ish crop matching min/max aspect bounds.
        in_ratio = w / h
        if in_ratio < aspect_ratio[0]:
            crop_w = w
            crop_h = max(1, int(round(w / aspect_ratio[0])))
        elif in_ratio > aspect_ratio[1]:
            crop_h = h
            crop_w = max(1, int(round(h * aspect_ratio[1])))
        else:
            crop_h, crop_w = h, w

    top = (
        0
        if h == crop_h
        else int(torch.randint(0, h - crop_h + 1, (1,), generator=generator).item())
    )
    left = (
        0
        if w == crop_w
        else int(torch.randint(0, w - crop_w + 1, (1,), generator=generator).item())
    )

    patch = x[:, top : top + crop_h, left : left + crop_w]
    if crop_h != size or crop_w != size:
        patch = F.interpolate(
            patch.unsqueeze(0),
            size=(size, size),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)
    return patch.contiguous()


class SatelliteBasicTransform:
    """Flips + 90-degree rotations + optional nightlights dropout (for MAE/baselines).

    Avoids physically invalid color jitter across NIR/SWIR/Thermal/Nightlights.
    """

    def __init__(
        self,
        img_size: int | None = None,
        ntl_dropout_p: float = 0.35,
        ntl_channel: int = NTL_CHANNEL_IDX,
        generator: torch.Generator | None = None,
    ) -> None:
        self.img_size = img_size
        self.ntl_dropout_p = ntl_dropout_p
        self.ntl_channel = ntl_channel
        self.generator = generator

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"Expected (C, H, W) tensor, got {tuple(x.shape)}")
        out = x.to(dtype=torch.float32)
        if self.img_size is not None and (
            out.shape[1] != self.img_size or out.shape[2] != self.img_size
        ):
            out = F.interpolate(
                out.unsqueeze(0),
                size=(self.img_size, self.img_size),
                mode="bilinear",
                align_corners=False,
            ).squeeze(0)
        out = _random_d4_geom(out, generator=self.generator)
        if self.ntl_dropout_p > 0.0:
            out = apply_ntl_dropout(
                out,
                p=self.ntl_dropout_p,
                ntl_channel=self.ntl_channel,
                generator=self.generator,
            )
        return out.contiguous()


class SatelliteMultiCropTransform:
    """Multi-view global/local crops tuned for DHS jitter and nadir satellite bands.

    Uses larger overlapping global crops ``(0.55, 1.0)`` and moderate local crops
    ``(0.30, 0.55)`` with flips + 90-degree rotations and NO color jitter.
    """

    def __init__(
        self,
        n_global: int = 2,
        n_local: int = 4,
        global_size: int = 96,
        local_size: int = 48,
        global_scale: tuple[float, float] = (0.55, 1.0),
        local_scale: tuple[float, float] = (0.30, 0.55),
        aspect_ratio: tuple[float, float] = (0.75, 4.0 / 3.0),
        ntl_dropout_p: float = 0.35,
        ntl_channel: int = NTL_CHANNEL_IDX,
        drop_per_view: bool = True,
        generator: torch.Generator | None = None,
    ) -> None:
        self.n_global = n_global
        self.n_local = n_local
        self.global_size = global_size
        self.local_size = local_size
        self.global_scale = global_scale
        self.local_scale = local_scale
        self.aspect_ratio = aspect_ratio
        self.ntl_dropout_p = ntl_dropout_p
        self.ntl_channel = ntl_channel
        self.drop_per_view = drop_per_view
        self.generator = generator

    def _make_view(self, x: torch.Tensor, size: int, scale: tuple[float, float]) -> torch.Tensor:
        view = _random_resized_crop_tensor(
            x,
            size=size,
            scale=scale,
            aspect_ratio=self.aspect_ratio,
            generator=self.generator,
        )
        view = _random_d4_geom(view, generator=self.generator)
        if self.drop_per_view and self.ntl_dropout_p > 0.0:
            view = apply_ntl_dropout(
                view,
                p=self.ntl_dropout_p,
                ntl_channel=self.ntl_channel,
                generator=self.generator,
            )
        return view.contiguous()

    def __call__(self, x: torch.Tensor) -> dict[str, list[torch.Tensor]]:
        if x.ndim != 3:
            raise ValueError(f"Expected (C, H, W) tensor, got {tuple(x.shape)}")
        base = x.to(dtype=torch.float32)
        if not self.drop_per_view and self.ntl_dropout_p > 0.0:
            base = apply_ntl_dropout(
                base,
                p=self.ntl_dropout_p,
                ntl_channel=self.ntl_channel,
                generator=self.generator,
            )
        globals_list = [
            self._make_view(base, self.global_size, self.global_scale)
            for _ in range(self.n_global)
        ]
        locals_list = [
            self._make_view(base, self.local_size, self.local_scale)
            for _ in range(self.n_local)
        ]
        return {"globals": globals_list, "locals": locals_list}


class SatelliteEvalTransform:
    """Deterministic float32 pass-through with optional bilinear resize."""

    def __init__(self, img_size: int | None = None) -> None:
        self.img_size = img_size

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"Expected (C, H, W) tensor, got {tuple(x.shape)}")
        out = x.to(dtype=torch.float32)
        if self.img_size is not None and (
            out.shape[1] != self.img_size or out.shape[2] != self.img_size
        ):
            out = F.interpolate(
                out.unsqueeze(0),
                size=(self.img_size, self.img_size),
                mode="bilinear",
                align_corners=False,
            ).squeeze(0)
        return out.contiguous()
