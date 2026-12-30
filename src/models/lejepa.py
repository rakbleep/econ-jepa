"""LeJEPA with Sketched Isotropic Gaussian Regularization (SIGReg)."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.vit_tiny import ViTTiny


class SIGReg(nn.Module):
    """Epps-Pulley empirical characteristic function test over random 1D slices.

    Computes the B-scaled test statistic purely in real ``float32`` arithmetic
    (no complex tensors, 100% MPS-safe) with autocast disabled:

        SIGReg_B(Z) = (B / M) * sum_m 2 * integral_0^{t_max}
            | (1/B) sum_n exp(i t <a_m, z_n>) - exp(-t^2 / 2) |^2 exp(-t^2 / 2) dt

    Under true isotropic Gaussian Z ~ N(0, I_d), E[SIGReg_B] ~= 1.05 (constant
    across batch size B). Under collapsed Z = 0, SIGReg_B ~= 0.402 * B.
    """

    def __init__(
        self,
        num_slices: int = 512,
        num_knots: int = 17,
        t_max: float = 3.0,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        if num_slices < 1:
            raise ValueError(f"num_slices must be >= 1, got {num_slices}")
        if num_knots < 2:
            raise ValueError(f"num_knots must be >= 2, got {num_knots}")
        if t_max <= 0.0:
            raise ValueError(f"t_max must be > 0, got {t_max}")

        self.num_slices = int(num_slices)
        self.num_knots = int(num_knots)
        self.t_max = float(t_max)
        self.eps = float(eps)

        t = torch.linspace(0.0, self.t_max, self.num_knots, dtype=torch.float32)
        dt = self.t_max / (self.num_knots - 1)
        trap_w = torch.full_like(t, dt)
        trap_w[0] *= 0.5
        trap_w[-1] *= 0.5
        phi = torch.exp(-0.5 * t * t)
        weights = trap_w * phi

        self.register_buffer("t_knots", t, persistent=False)
        self.register_buffer("phi_target", phi, persistent=False)
        self.register_buffer("quad_weights", weights, persistent=False)

    def forward(
        self,
        x: torch.Tensor,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        if x.ndim != 2:
            raise ValueError(f"SIGReg expects 2D (B, D) tensor, got shape {tuple(x.shape)}")
        batch_size, dim = x.shape
        if batch_size < 2:
            raise ValueError(f"SIGReg requires batch_size >= 2, got {batch_size}")

        # Strict fp32 island: never run cos/sin/exp or ECF reductions in fp16/bf16.
        ac_device = x.device.type if x.device.type in ("cuda", "cpu", "mps") else "cpu"
        with torch.amp.autocast(device_type=ac_device, enabled=False):
            z = x.to(dtype=torch.float32)
            if generator is not None and generator.device != z.device:
                slices = torch.randn(
                    (dim, self.num_slices),
                    device=generator.device,
                    dtype=torch.float32,
                    generator=generator,
                ).to(device=z.device)
            else:
                slices = torch.randn(
                    (dim, self.num_slices),
                    device=z.device,
                    dtype=torch.float32,
                    generator=generator,
                )
            slices = slices / slices.norm(dim=0, keepdim=True).clamp_min(self.eps)

            t = self.t_knots.to(device=z.device, dtype=torch.float32)
            phi = self.phi_target.to(device=z.device, dtype=torch.float32)
            weights = self.quad_weights.to(device=z.device, dtype=torch.float32)

            # (B, M) -> (B, M, K)
            proj = z @ slices
            angles = proj.unsqueeze(-1) * t
            cos_mean = torch.cos(angles).mean(dim=0)
            sin_mean = torch.sin(angles).mean(dim=0)

            err_sq = (cos_mean - phi).square() + sin_mean.square()
            # Factor 2.0 accounts for even symmetry of |ECF(t) - phi(t)|^2 w(t).
            integral_per_slice = 2.0 * (err_sq * weights).sum(dim=-1)
            stat = float(batch_size) * integral_per_slice.mean()

        if not torch.isfinite(stat):
            raise RuntimeError(f"SIGReg produced non-finite value: {stat}")
        return stat


class LeJEPA(nn.Module):
    """Multi-view LeJEPA wrapping a shared ``ViTTiny`` encoder + ``SIGReg``.

    Uses a lightweight 2-layer MLP projector with **no trailing RMSNorm** so
    projected embeddings can freely zero-center to match N(0, I).
    """

    def __init__(
        self,
        encoder: ViTTiny,
        lambda_sigreg: float = 0.05,
        proj_dim: int | None = None,
        proj_hidden_dim: int = 384,
        use_projector: bool = True,
        num_slices: int = 512,
        num_knots: int = 17,
        t_max: float = 3.0,
    ) -> None:
        super().__init__()
        if lambda_sigreg < 0.0:
            raise ValueError(f"lambda_sigreg must be >= 0, got {lambda_sigreg}")

        self.encoder = encoder
        self.lambda_sigreg = float(lambda_sigreg)
        self.embed_dim = encoder.embed_dim
        self.use_projector = bool(use_projector) and (proj_dim != 0)

        if self.use_projector:
            out_dim = self.embed_dim if proj_dim is None else int(proj_dim)
            # Bias-enabled MLP with NO trailing norm so outputs can freely center.
            self.projector: nn.Module = nn.Sequential(
                nn.Linear(self.embed_dim, int(proj_hidden_dim), bias=True),
                nn.GELU(),
                nn.Linear(int(proj_hidden_dim), out_dim, bias=True),
            )
            self.proj_dim = out_dim
        else:
            self.projector = nn.Identity()
            self.proj_dim = self.embed_dim

        self.sigreg = SIGReg(
            num_slices=num_slices,
            num_knots=num_knots,
            t_max=t_max,
        )

    def _encode_view(
        self,
        view: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.encoder.forward_tokens(view)
        patch_tokens = out["patch_tokens"]
        register_tokens = out["register_tokens"]
        # Mean-pool patch tokens only (exclude unrotated register tokens).
        h = patch_tokens.mean(dim=1)
        z = self.projector(h)
        return h, z, register_tokens, patch_tokens

    def forward(
        self,
        views: dict[str, list[torch.Tensor]] | list[torch.Tensor],
        return_embeddings: bool = False,
    ) -> dict[str, torch.Tensor]:
        if isinstance(views, dict):
            global_views = list(views.get("globals", []))
            local_views = list(views.get("locals", []))
        else:
            global_views = list(views)
            local_views = []

        if not global_views:
            raise ValueError("LeJEPA.forward requires at least 1 global view.")

        h_globals: list[torch.Tensor] = []
        z_globals: list[torch.Tensor] = []
        reg_global: torch.Tensor | None = None
        patch_tokens_global: torch.Tensor | None = None

        for i, gv in enumerate(global_views):
            h_v, z_v, r_v, pt_v = self._encode_view(gv)
            h_globals.append(h_v)
            z_globals.append(z_v)
            if i == 0:
                reg_global = r_v
                patch_tokens_global = pt_v

        z_locals: list[torch.Tensor] = []
        for lv in local_views:
            _, z_v, _, _ = self._encode_view(lv)
            z_locals.append(z_v)

        all_z = z_globals + z_locals

        # Target center computed across global views (in fp32 for loss stability).
        ac_device = all_z[0].device.type if all_z[0].device.type in ("cuda", "cpu") else "cpu"
        with torch.amp.autocast(device_type=ac_device, enabled=False):
            z_center = torch.stack([z.float() for z in z_globals], dim=0).mean(dim=0)
            pred_terms = [F.mse_loss(z.float(), z_center) for z in all_z]
            pred_loss = torch.stack(pred_terms).mean()

        # SIGReg computed PER VIEW over B distinct images (never flattened V*B).
        if self.lambda_sigreg == 0.0:
            # Naive JEPA (lambda=0): log exact SIGReg without attaching gradients.
            with torch.no_grad():
                sigreg_terms = [self.sigreg(z.detach()) for z in all_z]
                sigreg_loss = torch.stack(sigreg_terms).mean()
            total_loss = pred_loss
        else:
            sigreg_terms = [self.sigreg(z) for z in all_z]
            sigreg_loss = torch.stack(sigreg_terms).mean()
            total_loss = pred_loss + self.lambda_sigreg * sigreg_loss

        if not torch.isfinite(total_loss):
            raise RuntimeError(
                f"LeJEPA loss is non-finite: total={total_loss}, "
                f"pred={pred_loss}, sigreg={sigreg_loss}"
            )

        h0 = h_globals[0]
        z0 = z_globals[0]
        assert reg_global is not None
        assert patch_tokens_global is not None
        r0 = reg_global
        pt0 = patch_tokens_global
        if not return_embeddings:
            h0 = h0.detach()
            z0 = z0.detach()
            r0 = r0.detach()
            pt0 = pt0.detach()

        return {
            "loss": total_loss,
            "pred_loss": pred_loss,
            "sigreg_loss": sigreg_loss,
            "h_global": h0,
            "z_global": z0,
            "reg_global": r0,
            "patch_tokens_global": pt0,
        }

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Return backbone mean-pooled patch tokens (B, D), excluding registers."""
        return self.encoder(x)

    def param_groups(self, weight_decay: float = 0.05) -> list[dict[str, Any]]:
        """Decoupled WD groups: wd=0 on 1D norms, biases, and register tokens."""
        decay: list[nn.Parameter] = []
        no_decay: list[nn.Parameter] = []
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if (
                param.ndim < 2
                or name.endswith(".bias")
                or "register_tokens" in name
                or "norm" in name.lower()
            ):
                no_decay.append(param)
            else:
                decay.append(param)
        return [
            {"params": decay, "weight_decay": float(weight_decay)},
            {"params": no_decay, "weight_decay": 0.0},
        ]

    @classmethod
    def from_config(
        cls,
        cfg: dict[str, Any],
        encoder: ViTTiny | None = None,
    ) -> LeJEPA:
        if encoder is None:
            encoder = ViTTiny.from_config(cfg)
        obj = cfg.get("objective", {})
        return cls(
            encoder=encoder,
            lambda_sigreg=float(obj.get("lambda_sigreg", 0.05)),
            proj_dim=obj.get("proj_dim", None),
            proj_hidden_dim=int(obj.get("proj_hidden_dim", encoder.embed_dim * 2)),
            use_projector=bool(obj.get("use_projector", True)),
            num_slices=int(obj.get("sigreg_slices", 512)),
            num_knots=int(obj.get("sigreg_knots", 17)),
            t_max=float(obj.get("sigreg_t_max", 3.0)),
        )
