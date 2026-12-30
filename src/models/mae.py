"""Masked Autoencoder (MAE) baseline reusing the exact modernized ViT-Tiny encoder."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.vit_tiny import RMSNorm, RotaryEmbedding2D, TransformerBlock, ViTTiny


class MAE(nn.Module):
    """Lightweight MAE wrapper over ``ViTTiny`` with shared real 2D RoPE."""

    def __init__(
        self,
        encoder: ViTTiny,
        mask_ratio: float = 0.75,
        decoder_dim: int = 96,
        decoder_depth: int = 2,
        decoder_num_heads: int = 4,
        decoder_mlp_hidden_dim: int = 256,
        norm_pix_loss: bool = False,
        norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if not (0.0 < mask_ratio < 1.0):
            raise ValueError(f"mask_ratio must be in (0, 1), got {mask_ratio}")
        if decoder_dim % decoder_num_heads != 0:
            raise ValueError(
                f"decoder_dim ({decoder_dim}) must be divisible by "
                f"decoder_num_heads ({decoder_num_heads})"
            )
        dec_head_dim = decoder_dim // decoder_num_heads
        if dec_head_dim % 4 != 0:
            raise ValueError(
                f"Decoder head_dim ({dec_head_dim}) must be divisible by 4 for 2D RoPE."
            )

        self.encoder = encoder
        self.mask_ratio = float(mask_ratio)
        self.decoder_dim = int(decoder_dim)
        self.decoder_depth = int(decoder_depth)
        self.decoder_num_heads = int(decoder_num_heads)
        self.norm_pix_loss = bool(norm_pix_loss)
        self.patch_size = int(encoder.patch_size)
        self.in_chans = int(encoder.in_chans)

        self.enc_to_dec = nn.Linear(encoder.embed_dim, self.decoder_dim, bias=True)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, self.decoder_dim))
        nn.init.trunc_normal_(self.mask_token, std=0.02)

        rope_base = getattr(encoder, "rope_base", 10000.0)
        qk_norm = getattr(encoder, "qk_norm", True)
        self.decoder_rope = RotaryEmbedding2D(dec_head_dim, base=rope_base)
        self.decoder_blocks = nn.ModuleList(
            [
                TransformerBlock(
                    dim=self.decoder_dim,
                    num_heads=self.decoder_num_heads,
                    mlp_hidden_dim=int(decoder_mlp_hidden_dim),
                    qk_norm=bool(qk_norm),
                    norm_eps=norm_eps,
                )
                for _ in range(self.decoder_depth)
            ]
        )
        self.decoder_norm = RMSNorm(self.decoder_dim, eps=norm_eps)
        patch_dim = self.patch_size * self.patch_size * self.in_chans
        self.decoder_pred = nn.Linear(self.decoder_dim, patch_dim, bias=True)

    def patchify(self, x: torch.Tensor) -> torch.Tensor:
        """Convert ``(B, C, H, W)`` into ``(B, H_p * W_p, P * P * C)``."""
        if x.ndim != 4:
            raise ValueError(f"Expected 4D (B, C, H, W) tensor, got shape {tuple(x.shape)}")
        b, c, h, w = x.shape
        p = self.patch_size
        if h % p != 0 or w % p != 0:
            raise ValueError(f"Input spatial shape ({h}, {w}) not divisible by patch_size {p}")
        gh, gw = h // p, w // p
        patches = x.reshape(b, c, gh, p, gw, p).permute(0, 2, 4, 3, 5, 1)
        return patches.reshape(b, gh * gw, p * p * c)

    def unpatchify(
        self,
        patches: torch.Tensor,
        grid_h: int,
        grid_w: int,
    ) -> torch.Tensor:
        """Convert ``(B, grid_h * grid_w, P * P * C)`` back to ``(B, C, H, W)``."""
        b, n, patch_dim = patches.shape
        p = self.patch_size
        c = self.in_chans
        if n != grid_h * grid_w:
            raise ValueError(f"Patch count ({n}) != grid_h * grid_w ({grid_h * grid_w})")
        if patch_dim != p * p * c:
            raise ValueError(f"Patch dim ({patch_dim}) != P*P*C ({p * p * c})")
        x = patches.reshape(b, grid_h, grid_w, p, p, c).permute(0, 5, 1, 3, 2, 4)
        return x.reshape(b, c, grid_h * p, grid_w * p)

    def _sample_mask_indices(
        self,
        batch_size: int,
        num_patches: int,
        device: torch.device,
        mask_indices: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return strictly disjoint ``(vis_idx, mask_idx)`` tensors of int64 indices."""
        if mask_indices is None:
            n_keep = max(1, int(round(num_patches * (1.0 - self.mask_ratio))))
            if n_keep >= num_patches:
                n_keep = num_patches - 1
            noise = torch.rand((batch_size, num_patches), device=device)
            ids_shuffle = torch.argsort(noise, dim=1)
            vis_idx = ids_shuffle[:, :n_keep].contiguous()
            mask_idx = ids_shuffle[:, n_keep:].contiguous()
            return vis_idx, mask_idx

        mi = mask_indices.to(device=device)
        if mi.ndim != 2 or mi.shape[0] != batch_size:
            raise ValueError(
                f"mask_indices must have shape ({batch_size}, K), got {tuple(mi.shape)}"
            )
        if mi.dtype == torch.bool:
            if mi.shape[1] != num_patches:
                raise ValueError(
                    f"Boolean mask_indices width ({mi.shape[1]}) != num_patches ({num_patches})"
                )
            vis_rows: list[torch.Tensor] = []
            mask_rows: list[torch.Tensor] = []
            for b in range(batch_size):
                m_row = torch.nonzero(mi[b], as_tuple=False).squeeze(-1)
                v_row = torch.nonzero(~mi[b], as_tuple=False).squeeze(-1)
                vis_rows.append(v_row)
                mask_rows.append(m_row)
            vis_idx = torch.stack(vis_rows, dim=0).to(dtype=torch.int64)
            mask_idx = torch.stack(mask_rows, dim=0).to(dtype=torch.int64)
            return vis_idx, mask_idx

        mask_idx = mi.to(dtype=torch.int64)
        is_masked = torch.zeros((batch_size, num_patches), device=device, dtype=torch.bool)
        is_masked.scatter_(1, mask_idx, True)
        if not torch.all(is_masked.sum(dim=1) == mask_idx.shape[1]):
            raise ValueError("mask_indices must not contain duplicate indices within a row.")
        counts = (~is_masked).sum(dim=1)
        if not torch.all(counts == counts[0]):
            raise ValueError("All samples in batch must share the same number of visible patches.")
        n_keep = int(counts[0].item())
        all_idx = torch.arange(num_patches, device=device, dtype=torch.int64).unsqueeze(0)
        all_idx = all_idx.expand(batch_size, -1)
        vis_idx = all_idx[~is_masked].reshape(batch_size, n_keep).contiguous()
        return vis_idx, mask_idx

    @staticmethod
    def _idx_to_coords(indices: torch.Tensor, grid_w: int) -> torch.Tensor:
        y = torch.div(indices, grid_w, rounding_mode="floor")
        x = indices % grid_w
        return torch.stack((y, x), dim=-1)

    def forward(
        self,
        x: torch.Tensor,
        mask_indices: torch.Tensor | None = None,
        return_recon: bool = False,
    ) -> dict[str, Any]:
        if x.ndim != 4:
            raise ValueError(f"Expected 4D (B, C, H, W) tensor, got shape {tuple(x.shape)}")
        b, _, h, w = x.shape
        p = self.patch_size
        if h % p != 0 or w % p != 0:
            raise ValueError(f"Input shape ({h}, {w}) must be divisible by patch_size {p}")
        grid_h, grid_w = h // p, w // p
        num_patches = grid_h * grid_w

        vis_idx, mask_idx = self._sample_mask_indices(
            batch_size=b,
            num_patches=num_patches,
            device=x.device,
            mask_indices=mask_indices,
        )
        n_vis = vis_idx.shape[1]
        n_mask = mask_idx.shape[1]

        # Encode ONLY visible patches: masked pixels never enter the encoder.
        enc_out = self.encoder.forward_tokens(x, patch_indices=vis_idx)
        vis_patch_tokens = enc_out["patch_tokens"]
        register_tokens = enc_out["register_tokens"]

        # Project visible tokens to decoder dim and append shared mask tokens.
        vis_dec = self.enc_to_dec(vis_patch_tokens)
        mask_dec = self.mask_token.expand(b, n_mask, -1).to(dtype=vis_dec.dtype)
        dec_tokens = torch.cat([vis_dec, mask_dec], dim=1)

        # Shared real 2D RoPE coordinates matching exact (y, x) grid positions.
        all_idx = torch.cat([vis_idx, mask_idx], dim=1)
        all_coords = self._idx_to_coords(all_idx, grid_w=grid_w)
        cos, sin = self.decoder_rope.get_cos_sin(
            grid_h=grid_h,
            grid_w=grid_w,
            coords=all_coords,
            device=x.device,
            dtype=dec_tokens.dtype,
        )

        for block in self.decoder_blocks:
            dec_tokens, _ = block(dec_tokens, rope_cos=cos, rope_sin=sin)
        dec_tokens = self.decoder_norm(dec_tokens)
        pred_all = self.decoder_pred(dec_tokens)
        pred_masked = pred_all[:, n_vis:, :]

        # Target patches gathered strictly over masked positions (in fp32).
        target_patches = self.patchify(x)
        gather_idx = mask_idx.unsqueeze(-1).expand(-1, -1, target_patches.shape[-1])
        target_masked = torch.gather(target_patches, dim=1, index=gather_idx)

        ac_device = x.device.type if x.device.type in ("cuda", "cpu") else "cpu"
        with torch.amp.autocast(device_type=ac_device, enabled=False):
            pred_f = pred_masked.float()
            tgt_f = target_masked.float()
            if self.norm_pix_loss:
                mean = tgt_f.mean(dim=-1, keepdim=True)
                var = tgt_f.var(dim=-1, keepdim=True, unbiased=False)
                tgt_f = (tgt_f - mean) / torch.sqrt(var + 1e-6)
            loss = F.mse_loss(pred_f, tgt_f)

        if not torch.isfinite(loss):
            raise RuntimeError(f"MAE loss is non-finite: {loss}")

        out: dict[str, Any] = {
            "loss": loss,
            "n_visible": int(n_vis),
            "n_masked": int(n_mask),
            "vis_idx": vis_idx,
            "mask_idx": mask_idx,
            "patch_tokens": vis_patch_tokens,
            "register_tokens": register_tokens,
        }

        if return_recon:
            recon_patches = target_patches.to(dtype=pred_masked.dtype).clone()
            recon_patches.scatter_(1, gather_idx, pred_masked)
            out["pred_masked"] = pred_masked
            out["recon"] = self.unpatchify(recon_patches, grid_h=grid_h, grid_w=grid_w)

        return out

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Return backbone mean-pooled patch tokens (B, D), excluding registers."""
        return self.encoder(x)

    def param_groups(self, weight_decay: float = 0.05) -> list[dict[str, Any]]:
        """Decoupled WD groups: wd=0 on 1D norms, biases, register/mask tokens."""
        decay: list[nn.Parameter] = []
        no_decay: list[nn.Parameter] = []
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if (
                param.ndim < 2
                or name.endswith(".bias")
                or "register_tokens" in name
                or "mask_token" in name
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
    ) -> MAE:
        if encoder is None:
            encoder = ViTTiny.from_config(cfg)
        obj = cfg.get("objective", {})
        dec_dim = int(obj.get("decoder_dim", 96))
        dec_heads = int(obj.get("decoder_num_heads", 4))
        dec_mlp = int(obj.get("decoder_mlp_hidden_dim", int(round(dec_dim * 8 / 3 / 32)) * 32))
        return cls(
            encoder=encoder,
            mask_ratio=float(obj.get("mask_ratio", 0.75)),
            decoder_dim=dec_dim,
            decoder_depth=int(obj.get("decoder_depth", 2)),
            decoder_num_heads=dec_heads,
            decoder_mlp_hidden_dim=dec_mlp,
            norm_pix_loss=bool(obj.get("norm_pix_loss", False)),
        )
