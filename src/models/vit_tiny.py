"""Modernized ViT-Tiny backbone with RMSNorm, SwiGLU, QK-Norm, real 2D RoPE, and registers.

Designed to run natively on both Apple Silicon (MPS, fp32) and NVIDIA GPUs (CUDA, fp16 AMP):
- Uses strictly real ``cos``/``sin`` 2D Rotary Position Embeddings (no complex tensors).
- Keeps variance computation inside ``RMSNorm`` in ``fp32`` for numerical stability under AMP.
- Never rotates register tokens and always excludes them from mean-pooled image representations.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization with fp32-safe variance under autocast."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        input_dtype = x.dtype
        x_f32 = x.float()
        rms = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f32 * rms).to(input_dtype) * self.weight


def _rotate_half_1d(u: Tensor) -> Tensor:
    """Rotate paired halves ``(u1, u2) -> (-u2, u1)`` using real tensor ops only."""
    u1, u2 = u.chunk(2, dim=-1)
    return torch.cat((-u2, u1), dim=-1)


def _rotate_half_2d(u: Tensor) -> Tensor:
    """Apply 1D ``rotate_half`` independently to the ``y`` and ``x`` halves of ``head_dim``."""
    u_y, u_x = u.chunk(2, dim=-1)
    return torch.cat((_rotate_half_1d(u_y), _rotate_half_1d(u_x)), dim=-1)


def apply_rope_2d(
    q: Tensor,
    k: Tensor,
    cos: Tensor,
    sin: Tensor,
) -> tuple[Tensor, Tensor]:
    """Apply real-valued 2D RoPE to patch tokens while leaving trailing registers unrotated.

    Args:
        q: Query tensor of shape ``(B, H, L, head_dim)`` where ``L = K + R``.
        k: Key tensor of shape ``(B, H, L, head_dim)`` where ``L = K + R``.
        cos: Cosine frequencies of shape ``(1 or B, 1, K, head_dim)``.
        sin: Sine frequencies of shape ``(1 or B, 1, K, head_dim)``.
    """
    n_patch = cos.shape[2]
    seq_len = q.shape[2]
    if n_patch > seq_len:
        raise ValueError(
            f"RoPE length ({n_patch}) exceeds sequence length ({seq_len})."
        )

    cos_t = cos.to(device=q.device, dtype=q.dtype)
    sin_t = sin.to(device=q.device, dtype=q.dtype)

    q_patch = q[:, :, :n_patch, :]
    k_patch = k[:, :, :n_patch, :]

    q_rot = (q_patch * cos_t) + (_rotate_half_2d(q_patch) * sin_t)
    k_rot = (k_patch * cos_t) + (_rotate_half_2d(k_patch) * sin_t)

    if n_patch == seq_len:
        return q_rot, k_rot

    q_out = torch.cat((q_rot, q[:, :, n_patch:, :]), dim=2)
    k_out = torch.cat((k_rot, k[:, :, n_patch:, :]), dim=2)
    return q_out, k_out


class RotaryEmbedding2D(nn.Module):
    """Strictly real-valued 2D Rotary Position Embedding (MPS- and CUDA-native)."""

    def __init__(self, head_dim: int, base: float = 10000.0) -> None:
        super().__init__()
        if head_dim % 4 != 0:
            raise ValueError(
                f"2D RoPE requires head_dim divisible by 4, got {head_dim}."
            )
        self.head_dim = head_dim
        self.base = float(base)
        quarter = head_dim // 4
        inv_freq = 1.0 / (
            self.base ** (torch.arange(0, quarter, dtype=torch.float32) / float(quarter))
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def get_cos_sin(
        self,
        grid_h: int,
        grid_w: int,
        coords: Tensor | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Compute ``(cos, sin)`` frequencies for a full grid or explicit ``(y, x)`` coords.

        Args:
            grid_h: Patch grid height ``H_p``.
            grid_w: Patch grid width ``W_p``.
            coords: Optional integer tensor of shape ``(B, K, 2)`` holding ``(y, x)`` positions.
            device: Target device (defaults to ``self.inv_freq.device``).
            dtype: Target floating dtype (defaults to ``torch.float32``).

        Returns:
            Tuple ``(cos, sin)`` each of shape ``(B, 1, K, head_dim)`` when ``coords`` is passed,
            otherwise ``(1, 1, grid_h * grid_w, head_dim)``.
        """
        target_device = device if device is not None else self.inv_freq.device
        target_dtype = dtype if dtype is not None else torch.float32
        inv_freq = self.inv_freq.to(device=target_device, dtype=torch.float32)

        if coords is not None:
            if coords.ndim != 3 or coords.shape[-1] != 2:
                raise ValueError(
                    f"coords must have shape (B, K, 2), got {tuple(coords.shape)}."
                )
            y = coords[..., 0].to(device=target_device, dtype=torch.float32)
            x = coords[..., 1].to(device=target_device, dtype=torch.float32)
            # (B, K, quarter) -> duplicate pairs for rotate_half within each axis half
            ang_y = y.unsqueeze(-1) * inv_freq
            ang_x = x.unsqueeze(-1) * inv_freq
            angles = torch.cat((ang_y, ang_y, ang_x, ang_x), dim=-1)  # (B, K, head_dim)
            cos = torch.cos(angles).unsqueeze(1).to(dtype=target_dtype)
            sin = torch.sin(angles).unsqueeze(1).to(dtype=target_dtype)
            return cos, sin

        ys = torch.arange(grid_h, device=target_device, dtype=torch.float32)
        xs = torch.arange(grid_w, device=target_device, dtype=torch.float32)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        flat_y = grid_y.reshape(-1)  # (H_p * W_p,)
        flat_x = grid_x.reshape(-1)
        ang_y = flat_y.unsqueeze(-1) * inv_freq
        ang_x = flat_x.unsqueeze(-1) * inv_freq
        angles = torch.cat((ang_y, ang_y, ang_x, ang_x), dim=-1)  # (H_p * W_p, head_dim)
        cos = torch.cos(angles).view(1, 1, grid_h * grid_w, self.head_dim).to(dtype=target_dtype)
        sin = torch.sin(angles).view(1, 1, grid_h * grid_w, self.head_dim).to(dtype=target_dtype)
        return cos, sin


class SwiGLU(nn.Module):
    """Bias-free SwiGLU feed-forward network."""

    def __init__(self, dim: int, hidden_dim: int = 512, bias: bool = False) -> None:
        super().__init__()
        self.w_gate = nn.Linear(dim, hidden_dim, bias=bias)
        self.w_up = nn.Linear(dim, hidden_dim, bias=bias)
        self.w_down = nn.Linear(hidden_dim, dim, bias=bias)

    def forward(self, x: Tensor) -> Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class Attention(nn.Module):
    """Multi-head self-attention with optional per-head QK-Norm and real 2D RoPE."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        qk_norm: bool = True,
        norm_eps: float = 1e-6,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads}).")
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.qk_norm = qk_norm
        self.attn_drop = float(attn_drop)

        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.proj_drop = nn.Dropout(proj_drop) if proj_drop > 0.0 else nn.Identity()

        if qk_norm:
            self.q_norm: nn.Module = RMSNorm(self.head_dim, eps=norm_eps)
            self.k_norm: nn.Module = RMSNorm(self.head_dim, eps=norm_eps)
        else:
            self.q_norm = nn.Identity()
            self.k_norm = nn.Identity()

    def forward(
        self,
        x: Tensor,
        rope_cos: Tensor | None = None,
        rope_sin: Tensor | None = None,
        return_attn: bool = False,
    ) -> tuple[Tensor, Tensor | None]:
        bsz, seq_len, dim = x.shape
        qkv = self.qkv(x).reshape(bsz, seq_len, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B, H, L, hd)
        q, k, v = qkv.unbind(0)

        # Apply per-head QK-Norm BEFORE 2D RoPE.
        q = self.q_norm(q)
        k = self.k_norm(k)

        if rope_cos is not None and rope_sin is not None:
            q, k = apply_rope_2d(q, k, rope_cos, rope_sin)

        attn_probs: Tensor | None = None
        if return_attn:
            q_f32 = q.float()
            k_f32 = k.float()
            scores = torch.matmul(q_f32, k_f32.transpose(-2, -1)) * self.scale
            attn_probs = torch.softmax(scores, dim=-1)
            attn_w = attn_probs.to(dtype=v.dtype)
            if self.training and self.attn_drop > 0.0:
                attn_w = F.dropout(attn_w, p=self.attn_drop, training=True)
            out = torch.matmul(attn_w, v)
        else:
            drop_p = self.attn_drop if self.training else 0.0
            out = F.scaled_dot_product_attention(q, k, v, dropout_p=drop_p)

        out = out.transpose(1, 2).reshape(bsz, seq_len, dim)
        out = self.proj_drop(self.proj(out))
        return out, attn_probs


class TransformerBlock(nn.Module):
    """Pre-RMSNorm Transformer block with Attention + SwiGLU FFN."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_hidden_dim: int = 512,
        qk_norm: bool = True,
        norm_eps: float = 1e-6,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm1 = RMSNorm(dim, eps=norm_eps)
        self.attn = Attention(
            dim=dim,
            num_heads=num_heads,
            qk_norm=qk_norm,
            norm_eps=norm_eps,
            attn_drop=attn_drop,
            proj_drop=proj_drop,
        )
        self.norm2 = RMSNorm(dim, eps=norm_eps)
        self.mlp = SwiGLU(dim=dim, hidden_dim=mlp_hidden_dim, bias=False)

    def forward(
        self,
        x: Tensor,
        rope_cos: Tensor | None = None,
        rope_sin: Tensor | None = None,
        return_attn: bool = False,
    ) -> tuple[Tensor, Tensor | None]:
        attn_out, attn_probs = self.attn(
            self.norm1(x),
            rope_cos=rope_cos,
            rope_sin=rope_sin,
            return_attn=return_attn,
        )
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x, attn_probs


class ViTTiny(nn.Module):
    """Modernized ViT-Tiny encoder (~2.76M params at d=192, L=6, H=4, p=8, in_chans=8)."""

    def __init__(
        self,
        in_chans: int = 8,
        patch_size: int = 8,
        embed_dim: int = 192,
        depth: int = 6,
        num_heads: int = 4,
        mlp_hidden_dim: int = 512,
        num_registers: int = 4,
        norm_eps: float = 1e-6,
        qk_norm: bool = True,
        rope_base: float = 10000.0,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ) -> None:
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(
                f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})."
            )
        head_dim = embed_dim // num_heads
        if head_dim % 4 != 0:
            raise ValueError(
                f"2D RoPE requires head_dim divisible by 4, got {head_dim}."
            )

        self.in_chans = in_chans
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.depth = depth
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.mlp_hidden_dim = mlp_hidden_dim
        self.num_registers = num_registers
        self.qk_norm = bool(qk_norm)
        self.rope_base = float(rope_base)

        self.patch_embed = nn.Conv2d(
            in_chans,
            embed_dim,
            kernel_size=patch_size,
            stride=patch_size,
            bias=False,
        )
        self.rope = RotaryEmbedding2D(head_dim=head_dim, base=rope_base)

        if num_registers > 0:
            self.register_tokens: nn.Parameter | None = nn.Parameter(
                torch.zeros(1, num_registers, embed_dim)
            )
        else:
            self.register_tokens = None

        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    dim=embed_dim,
                    num_heads=num_heads,
                    mlp_hidden_dim=mlp_hidden_dim,
                    qk_norm=qk_norm,
                    norm_eps=norm_eps,
                    attn_drop=attn_drop,
                    proj_drop=proj_drop,
                )
                for _ in range(depth)
            ]
        )
        self.norm = RMSNorm(embed_dim, eps=norm_eps)
        self._init_weights()

    def _init_weights(self) -> None:
        # Patch projection: Xavier uniform matching Linear patchifiers.
        nn.init.xavier_uniform_(self.patch_embed.weight)
        if self.register_tokens is not None:
            nn.init.trunc_normal_(self.register_tokens, std=0.02)

        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, RMSNorm):
                nn.init.ones_(module.weight)

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> ViTTiny:
        """Instantiate ``ViTTiny`` from a loaded YAML experiment config dict."""
        m = cfg.get("model", {})
        d = cfg.get("data", {})
        return cls(
            in_chans=int(d.get("in_chans", 8)),
            patch_size=int(m.get("patch_size", 8)),
            embed_dim=int(m.get("embed_dim", 192)),
            depth=int(m.get("depth", 6)),
            num_heads=int(m.get("num_heads", 4)),
            mlp_hidden_dim=int(m.get("mlp_hidden_dim", 512)),
            num_registers=int(m.get("num_registers", 4)),
            norm_eps=float(m.get("norm_eps", 1e-6)),
            qk_norm=bool(m.get("qk_norm", True)),
            rope_base=float(m.get("rope_base", 10000.0)),
            attn_drop=float(m.get("attn_drop", 0.0)),
            proj_drop=float(m.get("proj_drop", 0.0)),
        )

    def _embed_patches(self, x: Tensor) -> tuple[Tensor, int, int]:
        if x.ndim != 4:
            raise ValueError(f"Expected 4D image tensor (B, C, H, W), got {tuple(x.shape)}.")
        _, chans, height, width = x.shape
        if chans != self.in_chans:
            raise ValueError(f"Expected {self.in_chans} input channels, got {chans}.")
        if height % self.patch_size != 0 or width % self.patch_size != 0:
            raise ValueError(
                f"Image size ({height}, {width}) must be divisible by patch_size "
                f"({self.patch_size})."
            )
        tokens = self.patch_embed(x)  # (B, D, H_p, W_p)
        grid_h, grid_w = tokens.shape[2], tokens.shape[3]
        tokens = tokens.flatten(2).transpose(1, 2)  # (B, H_p*W_p, D)
        return tokens, grid_h, grid_w

    def forward_tokens(
        self,
        x: Tensor,
        patch_indices: Tensor | None = None,
        return_attn: bool = False,
    ) -> dict[str, Any]:
        """Encode image patches (optionally restricted to ``patch_indices``) and registers.

        Args:
            x: Input image tensor ``(B, C, H, W)``.
            patch_indices: Optional ``(B, K)`` ``int64`` flat patch indices into
                ``[0, H_p * W_p)``. Gathering happens immediately after patch embedding so
                masked patches never enter attention.
            return_attn: If ``True``, collects fp32 attention maps from every block.

        Returns:
            Dict with ``patch_tokens`` ``(B, K, D)``, ``register_tokens`` ``(B, R, D)``,
            ``grid_size`` ``(H_p, W_p)``, and optionally ``attentions``.
        """
        tokens, grid_h, grid_w = self._embed_patches(x)
        bsz = tokens.shape[0]
        coords: Tensor | None = None

        if patch_indices is not None:
            if patch_indices.ndim != 2 or patch_indices.shape[0] != bsz:
                raise ValueError(
                    f"patch_indices must have shape ({bsz}, K), got {tuple(patch_indices.shape)}."
                )
            idx = patch_indices.to(device=tokens.device, dtype=torch.long)
            n_total = grid_h * grid_w
            if (idx < 0).any() or (idx >= n_total).any():
                raise ValueError(
                    f"patch_indices values must be in [0, {n_total})."
                )
            gather_idx = idx.unsqueeze(-1).expand(-1, -1, self.embed_dim)
            tokens = torch.gather(tokens, dim=1, index=gather_idx)
            coord_y = idx // grid_w
            coord_x = idx % grid_w
            coords = torch.stack((coord_y, coord_x), dim=-1)  # (B, K, 2)

        n_patch = tokens.shape[1]
        rope_cos, rope_sin = self.rope.get_cos_sin(
            grid_h=grid_h,
            grid_w=grid_w,
            coords=coords,
            device=tokens.device,
            dtype=tokens.dtype,
        )

        # Append unrotated register tokens strictly AFTER patch tokens.
        if self.register_tokens is not None:
            regs = self.register_tokens.expand(bsz, -1, -1).to(
                device=tokens.device, dtype=tokens.dtype
            )
            hidden = torch.cat((tokens, regs), dim=1)
        else:
            hidden = tokens

        attentions: list[Tensor] | None = [] if return_attn else None
        for block in self.blocks:
            hidden, attn_probs = block(
                hidden,
                rope_cos=rope_cos,
                rope_sin=rope_sin,
                return_attn=return_attn,
            )
            if attentions is not None and attn_probs is not None:
                attentions.append(attn_probs)

        hidden = self.norm(hidden)
        patch_tokens = hidden[:, :n_patch, :]
        reg_tokens = hidden[:, n_patch:, :]

        output: dict[str, Any] = {
            "patch_tokens": patch_tokens,
            "register_tokens": reg_tokens,
            "grid_size": (grid_h, grid_w),
        }
        if attentions is not None:
            output["attentions"] = attentions
        return output

    def forward(self, x: Tensor) -> Tensor:
        """Return mean-pooled ``patch_tokens`` ``(B, D)`` (excluding register tokens)."""
        tokens = self.forward_tokens(x)["patch_tokens"]
        return tokens.mean(dim=1)

    def param_groups(self, weight_decay: float = 0.05) -> list[dict[str, Any]]:
        """Split parameters into decayed 2D+ weights and non-decayed norms/biases/registers."""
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
