"""Live collapse diagnostics and rolling feature buffer for Econ-JEPA.

All statistics and SVD operations run strictly on CPU ``float32`` to avoid
MPS/fp16 linear-algebra precision quirks and CUDA sync overhead.
"""

from __future__ import annotations

from collections import deque
from typing import Any

import torch


class RollingFeatureBuffer:
    """CPU ``float32`` FIFO buffer for rolling pooled embeddings.

    Enables effective-rank (``eRank``) and covariance diagnostics over
    ``N >= 1,024`` vectors instead of a single small batch where
    ``max_rank = N - 1 < D``.
    """

    def __init__(self, max_size: int = 2048, feature_dim: int | None = None) -> None:
        if max_size < 2:
            raise ValueError(f"max_size must be >= 2, got {max_size}.")
        if feature_dim is not None and feature_dim < 1:
            raise ValueError(f"feature_dim must be >= 1, got {feature_dim}.")
        self.max_size = int(max_size)
        self.feature_dim = int(feature_dim) if feature_dim is not None else None
        self._chunks: deque[torch.Tensor] = deque()
        self._size = 0

    def update(self, feats: torch.Tensor) -> None:
        """Append a detached ``(B, D)`` batch and evict oldest rows past ``max_size``."""
        if feats.ndim != 2:
            raise ValueError(f"Expected 2D tensor (B, D), got shape {tuple(feats.shape)}.")
        b, d = feats.shape
        if b == 0:
            return
        if self.feature_dim is None:
            self.feature_dim = int(d)
        elif d != self.feature_dim:
            raise ValueError(
                f"Feature dim mismatch: buffer expects {self.feature_dim}, got {d}."
            )

        cpu_feats = feats.detach().to(device="cpu", dtype=torch.float32).contiguous()
        if b >= self.max_size:
            self._chunks.clear()
            self._chunks.append(cpu_feats[-self.max_size :].clone())
            self._size = self.max_size
            return

        self._chunks.append(cpu_feats)
        self._size += b

        while self._size > self.max_size and self._chunks:
            overflow = self._size - self.max_size
            head = self._chunks[0]
            if head.shape[0] <= overflow:
                self._chunks.popleft()
                self._size -= head.shape[0]
            else:
                self._chunks[0] = head[overflow:].contiguous()
                self._size -= overflow

    def get(self) -> torch.Tensor:
        """Return stacked ``(N, D)`` CPU ``float32`` tensor."""
        if self._size == 0:
            raise ValueError("RollingFeatureBuffer is empty.")
        if len(self._chunks) == 1:
            return self._chunks[0]
        return torch.cat(list(self._chunks), dim=0)

    def clear(self) -> None:
        """Remove all stored feature rows."""
        self._chunks.clear()
        self._size = 0

    def __len__(self) -> int:
        return self._size


def _compute_effective_rank(z_centered: torch.Tensor) -> float:
    """Compute Roy-Vetterli effective rank ``exp(H(sigma / sum(sigma)))``."""
    sigma = torch.linalg.svdvals(z_centered)
    s_sum = float(sigma.sum().item())
    if s_sum <= 1e-12:
        return 1.0
    probs = sigma / s_sum
    probs = probs[probs > 1e-12]
    if probs.numel() == 0:
        return 1.0
    entropy = float((-(probs * probs.log()).sum()).item())
    return float(torch.exp(torch.tensor(entropy, dtype=torch.float64)).item())


def _compute_cov_offdiag_energy(z_centered: torch.Tensor, std: torch.Tensor) -> float:
    """Compute mean squared off-diagonal correlation across active dimensions."""
    d = z_centered.shape[1]
    if d < 2:
        return 0.0
    active = std > 1e-6
    m = int(active.sum().item())
    if m < 2:
        # Constant / collapsed representation: report saturated correlation without NaN.
        return 1.0
    z_std = z_centered[:, active] / std[active].unsqueeze(0)
    n = z_std.shape[0]
    cov = (z_std.T @ z_std) / float(n)
    off_diag = cov - torch.diag(torch.diag(cov))
    return float((off_diag.square().sum() / float(m * (m - 1))).item())


def _compute_rand_cosine_sim(z: torch.Tensor, max_samples: int = 512) -> float:
    """Compute mean off-diagonal cosine similarity across distinct rows."""
    n = z.shape[0]
    if n > max_samples:
        gen = torch.Generator(device="cpu").manual_seed(0)
        idx = torch.randperm(n, generator=gen)[:max_samples]
        z_sub = z[idx]
    else:
        z_sub = z

    norms = z_sub.norm(dim=-1)
    if float(norms.max().item()) <= 1e-8:
        # All-zero constant vectors are completely collapsed.
        return 1.0

    z_norm = z_sub / norms.clamp_min(1e-8).unsqueeze(-1)
    sim = z_norm @ z_norm.T
    k = sim.shape[0]
    mask = ~torch.eye(k, dtype=torch.bool)
    return float(sim[mask].mean().item())


def compute_collapse_metrics(
    embeddings: torch.Tensor,
    register_tokens: torch.Tensor | None = None,
    patch_tokens: torch.Tensor | None = None,
    prefix: str = "",
    min_std_warn: float = 0.05,
    min_erank_warn: float = 2.0,
    max_cos_warn: float = 0.70,
    compute_svd: bool = True,
) -> dict[str, Any]:
    """Compute representation collapse diagnostics on CPU ``float32``.

    Args:
        embeddings: ``(N, D)`` pooled patch representations (registers excluded).
        register_tokens: Optional ``(B, R, D)`` unrotated register tokens to
            monitor register-to-patch norm absorption ratio.
        patch_tokens: Optional ``(B, K, D)`` unpooled patch tokens. When both
            ``register_tokens`` and ``patch_tokens`` are provided, computes
            ``mean(||reg||_2 over B,R) / max(mean(||patch_tok||_2 over B,K), 1e-8)``
            (strictly per-token patch L2 norm, NOT norm of the mean-pooled
            vector). When ``patch_tokens`` is ``None``, falls back to mean row
            norm of ``embeddings`` (pooled patch representations).
        prefix: Optional string prepended to every returned dict key.
        min_std_warn: Collapse warning threshold on ``std_mean``.
        min_erank_warn: Collapse warning threshold on ``effective_rank``.
        max_cos_warn: Collapse warning threshold on ``cos_sim_rand``.
        compute_svd: If ``False``, skips SVD and sets ``effective_rank`` to ``None``.
    """
    if embeddings.ndim != 2:
        raise ValueError(
            f"Expected 2D embeddings (N, D), got shape {tuple(embeddings.shape)}."
        )
    n, d = embeddings.shape
    if n < 2:
        raise ValueError(f"Need at least N >= 2 embeddings for diagnostics, got N={n}.")

    z = embeddings.detach().to(device="cpu", dtype=torch.float32)
    warnings: list[str] = []

    if not bool(torch.isfinite(z).all().item()):
        warnings.append("nonfinite_embeddings")
        raw: dict[str, Any] = {
            "n_samples": int(n),
            "feature_dim": int(d),
            "std_mean": float("nan"),
            "std_min": float("nan"),
            "frac_dims_lt_005": float("nan"),
            "frac_dims_lt_001": float("nan"),
            "effective_rank": float("nan") if compute_svd else None,
            "effective_rank_ratio": float("nan") if compute_svd else None,
            "erank_low_n_warning": bool(n < d),
            "cov_offdiag_energy": float("nan"),
            "cos_sim_rand": float("nan"),
            "warnings": warnings,
            "is_collapsed": True,
        }
        if prefix:
            return {f"{prefix}{k}": v for k, v in raw.items()}
        return raw

    std = z.std(dim=0, correction=0)
    std_mean = float(std.mean().item())
    std_min = float(std.min().item())
    frac_lt_005 = float((std < 0.05).float().mean().item())
    frac_lt_001 = float((std < 0.01).float().mean().item())

    z_centered = z - z.mean(dim=0, keepdim=True)
    cov_offdiag = _compute_cov_offdiag_energy(z_centered, std)
    cos_rand = _compute_rand_cosine_sim(z)

    erank_low_n = bool(n < d)
    if compute_svd:
        erank = _compute_effective_rank(z_centered)
        max_rank = max(1, min(n - 1, d))
        erank_ratio: float | None = float(erank / float(max_rank))
    else:
        erank = None
        erank_ratio = None

    if std_mean < min_std_warn:
        warnings.append(f"low_std_mean ({std_mean:.4f} < {min_std_warn})")
    if erank is not None and erank < min_erank_warn:
        warnings.append(f"low_effective_rank ({erank:.2f} < {min_erank_warn})")
    if cos_rand > max_cos_warn:
        warnings.append(f"high_cos_sim_rand ({cos_rand:.4f} > {max_cos_warn})")
    if erank_low_n:
        warnings.append(f"erank_low_n (N={n} < D={d}; max_rank={max(1, n - 1)})")

    is_collapsed = (
        std_mean < min_std_warn
        or (erank is not None and erank < min_erank_warn)
        or cos_rand > max_cos_warn
    )

    metrics: dict[str, Any] = {
        "n_samples": int(n),
        "feature_dim": int(d),
        "std_mean": std_mean,
        "std_min": std_min,
        "frac_dims_lt_005": frac_lt_005,
        "frac_dims_lt_001": frac_lt_001,
        "effective_rank": erank,
        "effective_rank_ratio": erank_ratio,
        "erank_low_n_warning": erank_low_n,
        "cov_offdiag_energy": cov_offdiag,
        "cos_sim_rand": cos_rand,
        "warnings": warnings,
        "is_collapsed": bool(is_collapsed),
    }

    if register_tokens is not None:
        reg = register_tokens.detach().to(device="cpu", dtype=torch.float32)
        if reg.ndim != 3:
            raise ValueError(
                f"Expected 3D register_tokens (B, R, D), got shape {tuple(reg.shape)}."
            )
        reg_norm = float(reg.norm(dim=-1).mean().item())
        if patch_tokens is not None:
            pt = patch_tokens.detach().to(device="cpu", dtype=torch.float32)
            if pt.ndim != 3:
                raise ValueError(
                    f"Expected 3D patch_tokens (B, K, D), got shape {tuple(pt.shape)}."
                )
            # Strict mean per-token patch L2 norm over (B, K).
            patch_norm = max(float(pt.norm(dim=-1).mean().item()), 1e-8)
        else:
            # Fallback when unpooled patch tokens are unavailable.
            patch_norm = max(float(z.norm(dim=-1).mean().item()), 1e-8)
        metrics["reg_to_patch_norm_ratio"] = float(reg_norm / patch_norm)

    if prefix:
        return {f"{prefix}{k}": v for k, v in metrics.items()}
    return metrics
