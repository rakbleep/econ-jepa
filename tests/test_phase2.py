"""Phase 2 verification tests for ViT-Tiny, LeJEPA/SIGReg, MAE, and collapse diagnostics."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import yaml

from src.diagnostics.collapse import RollingFeatureBuffer, compute_collapse_metrics
from src.models.lejepa import LeJEPA, SIGReg
from src.models.mae import MAE
from src.models.vit_tiny import RotaryEmbedding2D, ViTTiny, apply_rope_2d

_REPO_ROOT = Path(__file__).resolve().parents[1]


def test_vit_tiny_param_count_and_no_complex_rope() -> None:
    model = ViTTiny(
        in_chans=8,
        patch_size=8,
        embed_dim=192,
        depth=6,
        num_heads=4,
        mlp_hidden_dim=512,
        num_registers=4,
    )
    n_params = sum(p.numel() for p in model.parameters())
    assert 2_500_000 < n_params < 3_100_000

    # Static check: strictly real cos/sin RoPE (no complex ops anywhere in src/models/).
    models_dir = _REPO_ROOT / "src" / "models"
    for py_file in sorted(models_dir.glob("*.py")):
        src = py_file.read_text(encoding="utf-8")
        assert "view_as_complex" not in src, f"Forbidden view_as_complex in {py_file.name}"
        assert "torch.polar" not in src, f"Forbidden torch.polar in {py_file.name}"


@pytest.mark.parametrize("in_chans", [3, 4, 8])
def test_vit_tiny_shapes_and_in_chans(in_chans: int) -> None:
    model = ViTTiny(
        in_chans=in_chans,
        patch_size=8,
        embed_dim=192,
        depth=6,
        num_heads=4,
        mlp_hidden_dim=512,
        num_registers=4,
    )
    model.eval()
    for img_size in (32, 48, 64, 96):
        grid = img_size // 8
        x = torch.randn(2, in_chans, img_size, img_size)
        with torch.no_grad():
            out = model.forward_tokens(x, return_attn=True)
            pooled = model(x)
        assert out["patch_tokens"].shape == (2, grid * grid, 192)
        assert out["register_tokens"].shape == (2, 4, 192)
        assert out["grid_size"] == (grid, grid)
        # forward() must mean-pool patch tokens only (excluding the 4 registers).
        assert torch.allclose(pooled, out["patch_tokens"].mean(dim=1), atol=1e-6)
        assert "attentions" in out and len(out["attentions"]) == 6
        attn0 = out["attentions"][0]
        assert attn0.shape == (2, 4, grid * grid + 4, grid * grid + 4)
        assert torch.allclose(attn0.sum(dim=-1), torch.ones_like(attn0.sum(dim=-1)), atol=1e-5)


def test_vit_tiny_rope_subset_and_registers_unrotated() -> None:
    rope = RotaryEmbedding2D(head_dim=48, base=10000.0)
    grid_h, grid_w = 12, 12
    cos_full, sin_full = rope.get_cos_sin(grid_h, grid_w)
    assert cos_full.shape == (1, 1, grid_h * grid_w, 48)
    assert sin_full.shape == (1, 1, grid_h * grid_w, 48)
    assert not cos_full.is_complex() and not sin_full.is_complex()

    idx = torch.tensor([[0, 5, 13, 143], [12, 25, 70, 100]], dtype=torch.long)
    coords = torch.stack([idx // grid_w, idx % grid_w], dim=-1)
    cos_sub, sin_sub = rope.get_cos_sin(grid_h, grid_w, coords=coords)
    assert cos_sub.shape == (2, 1, 4, 48)
    assert sin_sub.shape == (2, 1, 4, 48)

    for b in range(2):
        for k in range(4):
            flat_i = int(idx[b, k].item())
            assert torch.allclose(cos_sub[b, 0, k], cos_full[0, 0, flat_i], atol=1e-6)
            assert torch.allclose(sin_sub[b, 0, k], sin_full[0, 0, flat_i], atol=1e-6)

    # Register tokens appended after K patch tokens must remain strictly unrotated.
    b, h, k, r, hd = 2, 4, 4, 4, 48
    q = torch.randn(b, h, k + r, hd)
    keys = torch.randn(b, h, k + r, hd)
    q_rot, k_rot = apply_rope_2d(q, keys, cos_sub, sin_sub)
    assert torch.equal(q_rot[:, :, k:], q[:, :, k:])
    assert torch.equal(k_rot[:, :, k:], keys[:, :, k:])
    # Patch positions must actually rotate (non-zero coord 143 != identity).
    assert not torch.allclose(q_rot[:, :, 3], q[:, :, 3])


def test_vit_tiny_mps_smoke() -> None:
    if not torch.backends.mps.is_available():
        pytest.skip("MPS not available")
    torch.manual_seed(0)
    model = ViTTiny(
        in_chans=8,
        patch_size=8,
        embed_dim=192,
        depth=6,
        num_heads=4,
        mlp_hidden_dim=512,
        num_registers=4,
    ).to("mps")
    x = torch.randn(2, 8, 96, 96, device="mps")
    out = model(x)
    loss = out.square().mean()
    loss.backward()
    assert torch.isfinite(loss).item()
    for name, param in model.named_parameters():
        assert param.grad is not None, f"Missing grad for {name}"
        assert bool(torch.isfinite(param.grad).all().item()), f"Non-finite grad for {name}"


def test_sigreg_null_vs_collapsed_and_fp32_island() -> None:
    sigreg = SIGReg(num_slices=512, num_knots=17, t_max=3.0)
    gen = torch.Generator().manual_seed(42)

    # Under true N(0, I), B-scaled Epps-Pulley has E[SIGReg_B] ~= 1.05.
    null_vals = []
    for seed in range(20):
        g_draw = torch.Generator().manual_seed(100 + seed)
        z_norm = torch.randn(256, 192, generator=g_draw)
        val = sigreg(z_norm, generator=gen)
        assert val.dtype == torch.float32
        val_f = float(val.item())
        assert 0.6 < val_f < 1.6
        null_vals.append(val_f)
    mean_null = sum(null_vals) / len(null_vals)
    assert abs(mean_null - 1.05) < 0.15

    # Under constant collapse (zero or nonzero), SIGReg explodes (~0.402 * B ~= 103).
    z_zero = torch.zeros(256, 192)
    z_const = torch.full((256, 192), 3.0)
    assert float(sigreg(z_zero, generator=torch.Generator().manual_seed(0)).item()) > 50.0
    assert float(sigreg(z_const, generator=torch.Generator().manual_seed(0)).item()) > 50.0

    # fp32 autocast-disabled island inside bfloat16 autocast.
    z_test = torch.randn(64, 192, generator=torch.Generator().manual_seed(7))
    ref = sigreg(z_test, generator=torch.Generator().manual_seed(99))
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        inside = sigreg(z_test, generator=torch.Generator().manual_seed(99))
    assert inside.dtype == torch.float32
    assert torch.allclose(inside, ref, atol=1e-5)


def test_lejepa_forward_backward_and_naive_parity() -> None:
    torch.manual_seed(0)
    enc = ViTTiny(
        in_chans=8,
        patch_size=8,
        embed_dim=192,
        depth=6,
        num_heads=4,
        mlp_hidden_dim=512,
        num_registers=4,
    )
    model = LeJEPA(enc, lambda_sigreg=0.05, num_slices=128)
    views = {
        "globals": [torch.randn(4, 8, 96, 96), torch.randn(4, 8, 96, 96)],
        "locals": [torch.randn(4, 8, 48, 48) for _ in range(4)],
    }
    out = model(views)
    assert torch.isfinite(out["loss"]).item()
    assert torch.isfinite(out["pred_loss"]).item()
    assert torch.isfinite(out["sigreg_loss"]).item()
    assert torch.allclose(out["loss"], out["pred_loss"] + 0.05 * out["sigreg_loss"], atol=1e-6)
    assert out["h_global"].shape == (4, 192)
    assert out["reg_global"].shape == (4, 4, 192)
    out["loss"].backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())

    # Naive JEPA (lambda_sigreg=0.0): exact loss == pred_loss, still logs sigreg_loss.
    model.zero_grad(set_to_none=True)
    naive = LeJEPA(enc, lambda_sigreg=0.0, num_slices=128)
    out_naive = naive(views)
    assert torch.equal(out_naive["loss"], out_naive["pred_loss"])
    assert torch.isfinite(out_naive["sigreg_loss"]).item()
    out_naive["loss"].backward()
    # Verify exact gradient match to pred_loss.backward() alone.
    grads_loss = {n: p.grad.clone() for n, p in naive.named_parameters() if p.grad is not None}
    naive.zero_grad(set_to_none=True)
    out_naive_2 = naive(views)
    out_naive_2["pred_loss"].backward()
    for n, g in grads_loss.items():
        p = dict(naive.named_parameters())[n]
        assert p.grad is not None
        assert torch.allclose(g, p.grad, atol=1e-6)


def test_mae_masking_zero_leakage_and_backward() -> None:
    torch.manual_seed(1)
    enc = ViTTiny(
        in_chans=8,
        patch_size=8,
        embed_dim=192,
        depth=6,
        num_heads=4,
        mlp_hidden_dim=512,
        num_registers=4,
    )
    mae = MAE(enc, mask_ratio=0.75, decoder_dim=96, decoder_depth=2, decoder_num_heads=4)
    x = torch.randn(2, 8, 96, 96)

    # Deterministic mask (first 108 patches masked, last 36 visible).
    mask_idx = torch.arange(108, dtype=torch.long).unsqueeze(0).expand(2, -1)
    out = mae(x, mask_indices=mask_idx, return_recon=True)
    assert out["n_visible"] == 36
    assert out["n_masked"] == 108
    assert out["recon"].shape == (2, 8, 96, 96)
    assert torch.isfinite(out["loss"]).item()

    for b in range(2):
        vis_set = set(out["vis_idx"][b].tolist())
        msk_set = set(out["mask_idx"][b].tolist())
        assert vis_set.isdisjoint(msk_set)
        assert len(vis_set) + len(msk_set) == 144

    # Zero-leakage pixel perturbation test: altering masked patches must NOT affect encoder output.
    patches = mae.patchify(x).clone()
    for b in range(2):
        patches[b, mask_idx[b]] = patches[b, mask_idx[b]] + 1000.0
    x_perturbed = mae.unpatchify(patches, 12, 12)
    with torch.no_grad():
        out_clean = mae.encoder.forward_tokens(x, patch_indices=out["vis_idx"])
        out_pert = mae.encoder.forward_tokens(x_perturbed, patch_indices=out["vis_idx"])
    max_diff = float((out_clean["patch_tokens"] - out_pert["patch_tokens"]).abs().max().item())
    assert max_diff == 0.0

    # Backward populates finite grads on encoder, decoder, and mask_token.
    out["loss"].backward()
    assert mae.mask_token.grad is not None
    assert bool(torch.isfinite(mae.mask_token.grad).all().item())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in mae.encoder.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in mae.decoder_pred.parameters())


def test_collapse_monitor_and_rolling_buffer() -> None:
    # Constant tensor -> full collapse.
    const = torch.full((64, 32), 2.5)
    m_const = compute_collapse_metrics(const)
    assert m_const["std_mean"] == pytest.approx(0.0, abs=1e-7)
    assert m_const["effective_rank"] == pytest.approx(1.0, abs=1e-4)
    assert m_const["cos_sim_rand"] == pytest.approx(1.0, abs=1e-5)
    assert m_const["is_collapsed"] is True

    # Rank-1 non-constant matrix -> effective rank ~= 1.0.
    u = torch.randn(128, 1)
    v = torch.randn(1, 32)
    m_r1 = compute_collapse_metrics(u @ v)
    assert m_r1["effective_rank"] == pytest.approx(1.0, abs=1e-2)
    assert m_r1["is_collapsed"] is True

    # Healthy isotropic N(0, I) with N >= D.
    z_ok = torch.randn(1024, 192, generator=torch.Generator().manual_seed(0))
    regs = torch.randn(1024, 4, 192, generator=torch.Generator().manual_seed(1)) * 2.0
    m_ok = compute_collapse_metrics(z_ok, register_tokens=regs)
    assert m_ok["std_mean"] == pytest.approx(1.0, abs=0.05)
    assert m_ok["effective_rank"] > 100.0
    assert m_ok["erank_low_n_warning"] is False
    assert m_ok["is_collapsed"] is False
    assert m_ok["warnings"] == []
    assert m_ok["reg_to_patch_norm_ratio"] == pytest.approx(2.0, abs=0.1)

    # N < D triggers erank_low_n_warning and prefixing works cleanly.
    m_small = compute_collapse_metrics(torch.randn(32, 192), prefix="val_")
    assert m_small["val_erank_low_n_warning"] is True
    assert any("erank_low_n" in w for w in m_small["val_warnings"])

    # RollingFeatureBuffer FIFO eviction & concat shape.
    buf = RollingFeatureBuffer(max_size=100, feature_dim=16)
    buf.update(torch.full((60, 16), 1.0))
    buf.update(torch.full((70, 16), 2.0))
    assert len(buf) == 100
    stacked = buf.get()
    assert stacked.shape == (100, 16)
    assert stacked.dtype == torch.float32
    assert stacked.device.type == "cpu"
    assert torch.all(stacked[:30] == 1.0)
    assert torch.all(stacked[30:] == 2.0)
    buf.clear()
    assert len(buf) == 0


def test_from_config_matches_yaml() -> None:
    cfg_lejepa = yaml.safe_load((_REPO_ROOT / "configs" / "lejepa_dhs_t4.yaml").read_text())
    cfg_mae = yaml.safe_load((_REPO_ROOT / "configs" / "mae_dhs_t4.yaml").read_text())
    cfg_sanity = yaml.safe_load((_REPO_ROOT / "configs" / "sanity_eurosat_m2.yaml").read_text())

    enc_s = ViTTiny.from_config(cfg_sanity)
    assert enc_s.in_chans == cfg_sanity["data"]["in_chans"]
    lejepa_s = LeJEPA.from_config(cfg_sanity)
    assert isinstance(lejepa_s, LeJEPA)

    lejepa_dhs = LeJEPA.from_config(cfg_lejepa)
    assert lejepa_dhs.encoder.in_chans == 8
    assert lejepa_dhs.lambda_sigreg == pytest.approx(0.05)

    mae_dhs = MAE.from_config(cfg_mae)
    assert mae_dhs.encoder.in_chans == 8
    assert mae_dhs.mask_ratio == pytest.approx(0.75)
