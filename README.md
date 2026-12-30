# Econ-JEPA: Label-Efficient Satellite Asset-Wealth Mapping

Self-supervised satellite representation learning for **development economics**: predicting
household asset wealth in unseen countries where face-to-face Demographic and Health Surveys
(DHS) are expensive, infrequent, or unavailable — while confronting tropical **cloud, haze,
and seasonal noise** and the **rural nightlights blind spot** (most low-income rural villages
emit near-zero nighttime radiance).

This repository compares **LeJEPA + SIGReg** against a matched **MAE** baseline, strong
tabular **VIIRS/DMSP nightlights** and **multispectral band-summary** baselines, a
**random-init ViT-Tiny** anchor, and a **semi-synthetic known-$\theta_0$ Double Machine
Learning (DML)** spatial-confounding benchmark under strict country-level zero-shot splits.

---

## Architecture & Objective Design

| Component | Specification |
|---|---|
| Backbone | Modernized **`ViT-Tiny`** — **`2,756,352` parameters (`2.756M`)** at `in_chans=8` (`2,752,512` decayed / `3,840` non-decayed) |
| Patch Grid | `patch_size=8` (`12×12 = 144` patches on `96×96` DHS; `8×8 = 64` patches on `64×64` EuroSAT) |
| Width / Depth / Heads | `embed_dim=192`, `depth=6`, `num_heads=4` (`head_dim=48`, divisible by 4 for 2D RoPE) |
| Modernization | Pre-`RMSNorm` (`fp32` variance), bias-free `SwiGLU` (`d_ff=512`), per-head `QK-Norm` before RoPE, **strictly real `cos`/`sin` 2D RoPE** (zero complex ops, MPS-native), **`4` unrotated register tokens** (excluded from pooled embeddings and PCA overlays) |
| **LeJEPA + SIGReg** | `L_total = L_pred + 0.05 * L_SIGReg`, `2` global (`0.55–1.0` @ `96×96`) + `4` local (`0.30–0.55` @ `48×48`), `M=512` random unit slices, `K=17` knots on `[0, 3.0]`, **`fp32` autocast-disabled island**, per-view over `B` distinct images, bias-enabled 2-layer MLP projector with **no trailing RMSNorm** |
| **MAE Baseline** | `mask_ratio=0.75` (`36` visible / `108` masked), lightweight decoder (`decoder_dim=96`, `decoder_depth=2`), real 2D RoPE aligned to `[vis_coords, mask_coords]`, `norm_pix_loss=false` (preserves absolute albedo and NTL intensity) |
| Matched Regularization | `ntl_dropout_p=0.35` (channel 7 only), D4 flips + 90° rotations, **no color jitter** (invalid across NIR/SWIR/Thermal/NTL), `AdamW(lr=3e-4, wd=0.05, warmup_frac=0.05, batch_size=256)` |
| Runtime Policy | Local M2 (`mps`): `fp32`, `num_workers=0`, `pin_memory=False`. Cloud T4 (`cuda`): `fp16` AMP + `GradScaler` (**no `bfloat16`**), fused `AdamW`, `num_workers=2`, `pin_memory=True`, `persistent_workers=True` |

---

## Anti-Leakage & Strict Country-Split Methodology

1. **Single fixed country-level split (~80/20):** `src/data/splits.py` holds out ~20% of DHS clusters by **whole country** (`country_splits.json` with SHA-256 `split_hash`). No country ever spans train and test; every checkpoint and evaluation script verifies `split_hash` parity and raises loudly on mismatch.
2. **Pre-resize NaN sanitization & `log1p` parity:** `scripts/prepare_dhs_shards.py` replaces non-finite pixels with per-image/channel valid medians before bilinear resizing. Default `--dtype float32` stores raw finite values (`~5.40 GiB` for all 19,669 clusters); optional `--dtype float16` uses fixed physical constants only (never global all-country mean/std). Channel 7 (`NIGHTLIGHTS`) receives `log1p(clip(x, 0, None))` consistently once across both dtypes.
3. **Train-country-only normalization:** `norm_stats.json` (mean, std, `p01`/`p99`, and DMSP vs VIIRS sensor splits) is fitted strictly over train-country tiles.
4. **Country-grouped probe CV:** `fit_dhs_ridge_cv` tunes `alpha` over `np.logspace(-1, 6, 30)` using `GroupKFold(country)` with `StandardScaler` fitted strictly inside each training fold.
5. **Physical-space domain baselines & Dark Village cutoff:** `NDVI`, `NDBI`, and `NDWI` are computed on physical (non-z-scored) bands clipped to `[-1, 1]`. The **Dark Village** mask thresholds rural test clusters at the **25th percentile of train-country rural NTL mean** (zero test leakage).
6. **Zero-circularity DML:** `src/econ/dml_sim.py` constructs nonlinear confounders $g(X)$ and treatment propensities $m(X)$ strictly from real DHS wealth + raw spectral/spatial-texture features (never from SSL embeddings), using `GroupKFold(country)` cross-fitting, country-clustered sandwich standard errors ($G/(G-1)$ correction), and positivity diagnostics (`first_stage_r2_t`, `residual_t_var_share`).

---

## DHS GPS Privacy-Jitter & Causal Caveats

- **Spatial displacement noise:** Public DHS cluster coordinates include random GPS jitter (**`0–2 km`** urban, **`0–5 km`** rural, and **`1%`** of rural clusters up to **`10 km`**). Satellite tiles (`255×255` at `30 m/px`, `~7.65 km` square, resized to `96×96`) therefore capture macro neighborhood morphology rather than exact roof-level alignment, and measurement error in $X$ attenuates perfect confounding control.
- **Mixed nightlights sensor:** Channel 8 in SustainBench DHS mixes DMSP (`year < 2012`, `0–63` DN with urban blooming/saturation) and VIIRS (`year >= 2012`, continuous right-skewed radiance). Both are tracked via `is_viirs` metadata.
- **Causal scope:** Because DHS satellite composites are typically **contemporaneous** with survey collection, real-data partialling-out with frozen embeddings should be interpreted as **spatial residualization**, not an identified causal ATE (which requires pre-treatment imagery $I_{t_0} \prec T_{t_1} \prec Y_{t_2}$). Accordingly, the repository's causal bias/coverage evaluation uses a **semi-synthetic known-$\theta_0$ benchmark** built strictly from raw imagery features.

---

## Phase 3 Empirical Collapse Finding

Verified over 50 steps on a controlled tiny `LeJEPA` (`2G@32 + 4L@16`, `B=32`, identical seed/LR) comparing `λ=0.0` (Naive) against `λ=0.05` (LeJEPA):

| Setting | `std_mean` | `cos_sim_rand` | `eRank@10 → @50` | `sigreg` | `is_collapsed` |
|---|---:|---:|---:|---:|---|
| **`λ=0.0` (Naive)** | `0.0114` | `0.9588` | `24.77 → 24.37` | `12.95` | **`True`** |
| **`λ=0.05` (LeJEPA)** | `1.0093` | `-0.0286` | `8.62 → 13.34` | `1.31` | **`False`** |

**Why `eRank` alone is not enough:** Centered SVD effective rank (`eRank`) is **scale-invariant**. Under isotropic shrinking collapse (`λ=0.0`), all embeddings shrink uniformly toward a single constant point while preserving relative spectral proportions, so `eRank` stays deceptively stable (`24.77 → 24.37`) even as `std_mean` collapses to `0.0114`, `cos_sim_rand` climbs to `0.9588`, and `sigreg` pins at the theoretical collapse ceiling (`0.402 × 32 = 12.86`). Always monitor `std_mean`, `cos_sim_rand`, `sigreg`, and `eRank` together (and compute `reg_to_patch_norm_ratio` using the mean per-token patch L2 norm).

---

## Results Summary

<!-- BEGIN:RESULTS_SUMMARY -->
*Pending full Colab/Kaggle T4 run on SustainBench DHS. Run `scripts/export_demo_assets.py --update-readme README.md` after `scripts/run_ablations.py` to auto-populate these tables directly from `summary.json`.*

### Main Zero-Shot Held-Out Country Benchmark (100% Train Labels)
| Method | Pooled R2 | Within-Country R2 | Spearman | RMSE | Urban R2 | Rural R2 | Dark Village R2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| pending T4 run | — | — | — | — | — | — | — |

### Label Efficiency (Within-Country R2)
| Method | 1% | 5% | 10% | 100% |
|---|---:|---:|---:|---:|
| pending T4 run | — | — | — | — |

### Robustness (Cloud Patches / Atmospheric Haze / Seasonal Shift)
| Method | Perturbation | Severity | Pooled R2 | Within R2 | Delta Within |
|---|---|---:|---:|---:|---:|
| pending T4 run | — | — | — | — | — |

### Semi-Synthetic Known-$\theta_0$ DML Benchmark
| Estimator | Theta Mean | Bias | RMSE | Mean SE | CI95 Coverage | First-Stage R2(T) |
|---|---:|---:|---:|---:|---:|---:|
| pending T4 run | — | — | — | — | — | — |
<!-- END:RESULTS_SUMMARY -->

---

## Quickstart

### 1. Local M2 Development & Unit Tests
```bash
cd econ-jepa
uv python install 3.12
uv sync --extra dev
uv run ruff check .
uv run pytest -q
```

### 2. Cloud Training (Colab or Kaggle T4)
Open `notebooks/colab_t4_runner.ipynb` on a free T4 GPU runtime:
- Auto-detects Colab (Drive mount) vs Kaggle (`/kaggle/working`), enforces `fp16` AMP + `GradScaler` and verifies the `SIGReg fp32` island.
- Runs **Gate (a):** 5-epoch EuroSAT RGB sanity probe (`blanchon/EuroSAT_RGB` HF fallback or `local_zip_path`) vs `--random-init`.
- Builds DHS shards, trains **100-ep LeJEPA** and **matched 100-ep MAE** (plus optional 20-ep Naive `λ=0.0` control) with `--save-every-epochs 5 --sync-dir <persistent_dir> --resume auto`.

### 3. Ablations, Figures & README Update
```bash
uv run python scripts/run_ablations.py \
  --config configs/lejepa_dhs_t4.yaml \
  --shard-dir data/shards \
  --output-dir runs/ablations \
  --lejepa-ckpt runs/lejepa_dhs_t4/last.pt \
  --mae-ckpt runs/mae_dhs_t4/last.pt
```
Then open and run `notebooks/results_and_viz.ipynb` to generate all 6 monochrome 300-DPI publication figures under `figures/`.

### 4. Static Policy Demo Viewer (No GPU / No Backend)
```bash
uv run python scripts/export_demo_assets.py \
  --ablation-dir runs/ablations \
  --shard-dir data/shards \
  --lejepa-ckpt runs/lejepa_dhs_t4/last.pt \
  --mae-ckpt runs/mae_dhs_t4/last.pt \
  --output-dir demo/assets \
  --update-readme README.md

python -m http.server -d demo 8000
```
Open `http://localhost:8000` in any browser.
