"""Semi-synthetic known-theta0 Double Machine Learning (DML) benchmark.

Constructs non-circular spatial confounding strictly from real DHS wealth and
raw satellite spectral/spatial texture features (NEVER from JEPA/MAE embeddings),
and evaluates Partialling-Out DML with strict country-grouped cross-fitting and
country-clustered sandwich standard errors.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from src.baselines import (
    BLUE_IDX,
    GREEN_IDX,
    NIR_IDX,
    RED_IDX,
    SWIR1_IDX,
    _compute_spectral_indices,
    _ensure_nchw_float32,
    _prepare_ntl,
    _to_str_array,
    extract_band_stats_features,
    extract_viirs_features,
)
from src.data.splits import iter_country_group_kfold


def _spatial_grad_energy(arr: np.ndarray) -> np.ndarray:
    """Mean finite-difference gradient magnitude per tile for (N, H, W)."""
    dx = np.abs(arr[:, :, 1:] - arr[:, :, :-1]).mean(axis=(1, 2))
    dy = np.abs(arr[:, 1:, :] - arr[:, :-1, :]).mean(axis=(1, 2))
    return 0.5 * (dx + dy)


def _center_ring_contrast(arr: np.ndarray) -> np.ndarray:
    """Mean difference between inner 50%x50% square and outer ring for (N, H, W)."""
    _, h, w = arr.shape
    y0, y1 = h // 4, max(h // 4 + 1, (3 * h) // 4)
    x0, x1 = w // 4, max(w // 4 + 1, (3 * w) // 4)
    center = arr[:, y0:y1, x0:x1]
    mask = np.ones((h, w), dtype=bool)
    mask[y0:y1, x0:x1] = False
    if not mask.any():
        return np.zeros(arr.shape[0], dtype=np.float32)
    return center.mean(axis=(1, 2)) - arr[:, mask].mean(axis=1)


def build_raw_confounder_features(
    images: np.ndarray,
    log1p_applied: bool = False,
) -> tuple[np.ndarray, list[str]]:
    """Build nonlinear spectral + spatial texture features strictly from raw tiles.

    Includes band stats, NDVI/NDBI/NDWI, finite-difference gradient energy, and
    center-vs-ring contrasts — strictly zero dependence on learned embeddings.
    """
    x = _ensure_nchw_float32(images)
    base, base_names = extract_band_stats_features(x, log1p_applied=log1p_applied)
    ntl = _prepare_ntl(x, log1p_applied=log1p_applied)
    ndvi, ndbi, ndwi = _compute_spectral_indices(x)
    optical_mean = x[:, [BLUE_IDX, GREEN_IDX, RED_IDX, SWIR1_IDX, NIR_IDX]].mean(axis=1)

    extra_cols = [
        _spatial_grad_energy(optical_mean),
        _spatial_grad_energy(ntl),
        _spatial_grad_energy(ndvi),
        _spatial_grad_energy(ndbi),
        _center_ring_contrast(optical_mean),
        _center_ring_contrast(ntl),
        _center_ring_contrast(ndvi),
        _center_ring_contrast(ndwi),
    ]
    extra_names = [
        "grad_optical",
        "grad_ntl",
        "grad_ndvi",
        "grad_ndbi",
        "center_ring_optical",
        "center_ring_ntl",
        "center_ring_ndvi",
        "center_ring_ndwi",
    ]
    extra = np.stack(extra_cols, axis=1).astype(np.float32)
    feats = np.concatenate([base, extra], axis=1)
    if not np.isfinite(feats).all():
        raise ValueError("Non-finite values in build_raw_confounder_features.")
    return feats, base_names + extra_names


def _zscore(arr: np.ndarray) -> np.ndarray:
    s = float(np.std(arr))
    if s <= 1e-12:
        return np.zeros_like(arr, dtype=np.float64)
    return (arr - float(np.mean(arr))) / s


def simulate_spatial_confounding(
    wealth: Sequence[float] | np.ndarray,
    raw_features: np.ndarray,
    countries: Sequence[Any] | np.ndarray,
    theta_0: float = 1.0,
    seed: int = 42,
    conf_strength: float = 1.0,
    treat_noise_std: float = 0.8,
    outcome_noise_std: float = 0.5,
) -> dict[str, Any]:
    """Generate semi-synthetic (T, Y) with known theta_0 and raw-image confounding.

    DGP:
        T = m(X_raw, country) + v,        v ~ N(0, treat_noise_std^2)
        Y = theta_0 * T + g(X_raw, wealth, country) + e,   e ~ N(0, outcome_noise_std^2)
    """
    w_arr = np.asarray(wealth, dtype=np.float64)
    x_raw = np.asarray(raw_features, dtype=np.float64)
    c_arr = _to_str_array(countries)
    n, d = x_raw.shape
    if not (len(w_arr) == n == len(c_arr)):
        raise ValueError("wealth, raw_features, and countries must share length N.")

    rng = np.random.default_rng(seed)
    scaler = StandardScaler()
    x_std = np.clip(scaler.fit_transform(x_raw), -6.0, 6.0)
    w_std = _zscore(w_arr)

    # Smooth nonlinear spatial/spectral basis strictly from raw tiles.
    proj_m = rng.normal(0.0, 1.0 / np.sqrt(d), size=(d, 3))
    proj_g = rng.normal(0.0, 1.0 / np.sqrt(d), size=(d, 3))
    lin_m = x_std @ proj_m
    lin_g = x_std @ proj_g

    # Country-level baseline shifts (creates realistic cross-country confounding).
    unique_c = sorted(set(c_arr.tolist()))
    c_shift_m = {c: float(rng.normal(0.0, 0.45)) for c in unique_c}
    c_shift_g = {c: float(rng.normal(0.0, 0.45)) for c in unique_c}
    cm_vec = np.asarray([c_shift_m[c] for c in c_arr], dtype=np.float64)
    cg_vec = np.asarray([c_shift_g[c] for c in c_arr], dtype=np.float64)

    # Shared nonlinear raw-feature confounder so omitting controls biases OLS sharply.
    shared_m = _zscore(
        np.tanh(lin_m[:, 0]) + 0.5 * lin_m[:, 1] + 0.35 * (lin_m[:, 2] * w_std) + cm_vec
    )
    shared_g = _zscore(
        0.9 * shared_m
        + 0.4 * np.tanh(lin_g[:, 0])
        + 0.3 * (lin_g[:, 1] ** 2 - 1.0)
        + 0.5 * w_std
        + cg_vec
    )

    m_x = conf_strength * shared_m
    g_x = conf_strength * shared_g
    t_vec = m_x + rng.normal(0.0, treat_noise_std, size=n)
    y_vec = float(theta_0) * t_vec + g_x + rng.normal(0.0, outcome_noise_std, size=n)

    # Compute naive OLS bias for reference metadata.
    t_dm = t_vec - np.mean(t_vec)
    y_dm = y_vec - np.mean(y_vec)
    denom = float(np.sum(t_dm ** 2))
    naive_theta = float(np.sum(t_dm * y_dm) / denom) if denom > 1e-12 else 0.0

    return {
        "T": t_vec,
        "Y": y_vec,
        "g_X": g_x,
        "m_X": m_x,
        "theta_0": float(theta_0),
        "naive_theta": naive_theta,
        "naive_confounding_bias": float(naive_theta - float(theta_0)),
    }


def cluster_robust_se_dml(
    t_res: Sequence[float] | np.ndarray,
    y_res: Sequence[float] | np.ndarray,
    theta_hat: float,
    countries: Sequence[Any] | np.ndarray,
) -> float:
    """Country-clustered sandwich SE for Partialling-Out DML score."""
    tr = np.asarray(t_res, dtype=np.float64)
    yr = np.asarray(y_res, dtype=np.float64)
    c_arr = _to_str_array(countries)

    unique_c = sorted(set(c_arr.tolist()))
    g = len(unique_c)
    denom = float(np.sum(tr ** 2))
    if g < 2 or denom <= 1e-12:
        return float("nan")

    psi = (yr - float(theta_hat) * tr) * tr
    cluster_sq_sum = 0.0
    for c in unique_c:
        s_c = float(np.sum(psi[c_arr == c]))
        cluster_sq_sum += s_c * s_c

    var_cl = (float(g) / float(g - 1)) * (cluster_sq_sum / (denom * denom))
    return float(np.sqrt(max(var_cl, 0.0)))


def _fit_predict_nuisance_ridge(
    x_tr: np.ndarray,
    target_tr: np.ndarray,
    c_tr: np.ndarray,
    x_va: np.ndarray,
    alpha_grid: np.ndarray,
    inner_splits: int = 3,
) -> np.ndarray:
    """Fit nuisance Ridge with in-fold StandardScaler and country-grouped alpha selection."""
    unique_c = sorted(set(c_tr.tolist()))
    eff_inner = min(int(inner_splits), len(unique_c))
    if eff_inner < 2:
        best_alpha = float(alpha_grid[len(alpha_grid) // 2])
    else:
        folds = list(iter_country_group_kfold(c_tr, n_splits=eff_inner))
        mses: list[float] = []
        for alpha in alpha_grid:
            errs: list[np.ndarray] = []
            for itr, iva in folds:
                sc = StandardScaler()
                x_itr = sc.fit_transform(x_tr[itr])
                x_iva = sc.transform(x_tr[iva])
                reg = Ridge(alpha=float(alpha))
                reg.fit(x_itr, target_tr[itr])
                errs.append(target_tr[iva] - reg.predict(x_iva))
            mses.append(float(np.mean(np.concatenate(errs) ** 2)))
        best_alpha = float(alpha_grid[int(np.argmin(mses))])

    final_sc = StandardScaler()
    x_tr_s = final_sc.fit_transform(x_tr)
    x_va_s = final_sc.transform(x_va)
    reg = Ridge(alpha=best_alpha)
    reg.fit(x_tr_s, target_tr)
    return reg.predict(x_va_s)


def _r2_scalar(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = float(np.sum((y_true - np.mean(y_true)) ** 2))
    if denom <= 1e-12:
        return 0.0
    num = float(np.sum((y_true - y_pred) ** 2))
    return float(1.0 - num / denom)


def run_partout_dml(
    X: np.ndarray,
    T: Sequence[float] | np.ndarray,
    Y: Sequence[float] | np.ndarray,
    countries: Sequence[Any] | np.ndarray,
    n_splits: int = 5,
    alphas: Sequence[float] | np.ndarray | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Run Partialling-Out DML with strict country-grouped cross-fitting."""
    del seed  # Deterministic given Ridge + GroupKFold.
    x_arr = np.asarray(X, dtype=np.float64)
    t_arr = np.asarray(T, dtype=np.float64)
    y_arr = np.asarray(Y, dtype=np.float64)
    c_arr = _to_str_array(countries)

    alpha_grid = (
        np.asarray(alphas, dtype=np.float64)
        if alphas is not None
        else np.logspace(-1, 6, 20)
    )
    unique_c = sorted(set(c_arr.tolist()))
    eff_splits = min(int(n_splits), len(unique_c))
    if eff_splits < 2:
        raise ValueError(
            f"Partialling-Out DML needs at least 2 unique countries, got {len(unique_c)}."
        )

    m_hat = np.zeros_like(t_arr)
    l_hat = np.zeros_like(y_arr)
    for tr_idx, va_idx in iter_country_group_kfold(c_arr, n_splits=eff_splits):
        m_hat[va_idx] = _fit_predict_nuisance_ridge(
            x_arr[tr_idx], t_arr[tr_idx], c_arr[tr_idx], x_arr[va_idx], alpha_grid
        )
        l_hat[va_idx] = _fit_predict_nuisance_ridge(
            x_arr[tr_idx], y_arr[tr_idx], c_arr[tr_idx], x_arr[va_idx], alpha_grid
        )

    t_res = t_arr - m_hat
    y_res = y_arr - l_hat
    denom = float(np.sum(t_res ** 2))
    theta_hat = float(np.sum(t_res * y_res) / denom) if denom > 1e-12 else 0.0
    se = cluster_robust_se_dml(t_res, y_res, theta_hat, c_arr)

    ci_lo = float(theta_hat - 1.96 * se) if np.isfinite(se) else float("nan")
    ci_hi = float(theta_hat + 1.96 * se) if np.isfinite(se) else float("nan")
    t_var = float(np.var(t_arr))
    res_var_share = float(np.var(t_res) / t_var) if t_var > 1e-12 else 0.0

    return {
        "theta_hat": theta_hat,
        "se": float(se),
        "ci_low": ci_lo,
        "ci_high": ci_hi,
        "first_stage_r2_t": _r2_scalar(t_arr, m_hat),
        "residual_t_var_share": res_var_share,
        "outcome_r2_y": _r2_scalar(y_arr, l_hat),
        "n_samples": int(len(t_arr)),
        "n_countries": int(len(unique_c)),
        "n_splits_used": int(eff_splits),
    }


def _run_naive_ols(
    T: np.ndarray,
    Y: np.ndarray,
    countries: np.ndarray,
) -> dict[str, Any]:
    t_dm = T - np.mean(T)
    y_dm = Y - np.mean(Y)
    denom = float(np.sum(t_dm ** 2))
    theta_hat = float(np.sum(t_dm * y_dm) / denom) if denom > 1e-12 else 0.0
    se = cluster_robust_se_dml(t_dm, y_dm, theta_hat, countries)
    return {
        "theta_hat": theta_hat,
        "se": float(se),
        "ci_low": float(theta_hat - 1.96 * se) if np.isfinite(se) else float("nan"),
        "ci_high": float(theta_hat + 1.96 * se) if np.isfinite(se) else float("nan"),
        "first_stage_r2_t": 0.0,
        "residual_t_var_share": 1.0,
        "outcome_r2_y": 0.0,
        "n_samples": int(len(T)),
        "n_countries": int(len(set(countries.tolist()))),
        "n_splits_used": 0,
    }


def run_dml_benchmark(
    wealth: Sequence[float] | np.ndarray,
    raw_images: np.ndarray,
    countries: Sequence[Any] | np.ndarray,
    embeddings_dict: Mapping[str, np.ndarray] | None = None,
    theta_0: float = 1.0,
    seeds: Sequence[int] = (0, 1, 2, 3, 4),
    log1p_applied: bool = False,
    n_splits: int = 5,
    conf_strength: float = 1.0,
) -> dict[str, Any]:
    """Compare Naive OLS vs DML across raw baselines and frozen SSL embeddings."""
    w_arr = np.asarray(wealth, dtype=np.float64)
    c_arr = _to_str_array(countries)

    raw_feats, _ = build_raw_confounder_features(raw_images, log1p_applied=log1p_applied)
    viirs_feats, _ = extract_viirs_features(raw_images, log1p_applied=log1p_applied)
    bs_feats, _ = extract_band_stats_features(raw_images, log1p_applied=log1p_applied)

    method_features: dict[str, np.ndarray | None] = {
        "naive_ols": None,
        "dml_viirs": viirs_feats,
        "dml_bandstats": bs_feats,
    }
    if embeddings_dict:
        for key, emb in embeddings_dict.items():
            mname = key if key.startswith("dml_") else f"dml_{key}"
            method_features[mname] = np.asarray(emb, dtype=np.float64)

    per_method_runs: dict[str, list[dict[str, Any]]] = {m: [] for m in method_features}

    for s in seeds:
        sim = simulate_spatial_confounding(
            wealth=w_arr,
            raw_features=raw_feats,
            countries=c_arr,
            theta_0=theta_0,
            seed=int(s),
            conf_strength=conf_strength,
        )
        t_vec = sim["T"]
        y_vec = sim["Y"]
        for mname, feats in method_features.items():
            if feats is None:
                res = _run_naive_ols(t_vec, y_vec, c_arr)
            else:
                res = run_partout_dml(
                    X=feats,
                    T=t_vec,
                    Y=y_vec,
                    countries=c_arr,
                    n_splits=n_splits,
                    seed=int(s),
                )
            res["seed"] = int(s)
            res["covered"] = bool(
                np.isfinite(res["ci_low"])
                and np.isfinite(res["ci_high"])
                and res["ci_low"] <= float(theta_0) <= res["ci_high"]
            )
            per_method_runs[mname].append(res)

    summary_methods: dict[str, Any] = {}
    for mname, runs in per_method_runs.items():
        thetas = np.asarray([r["theta_hat"] for r in runs], dtype=np.float64)
        ses = np.asarray([r["se"] for r in runs], dtype=np.float64)
        r2_ts = np.asarray([r["first_stage_r2_t"] for r in runs], dtype=np.float64)
        var_sh = np.asarray([r["residual_t_var_share"] for r in runs], dtype=np.float64)
        covs = np.asarray([float(r["covered"]) for r in runs], dtype=np.float64)
        bias = float(np.mean(thetas) - float(theta_0))
        finite_ses = ses[np.isfinite(ses)]
        summary_methods[mname] = {
            "theta_mean": float(np.mean(thetas)),
            "bias": bias,
            "abs_bias": float(abs(bias)),
            "rmse": float(np.sqrt(np.mean((thetas - float(theta_0)) ** 2))),
            "mean_se": float(np.mean(finite_ses)) if len(finite_ses) > 0 else float("nan"),
            "empirical_sd": float(np.std(thetas)),
            "ci95_coverage": float(np.mean(covs)),
            "first_stage_r2_t": float(np.mean(r2_ts)),
            "residual_t_var_share": float(np.mean(var_sh)),
            "per_seed": runs,
        }

    return {
        "theta_0": float(theta_0),
        "n_seeds": int(len(seeds)),
        "n_samples": int(len(w_arr)),
        "n_countries": int(len(set(c_arr.tolist()))),
        "conf_strength": float(conf_strength),
        "methods": summary_methods,
    }
