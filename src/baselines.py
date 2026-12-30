"""Domain baselines (VIIRS/NTL, multispectral band & index stats) for Econ-JEPA."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

from src.data.splits import BAND_NAMES, NTL_CHANNEL_IDX, iter_country_group_kfold
from src.diagnostics.probes import _stratified_subsample, within_country_r2

BLUE_IDX = 0
GREEN_IDX = 1
RED_IDX = 2
SWIR1_IDX = 3
SWIR2_IDX = 4
TEMP1_IDX = 5
NIR_IDX = 6
NTL_IDX = NTL_CHANNEL_IDX


def _ensure_nchw_float32(images: np.ndarray) -> np.ndarray:
    arr = np.asarray(images, dtype=np.float32)
    if arr.ndim != 4:
        raise ValueError(f"Expected 4D image array, got shape {arr.shape}")
    if arr.shape[1] == 8:
        out = arr
    elif arr.shape[3] == 8:
        out = np.transpose(arr, (0, 3, 1, 2))
    else:
        raise ValueError(
            f"Expected 8-channel DHS images (NCHW or NHWC), got shape {arr.shape}"
        )
    if not np.isfinite(out).all():
        raise ValueError("Non-finite values found in images passed to baseline extractor.")
    return out


def _prepare_ntl(images_nchw: np.ndarray, log1p_applied: bool = False) -> np.ndarray:
    ntl = images_nchw[:, NTL_IDX, :, :]
    if log1p_applied:
        return ntl
    return np.log1p(np.clip(ntl, 0.0, None))


def _compute_spectral_indices(
    images_nchw: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute physical-space NDVI, NDBI, NDWI clipped to [-1, 1].

    Never call this on zero-mean z-scored bands where denominators cross zero.
    """
    green = images_nchw[:, GREEN_IDX]
    red = images_nchw[:, RED_IDX]
    swir1 = images_nchw[:, SWIR1_IDX]
    nir = images_nchw[:, NIR_IDX]

    ndvi = np.clip((nir - red) / (np.abs(nir) + np.abs(red) + 1e-6), -1.0, 1.0)
    ndbi = np.clip((swir1 - nir) / (np.abs(swir1) + np.abs(nir) + 1e-6), -1.0, 1.0)
    ndwi = np.clip((green - nir) / (np.abs(green) + np.abs(nir) + 1e-6), -1.0, 1.0)
    return ndvi, ndbi, ndwi


def extract_viirs_features(
    images: np.ndarray,
    lit_threshold: float = 0.1,
    log1p_applied: bool = False,
) -> tuple[np.ndarray, list[str]]:
    """Extract 5 nightlights summary features per DHS tile."""
    x = _ensure_nchw_float32(images)
    ntl = _prepare_ntl(x, log1p_applied=log1p_applied)
    flat = ntl.reshape(ntl.shape[0], -1)

    feats = np.stack(
        [
            flat.mean(axis=1),
            flat.std(axis=1),
            flat.max(axis=1),
            np.quantile(flat, 0.90, axis=1),
            (flat > lit_threshold).mean(axis=1),
        ],
        axis=1,
    ).astype(np.float32)
    names = ["ntl_mean", "ntl_std", "ntl_max", "ntl_q90", "ntl_lit_frac"]
    if not np.isfinite(feats).all():
        raise ValueError("Non-finite values produced by extract_viirs_features.")
    return feats, names


def extract_band_stats_features(
    images: np.ndarray,
    lit_threshold: float = 0.1,
    log1p_applied: bool = False,
) -> tuple[np.ndarray, list[str]]:
    """Extract 54 physical-space multispectral band + index summary features per tile."""
    x = _ensure_nchw_float32(images)
    n = x.shape[0]
    ntl = _prepare_ntl(x, log1p_applied=log1p_applied)

    cols: list[np.ndarray] = []
    names: list[str] = []

    for ch_idx, bname in enumerate(BAND_NAMES):
        band = ntl if ch_idx == NTL_IDX else x[:, ch_idx]
        flat = band.reshape(n, -1)
        cols.extend(
            [
                flat.mean(axis=1),
                flat.std(axis=1),
                np.quantile(flat, 0.10, axis=1),
                np.quantile(flat, 0.50, axis=1),
                np.quantile(flat, 0.90, axis=1),
            ]
        )
        b_low = bname.lower()
        names.extend(
            [
                f"{b_low}_mean",
                f"{b_low}_std",
                f"{b_low}_q10",
                f"{b_low}_q50",
                f"{b_low}_q90",
            ]
        )

    ndvi, ndbi, ndwi = _compute_spectral_indices(x)
    for iname, idx_arr in (("ndvi", ndvi), ("ndbi", ndbi), ("ndwi", ndwi)):
        flat = idx_arr.reshape(n, -1)
        cols.extend(
            [
                flat.mean(axis=1),
                flat.std(axis=1),
                np.quantile(flat, 0.50, axis=1),
                np.quantile(flat, 0.90, axis=1),
            ]
        )
        names.extend([f"{iname}_mean", f"{iname}_std", f"{iname}_q50", f"{iname}_q90"])

    ntl_flat = ntl.reshape(n, -1)
    cols.extend([ntl_flat.max(axis=1), (ntl_flat > lit_threshold).mean(axis=1)])
    names.extend(["ntl_max", "ntl_lit_frac"])

    feats = np.stack(cols, axis=1).astype(np.float32)
    if feats.shape[1] != 54:
        raise RuntimeError(f"Expected 54 band-stats features, got {feats.shape[1]}")
    if not np.isfinite(feats).all():
        raise ValueError("Non-finite values produced by extract_band_stats_features.")
    return feats, names


def compute_dark_village_mask(
    ntl_mean_train: Sequence[float] | np.ndarray,
    ntl_mean_test: Sequence[float] | np.ndarray,
    urban_rural_test: Sequence[int] | np.ndarray,
    urban_rural_train: Sequence[int] | np.ndarray | None = None,
    quantile: float = 0.25,
) -> tuple[np.ndarray, float]:
    """Flag rural test clusters at or below the train-country rural NTL quantile.

    Threshold is computed strictly on the ``train`` split (zero test leakage).
    """
    tr_ntl = np.asarray(ntl_mean_train, dtype=np.float64)
    te_ntl = np.asarray(ntl_mean_test, dtype=np.float64)
    te_ur = np.asarray(urban_rural_test, dtype=np.int64)

    if urban_rural_train is not None:
        tr_ur = np.asarray(urban_rural_train, dtype=np.int64)
        rural_tr = tr_ntl[tr_ur == 0]
        ref = rural_tr if len(rural_tr) > 0 else tr_ntl
    else:
        ref = tr_ntl

    if len(ref) == 0:
        return np.zeros(len(te_ntl), dtype=bool), 0.0

    threshold = float(np.quantile(ref, quantile))
    mask = (te_ur == 0) & (te_ntl <= threshold)
    return mask, threshold


def _safe_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float | None:
    if len(y_true) < 2:
        return None
    if float(np.var(y_true)) <= 1e-12:
        return 0.0
    return float(r2_score(y_true, y_pred))


def _safe_spearman(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) < 2:
        return 0.0
    if float(np.std(y_true)) <= 1e-12 or float(np.std(y_pred)) <= 1e-12:
        return 0.0
    rho = spearmanr(y_true, y_pred).statistic
    if rho is None or not np.isfinite(rho):
        return 0.0
    return float(rho)


def _to_str_array(values: Sequence[Any] | np.ndarray) -> np.ndarray:
    return np.asarray(
        [v.decode("utf-8") if isinstance(v, (bytes, np.bytes_)) else str(v) for v in values],
        dtype=object,
    )


def evaluate_predictions(
    y_true: Sequence[float] | np.ndarray,
    y_pred: Sequence[float] | np.ndarray,
    countries: Sequence[Any] | np.ndarray,
    urban_rural: Sequence[int] | np.ndarray | None = None,
    dark_village_mask: Sequence[bool] | np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute overall, within-country, urban/rural, and dark-village metrics."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    c_arr = _to_str_array(countries)

    pooled_r2 = _safe_r2(yt, yp)
    w_r2 = within_country_r2(yt, yp, c_arr)
    rho = _safe_spearman(yt, yp)
    rmse = float(np.sqrt(np.mean((yt - yp) ** 2))) if len(yt) > 0 else float("nan")

    urban_r2: float | None = None
    rural_r2: float | None = None
    if urban_rural is not None:
        ur = np.asarray(urban_rural, dtype=np.int64)
        u_mask = ur == 1
        r_mask = ur == 0
        if int(np.sum(u_mask)) >= 2:
            urban_r2 = _safe_r2(yt[u_mask], yp[u_mask])
        if int(np.sum(r_mask)) >= 2:
            rural_r2 = _safe_r2(yt[r_mask], yp[r_mask])

    dv_r2: float | None = None
    dv_w_r2: float | None = None
    dv_n = 0
    if dark_village_mask is not None:
        dv = np.asarray(dark_village_mask, dtype=bool)
        dv_n = int(np.sum(dv))
        if dv_n >= 2:
            dv_r2 = _safe_r2(yt[dv], yp[dv])
            dv_w_r2 = within_country_r2(yt[dv], yp[dv], c_arr[dv])

    return {
        "pooled_r2": float(0.0 if pooled_r2 is None else pooled_r2),
        "within_country_r2": float(w_r2),
        "spearman_rho": float(rho),
        "rmse": float(rmse),
        "urban_r2": urban_r2,
        "rural_r2": rural_r2,
        "dark_village_r2": dv_r2,
        "dark_village_within_r2": dv_w_r2,
        "dark_village_n": int(dv_n),
    }


def fit_tabular_baseline(
    X_train: np.ndarray,
    y_train: np.ndarray,
    countries_train: Sequence[Any] | np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    countries_test: Sequence[Any] | np.ndarray,
    urban_rural_test: Sequence[int] | np.ndarray | None = None,
    dark_village_mask: Sequence[bool] | np.ndarray | None = None,
    model_kind: str = "ridge",
    alphas: Sequence[float] | np.ndarray | None = None,
    n_splits: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Fit Ridge (country-grouped CV + in-fold scaler) or regularized HGBR baseline."""
    x_tr = np.asarray(X_train, dtype=np.float64)
    y_tr = np.asarray(y_train, dtype=np.float64)
    c_tr = _to_str_array(countries_train)
    x_te = np.asarray(X_test, dtype=np.float64)
    y_te = np.asarray(y_test, dtype=np.float64)
    c_te = _to_str_array(countries_test)

    kind = model_kind.lower()
    best_alpha: float | None = None

    if kind == "ridge":
        alpha_grid = (
            np.asarray(alphas, dtype=np.float64)
            if alphas is not None
            else np.logspace(-1, 6, 30)
        )
        unique_countries = sorted(set(c_tr.tolist()))
        eff_splits = min(int(n_splits), len(unique_countries))
        if eff_splits < 2:
            best_alpha = float(alpha_grid[len(alpha_grid) // 2])
        else:
            folds = list(iter_country_group_kfold(c_tr, n_splits=eff_splits))
            scores: list[float] = []
            for alpha in alpha_grid:
                fp_list: list[np.ndarray] = []
                ft_list: list[np.ndarray] = []
                for tr_idx, va_idx in folds:
                    scaler = StandardScaler()
                    xf_tr = scaler.fit_transform(x_tr[tr_idx])
                    xf_va = scaler.transform(x_tr[va_idx])
                    reg = Ridge(alpha=float(alpha))
                    reg.fit(xf_tr, y_tr[tr_idx])
                    fp_list.append(reg.predict(xf_va))
                    ft_list.append(y_tr[va_idx])
                s = _safe_r2(np.concatenate(ft_list), np.concatenate(fp_list))
                scores.append(0.0 if s is None else s)
            best_alpha = float(alpha_grid[int(np.argmax(scores))])

        final_scaler = StandardScaler()
        x_tr_s = final_scaler.fit_transform(x_tr)
        x_te_s = final_scaler.transform(x_te)
        model = Ridge(alpha=best_alpha)
        model.fit(x_tr_s, y_tr)
        y_pred = model.predict(x_te_s)
    elif kind == "hgbr":
        if len(y_tr) < 2:
            y_pred = np.full(len(y_te), float(y_tr[0]), dtype=np.float64)
        else:
            model = HistGradientBoostingRegressor(
                max_depth=4,
                max_iter=200,
                learning_rate=0.05,
                l2_regularization=1.0,
                min_samples_leaf=max(2, min(20, len(y_tr) // 4)),
                random_state=seed,
            )
            model.fit(x_tr, y_tr)
            y_pred = model.predict(x_te)
    else:
        raise ValueError(f"Unsupported model_kind={model_kind!r} (expected 'ridge' or 'hgbr').")

    metrics = evaluate_predictions(
        y_true=y_te,
        y_pred=y_pred,
        countries=c_te,
        urban_rural=urban_rural_test,
        dark_village_mask=dark_village_mask,
    )
    metrics.update(
        {
            "model_kind": kind,
            "best_alpha": best_alpha,
            "n_train": int(len(y_tr)),
            "n_test": int(len(y_te)),
        }
    )
    return metrics


def run_domain_baselines(
    train_images: np.ndarray,
    y_train: np.ndarray,
    countries_train: Sequence[Any] | np.ndarray,
    urban_train: Sequence[int] | np.ndarray,
    test_images: np.ndarray,
    y_test: np.ndarray,
    countries_test: Sequence[Any] | np.ndarray,
    urban_test: Sequence[int] | np.ndarray,
    log1p_applied: bool = False,
    fracs: Sequence[float] = (0.01, 0.05, 0.10, 1.0),
    seeds: Sequence[int] = (0, 1, 2, 3, 4),
    n_splits: int = 5,
) -> dict[str, Any]:
    """Run all 4 domain baselines across label fractions and seeds."""
    viirs_tr, viirs_names = extract_viirs_features(train_images, log1p_applied=log1p_applied)
    viirs_te, _ = extract_viirs_features(test_images, log1p_applied=log1p_applied)
    bs_tr, bs_names = extract_band_stats_features(train_images, log1p_applied=log1p_applied)
    bs_te, _ = extract_band_stats_features(test_images, log1p_applied=log1p_applied)

    dv_mask, dv_thresh = compute_dark_village_mask(
        ntl_mean_train=viirs_tr[:, 0],
        ntl_mean_test=viirs_te[:, 0],
        urban_rural_test=urban_test,
        urban_rural_train=urban_train,
    )

    c_tr = _to_str_array(countries_train)
    ur_tr = np.asarray(urban_train, dtype=np.int64)
    strata = [f"{c}__{int(u)}" for c, u in zip(c_tr, ur_tr, strict=True)]

    metric_keys = (
        "pooled_r2",
        "within_country_r2",
        "spearman_rho",
        "rmse",
        "urban_r2",
        "rural_r2",
        "dark_village_r2",
        "dark_village_within_r2",
    )
    specs = (
        ("viirs_ridge", viirs_tr, viirs_te, "ridge"),
        ("viirs_hgbr", viirs_tr, viirs_te, "hgbr"),
        ("bandstats_ridge", bs_tr, bs_te, "ridge"),
        ("bandstats_hgbr", bs_tr, bs_te, "hgbr"),
    )

    baselines_out: dict[str, Any] = {}
    for bname, x_tr_full, x_te_full, kind in specs:
        frac_dict: dict[str, Any] = {}
        for frac in fracs:
            frac_f = float(frac)
            per_seed: list[dict[str, Any]] = []
            for s in seeds:
                sub_idx = _stratified_subsample(strata, frac=frac_f, seed=int(s))
                res = fit_tabular_baseline(
                    X_train=x_tr_full[sub_idx],
                    y_train=np.asarray(y_train)[sub_idx],
                    countries_train=c_tr[sub_idx],
                    X_test=x_te_full,
                    y_test=np.asarray(y_test),
                    countries_test=countries_test,
                    urban_rural_test=urban_test,
                    dark_village_mask=dv_mask,
                    model_kind=kind,
                    n_splits=n_splits,
                    seed=int(s),
                )
                res["seed"] = int(s)
                per_seed.append(res)

            mean_d: dict[str, float | None] = {}
            std_d: dict[str, float | None] = {}
            for mk in metric_keys:
                vals = [float(r[mk]) for r in per_seed if r.get(mk) is not None]
                mean_d[mk] = float(np.mean(vals)) if vals else None
                std_d[mk] = float(np.std(vals)) if vals else None

            frac_dict[f"{frac_f:g}"] = {
                "frac": frac_f,
                "n_train": int(per_seed[0]["n_train"]) if per_seed else 0,
                "mean": mean_d,
                "std": std_d,
                "per_seed": per_seed,
            }
        baselines_out[bname] = {"fracs": frac_dict}

    return {
        "baselines": baselines_out,
        "dark_village_threshold": float(dv_thresh),
        "dark_village_n": int(np.sum(dv_mask)),
        "viirs_feature_names": viirs_names,
        "bandstats_feature_names": bs_names,
    }
