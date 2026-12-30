"""Country-grouped Ridge and stratified LogisticRegression probes for Econ-JEPA."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, r2_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from src.data.splits import iter_country_group_kfold


def _to_str_array(values: Sequence[Any] | np.ndarray) -> np.ndarray:
    out = []
    for v in values:
        if isinstance(v, (bytes, np.bytes_)):
            out.append(v.decode("utf-8"))
        else:
            out.append(str(v))
    return np.asarray(out, dtype=object)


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


def within_country_r2(
    y_true: Sequence[float] | np.ndarray,
    y_pred: Sequence[float] | np.ndarray,
    countries: Sequence[Any] | np.ndarray,
) -> float:
    """Compute fixed-effects demeaned within-country R^2.

    Excludes singleton countries (< 2 samples) from demeaning so they cannot
    contribute artificial zero residuals. Returns ``0.0`` if total demeaned
    variance is zero or no non-singleton countries remain.
    """
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    c_arr = _to_str_array(countries)

    if not (len(yt) == len(yp) == len(c_arr)):
        raise ValueError(
            f"Length mismatch: y_true={len(yt)}, y_pred={len(yp)}, countries={len(c_arr)}"
        )

    yt_dm_parts: list[np.ndarray] = []
    yp_dm_parts: list[np.ndarray] = []
    for c in sorted(set(c_arr.tolist())):
        mask = c_arr == c
        if int(np.sum(mask)) < 2:
            continue
        yt_c = yt[mask]
        yp_c = yp[mask]
        yt_dm_parts.append(yt_c - np.mean(yt_c))
        yp_dm_parts.append(yp_c - np.mean(yp_c))

    if not yt_dm_parts:
        return 0.0

    yt_dm = np.concatenate(yt_dm_parts)
    yp_dm = np.concatenate(yp_dm_parts)
    ss_tot = float(np.sum(yt_dm ** 2))
    if ss_tot <= 1e-12:
        return 0.0
    ss_res = float(np.sum((yt_dm - yp_dm) ** 2))
    return float(1.0 - ss_res / ss_tot)


def _resolve_device(device_cfg: Any) -> torch.device:
    if hasattr(device_cfg, "device"):
        return device_cfg.device
    return torch.device(device_cfg)


def extract_features(
    encoder: nn.Module,
    dataloader: DataLoader,
    device_cfg: Any,
    max_samples: int | None = None,
) -> dict[str, np.ndarray]:
    """Extract frozen mean-pooled patch features (excluding register tokens)."""
    device = _resolve_device(device_cfg)
    encoder.eval()
    encoder.to(device)

    feats_list: list[np.ndarray] = []
    targets_list: list[np.ndarray] = []
    countries_list: list[str] = []
    urban_list: list[np.ndarray] = []
    cluster_ids_list: list[str] = []
    years_list: list[np.ndarray] = []

    seen = 0
    with torch.no_grad():
        for batch in dataloader:
            images = batch["image"]
            if not isinstance(images, torch.Tensor):
                raise TypeError(
                    "extract_features expects tensor images (deterministic eval transform), "
                    f"got {type(images).__name__}."
                )
            images = images.to(device=device, dtype=torch.float32)
            emb = encoder(images)
            feats_np = emb.detach().cpu().to(dtype=torch.float32).numpy()

            if "wealth" in batch:
                tgt = batch["wealth"]
            elif "label" in batch:
                tgt = batch["label"]
            else:
                raise KeyError("Batch must contain 'wealth' or 'label'.")

            tgt_np = (
                tgt.detach().cpu().numpy()
                if isinstance(tgt, torch.Tensor)
                else np.asarray(tgt)
            )
            bsz = feats_np.shape[0]
            if max_samples is not None and seen + bsz > max_samples:
                keep = max_samples - seen
                if keep <= 0:
                    break
                feats_np = feats_np[:keep]
                tgt_np = tgt_np[:keep]
                slice_n = keep
            else:
                slice_n = bsz

            feats_list.append(feats_np)
            targets_list.append(tgt_np)

            if "country" in batch:
                countries_list.extend(_to_str_array(batch["country"][:slice_n]).tolist())
            if "cluster_id" in batch:
                cluster_ids_list.extend(_to_str_array(batch["cluster_id"][:slice_n]).tolist())
            if "urban_rural" in batch:
                ur = batch["urban_rural"]
                ur_np = (
                    ur.detach().cpu().numpy() if isinstance(ur, torch.Tensor) else np.asarray(ur)
                )
                urban_list.append(ur_np[:slice_n].astype(np.int64))
            if "year" in batch:
                yr = batch["year"]
                yr_np = (
                    yr.detach().cpu().numpy() if isinstance(yr, torch.Tensor) else np.asarray(yr)
                )
                years_list.append(yr_np[:slice_n].astype(np.int64))

            seen += slice_n
            if max_samples is not None and seen >= max_samples:
                break

    if not feats_list:
        raise ValueError("extract_features received zero samples from dataloader.")

    out: dict[str, np.ndarray] = {
        "features": np.concatenate(feats_list, axis=0),
        "targets": np.concatenate(targets_list, axis=0),
    }
    if countries_list:
        out["countries"] = np.asarray(countries_list, dtype=object)
    if cluster_ids_list:
        out["cluster_ids"] = np.asarray(cluster_ids_list, dtype=object)
    if urban_list:
        out["urban_rural"] = np.concatenate(urban_list, axis=0)
    if years_list:
        out["years"] = np.concatenate(years_list, axis=0)
    return out


def fit_dhs_ridge_cv(
    X_train: np.ndarray,
    y_train: np.ndarray,
    countries_train: Sequence[Any] | np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    countries_test: Sequence[Any] | np.ndarray,
    urban_rural_test: Sequence[int] | np.ndarray | None = None,
    alphas: Sequence[float] | np.ndarray | None = None,
    n_splits: int = 5,
) -> dict[str, Any]:
    """Fit Ridge regression tuned strictly via country-grouped CV.

    ``StandardScaler`` is fit strictly inside each CV train fold (and again on
    the full labeled train subset for final refit) — zero val/test leakage.
    """
    x_tr = np.asarray(X_train, dtype=np.float64)
    y_tr = np.asarray(y_train, dtype=np.float64)
    c_tr = _to_str_array(countries_train)
    x_te = np.asarray(X_test, dtype=np.float64)
    y_te = np.asarray(y_test, dtype=np.float64)
    c_te = _to_str_array(countries_test)

    alpha_grid = (
        np.asarray(alphas, dtype=np.float64)
        if alphas is not None
        else np.logspace(-1, 6, 30)
    )
    if alpha_grid.ndim != 1 or len(alpha_grid) == 0:
        raise ValueError("alphas must be a non-empty 1D sequence.")

    unique_train_countries = sorted(set(c_tr.tolist()))
    eff_splits = min(int(n_splits), len(unique_train_countries))
    cv_fallback = False
    best_alpha: float
    best_cv_r2: float | None = None

    if eff_splits < 2:
        cv_fallback = True
        best_alpha = float(alpha_grid[len(alpha_grid) // 2])
    else:
        folds = list(iter_country_group_kfold(c_tr, n_splits=eff_splits))
        alpha_scores: list[float] = []
        for alpha in alpha_grid:
            fold_preds: list[np.ndarray] = []
            fold_trues: list[np.ndarray] = []
            for tr_idx, va_idx in folds:
                scaler = StandardScaler()
                x_f_tr = scaler.fit_transform(x_tr[tr_idx])
                x_f_va = scaler.transform(x_tr[va_idx])
                reg = Ridge(alpha=float(alpha))
                reg.fit(x_f_tr, y_tr[tr_idx])
                fold_preds.append(reg.predict(x_f_va))
                fold_trues.append(y_tr[va_idx])
            all_p = np.concatenate(fold_preds)
            all_t = np.concatenate(fold_trues)
            score = _safe_r2(all_t, all_p)
            alpha_scores.append(0.0 if score is None else score)

        best_idx = int(np.argmax(alpha_scores))
        best_alpha = float(alpha_grid[best_idx])
        best_cv_r2 = float(alpha_scores[best_idx])

    # Final refit strictly on labeled train subset.
    final_scaler = StandardScaler()
    x_tr_s = final_scaler.fit_transform(x_tr)
    x_te_s = final_scaler.transform(x_te)
    model = Ridge(alpha=best_alpha)
    model.fit(x_tr_s, y_tr)
    y_pred = model.predict(x_te_s)

    pooled_r2 = _safe_r2(y_te, y_pred)
    w_r2 = within_country_r2(y_te, y_pred, c_te)
    rho = _safe_spearman(y_te, y_pred)
    rmse = float(np.sqrt(np.mean((y_te - y_pred) ** 2)))

    urban_r2: float | None = None
    rural_r2: float | None = None
    if urban_rural_test is not None:
        ur = np.asarray(urban_rural_test, dtype=np.int64)
        u_mask = ur == 1
        r_mask = ur == 0
        if int(np.sum(u_mask)) >= 2:
            urban_r2 = _safe_r2(y_te[u_mask], y_pred[u_mask])
        if int(np.sum(r_mask)) >= 2:
            rural_r2 = _safe_r2(y_te[r_mask], y_pred[r_mask])

    return {
        "best_alpha": float(best_alpha),
        "cv_r2": best_cv_r2,
        "cv_splits_used": int(eff_splits) if not cv_fallback else 0,
        "cv_fallback": bool(cv_fallback),
        "pooled_r2": float(0.0 if pooled_r2 is None else pooled_r2),
        "within_country_r2": float(w_r2),
        "spearman_rho": float(rho),
        "rmse": float(rmse),
        "urban_r2": urban_r2,
        "rural_r2": rural_r2,
        "n_train": int(len(y_tr)),
        "n_test": int(len(y_te)),
        "n_train_countries": int(len(unique_train_countries)),
    }


def fit_eurosat_logreg_cv(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    cs: Sequence[float] = (1e-3, 1e-2, 1e-1, 1.0, 10.0),
    seed: int = 42,
    n_splits: int = 3,
) -> dict[str, Any]:
    """Fit L2 LogisticRegression with strict in-fold StandardScaler & StratifiedKFold."""
    x_tr = np.asarray(X_train, dtype=np.float64)
    y_tr = np.asarray(y_train, dtype=np.int64)
    x_te = np.asarray(X_test, dtype=np.float64)
    y_te = np.asarray(y_test, dtype=np.int64)

    c_grid = [float(c) for c in cs]
    if not c_grid:
        raise ValueError("cs must be non-empty.")

    _, cls_counts = np.unique(y_tr, return_counts=True)
    min_count = int(cls_counts.min()) if len(cls_counts) > 0 else 0
    eff_splits = min(int(n_splits), min_count)

    cv_fallback = False
    best_c: float
    if len(cls_counts) < 2 or eff_splits < 2:
        cv_fallback = True
        best_c = c_grid[len(c_grid) // 2]
    else:
        skf = StratifiedKFold(n_splits=eff_splits, shuffle=True, random_state=seed)
        folds = list(skf.split(x_tr, y_tr))
        c_scores: list[float] = []
        for c_val in c_grid:
            accs: list[float] = []
            for tr_idx, va_idx in folds:
                scaler = StandardScaler()
                x_f_tr = scaler.fit_transform(x_tr[tr_idx])
                x_f_va = scaler.transform(x_tr[va_idx])
                clf = LogisticRegression(C=c_val, max_iter=1000, random_state=seed)
                clf.fit(x_f_tr, y_tr[tr_idx])
                preds = clf.predict(x_f_va)
                accs.append(float(accuracy_score(y_tr[va_idx], preds)))
            c_scores.append(float(np.mean(accs)))
        best_c = c_grid[int(np.argmax(c_scores))]

    final_scaler = StandardScaler()
    x_tr_s = final_scaler.fit_transform(x_tr)
    x_te_s = final_scaler.transform(x_te)
    if len(cls_counts) < 2:
        # Degenerate single-class tiny subset.
        preds = np.full(len(y_te), y_tr[0], dtype=np.int64)
    else:
        clf = LogisticRegression(C=best_c, max_iter=1000, random_state=seed)
        clf.fit(x_tr_s, y_tr)
        preds = clf.predict(x_te_s)

    acc = float(accuracy_score(y_te, preds))
    macro_f1 = float(f1_score(y_te, preds, average="macro", zero_division=0))
    return {
        "best_c": float(best_c),
        "cv_splits_used": int(eff_splits) if not cv_fallback else 0,
        "cv_fallback": bool(cv_fallback),
        "accuracy": acc,
        "macro_f1": macro_f1,
        "n_train": int(len(y_tr)),
        "n_test": int(len(y_te)),
    }


def _stratified_subsample(
    strata: Sequence[Any] | np.ndarray,
    frac: float,
    seed: int,
) -> np.ndarray:
    n_total = len(strata)
    if frac >= 1.0:
        return np.arange(n_total, dtype=np.int64)
    target_n = max(1, int(round(n_total * frac)))
    if target_n >= n_total:
        return np.arange(n_total, dtype=np.int64)

    groups: dict[Any, list[int]] = defaultdict(list)
    for idx, key in enumerate(strata):
        groups[key].append(idx)

    rng = np.random.default_rng(seed)
    keys = sorted(groups.keys(), key=str)
    for k in keys:
        rng.shuffle(groups[k])

    selected: list[int] = []
    if target_n >= len(keys):
        # Guarantee at least 1 sample per stratum when budget permits.
        alloc = {k: 1 for k in keys}
        remaining = target_n - len(keys)
        capacities = {k: len(groups[k]) - 1 for k in keys}
        total_cap = sum(capacities.values())
        if remaining > 0 and total_cap > 0:
            # Largest-remainder proportional allocation.
            raw = {k: remaining * (capacities[k] / total_cap) for k in keys}
            floors = {k: min(capacities[k], int(np.floor(raw[k]))) for k in keys}
            for k in keys:
                alloc[k] += floors[k]
            leftover = target_n - sum(alloc.values())
            order = sorted(keys, key=lambda k: (-(raw[k] - floors[k]), str(k)))
            for k in order:
                if leftover <= 0:
                    break
                if alloc[k] < len(groups[k]):
                    alloc[k] += 1
                    leftover -= 1
        for k in keys:
            selected.extend(groups[k][: alloc[k]])
    else:
        # Budget smaller than stratum count: sample distinct strata randomly.
        chosen_keys = rng.choice(len(keys), size=target_n, replace=False)
        for ki in sorted(chosen_keys.tolist()):
            selected.append(groups[keys[ki]][0])

    return np.asarray(sorted(selected), dtype=np.int64)


def run_label_efficiency_probe(
    task: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    fracs: Sequence[float] = (0.01, 0.05, 0.10, 1.0),
    seeds: Sequence[int] = (0, 1, 2, 3, 4),
    countries_train: Sequence[Any] | np.ndarray | None = None,
    countries_test: Sequence[Any] | np.ndarray | None = None,
    urban_rural_train: Sequence[int] | np.ndarray | None = None,
    urban_rural_test: Sequence[int] | np.ndarray | None = None,
    alphas: Sequence[float] | np.ndarray | None = None,
    cs: Sequence[float] = (1e-3, 1e-2, 1e-1, 1.0, 10.0),
    n_splits: int = 5,
) -> dict[str, Any]:
    """Evaluate label efficiency across train fractions and random seeds."""
    task_l = task.lower()
    if task_l not in ("dhs", "eurosat"):
        raise ValueError(f"task must be 'dhs' or 'eurosat', got {task!r}")

    if task_l == "dhs":
        if countries_train is None or countries_test is None:
            raise ValueError("DHS probe requires countries_train and countries_test.")
        c_tr = _to_str_array(countries_train)
        c_te = _to_str_array(countries_test)
        if urban_rural_train is not None:
            ur_tr = np.asarray(urban_rural_train, dtype=np.int64)
            strata = [f"{c}__{int(u)}" for c, u in zip(c_tr, ur_tr, strict=True)]
        else:
            strata = c_tr.tolist()
        metric_keys = (
            "pooled_r2",
            "within_country_r2",
            "spearman_rho",
            "rmse",
            "urban_r2",
            "rural_r2",
        )
    else:
        strata = [int(y) for y in y_train]
        metric_keys = ("accuracy", "macro_f1")

    results_by_frac: dict[str, Any] = {}
    for frac in fracs:
        frac_f = float(frac)
        per_seed: list[dict[str, Any]] = []
        for s in seeds:
            sub_idx = _stratified_subsample(strata, frac=frac_f, seed=int(s))
            if task_l == "dhs":
                res = fit_dhs_ridge_cv(
                    X_train=X_train[sub_idx],
                    y_train=y_train[sub_idx],
                    countries_train=c_tr[sub_idx],
                    X_test=X_test,
                    y_test=y_test,
                    countries_test=c_te,
                    urban_rural_test=urban_rural_test,
                    alphas=alphas,
                    n_splits=n_splits,
                )
            else:
                res = fit_eurosat_logreg_cv(
                    X_train=X_train[sub_idx],
                    y_train=y_train[sub_idx],
                    X_test=X_test,
                    y_test=y_test,
                    cs=cs,
                    seed=int(s),
                    n_splits=min(3, n_splits),
                )
            res["seed"] = int(s)
            per_seed.append(res)

        mean_dict: dict[str, float | None] = {}
        std_dict: dict[str, float | None] = {}
        for mk in metric_keys:
            vals = [float(r[mk]) for r in per_seed if r.get(mk) is not None]
            if vals:
                mean_dict[mk] = float(np.mean(vals))
                std_dict[mk] = float(np.std(vals))
            else:
                mean_dict[mk] = None
                std_dict[mk] = None

        results_by_frac[f"{frac_f:g}"] = {
            "frac": frac_f,
            "n_train": int(per_seed[0]["n_train"]) if per_seed else 0,
            "mean": mean_dict,
            "std": std_dict,
            "per_seed": per_seed,
        }

    return {"task": task_l, "fracs": results_by_frac}
