"""Country-level data splitting and leakage guards for SustainBench DHS."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.model_selection import GroupKFold

BAND_NAMES: list[str] = [
    "BLUE",
    "GREEN",
    "RED",
    "SWIR1",
    "SWIR2",
    "TEMP1",
    "NIR",
    "NIGHTLIGHTS",
]
NTL_CHANNEL_IDX: int = 7


def _normalize_country_labels(countries: Sequence[Any] | np.ndarray) -> np.ndarray:
    """Convert country labels (bytes, str, int) into a 1D string array."""
    out = []
    for c in countries:
        if isinstance(c, (bytes, np.bytes_)):
            out.append(c.decode("utf-8"))
        else:
            out.append(str(c))
    return np.asarray(out, dtype=object)


def compute_split_hash(
    train_countries: Sequence[str],
    test_countries: Sequence[str],
    seed: int,
) -> str:
    """Compute a deterministic SHA-256 hash identifying a country split."""
    payload = {
        "seed": int(seed),
        "test_countries": sorted(str(c) for c in test_countries),
        "train_countries": sorted(str(c) for c in train_countries),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def assert_zero_country_overlap(
    train_countries: Sequence[Any],
    test_countries: Sequence[Any],
) -> None:
    """Raise ValueError if either side is empty or any country appears in both splits."""
    train_set = set(_normalize_country_labels(train_countries).tolist())
    test_set = set(_normalize_country_labels(test_countries).tolist())
    if not train_set:
        raise ValueError("train_countries must not be empty.")
    if not test_set:
        raise ValueError("test_countries must not be empty.")
    overlap = sorted(train_set & test_set)
    if overlap:
        raise ValueError(
            f"Country leakage detected! Countries in both train and test: {overlap}"
        )


def make_country_split(
    countries: Sequence[Any] | np.ndarray,
    urban_rural: Sequence[Any] | np.ndarray | None = None,
    test_frac: float = 0.20,
    seed: int = 42,
    n_restarts: int = 128,
) -> dict[str, Any]:
    """Create a fixed country-grouped train/test split (~test_frac of clusters).

    No country is ever split across train and test. Uses deterministic greedy
    selection with randomized tie-breaking restarts to match the target cluster
    fraction (and urban fraction when ``urban_rural`` is supplied).
    """
    if not (0.0 < test_frac < 1.0):
        raise ValueError(f"test_frac must be in (0, 1), got {test_frac}")

    c_arr = _normalize_country_labels(countries)
    n_total = len(c_arr)
    if n_total == 0:
        raise ValueError("countries must not be empty.")

    u_arr: np.ndarray | None = None
    global_urban_frac: float | None = None
    if urban_rural is not None:
        u_arr = np.asarray(urban_rural, dtype=np.float64)
        if len(u_arr) != n_total:
            raise ValueError(
                f"urban_rural length ({len(u_arr)}) != countries length ({n_total})"
            )
        global_urban_frac = float(np.mean(u_arr))

    unique_countries = sorted(set(c_arr.tolist()))
    if len(unique_countries) < 2:
        raise ValueError(
            f"Need at least 2 unique countries to split, got {len(unique_countries)}."
        )

    counts: dict[str, int] = {}
    urban_sums: dict[str, float] = {}
    for c in unique_countries:
        mask = c_arr == c
        counts[c] = int(np.sum(mask))
        if u_arr is not None:
            urban_sums[c] = float(np.sum(u_arr[mask]))

    target_test = test_frac * n_total
    rng = np.random.default_rng(seed)

    def _score(test_count: int, test_urban_sum: float) -> float:
        frac_err = abs(test_count - target_test) / n_total
        if global_urban_frac is None or test_count == 0:
            return frac_err
        urban_err = abs((test_urban_sum / test_count) - global_urban_frac)
        return frac_err + 0.25 * urban_err

    best_test: list[str] | None = None
    best_score = float("inf")

    for restart in range(n_restarts):
        order = unique_countries.copy()
        if restart == 0:
            # Start with descending cluster count for a strong deterministic baseline.
            order.sort(key=lambda c: (-counts[c], c))
        else:
            rng.shuffle(order)

        # Greedy subset build: evaluate adding each country vs leaving it out.
        selected: list[str] = []
        cur_count = 0
        cur_urban = 0.0
        for idx, c in enumerate(order):
            remaining = len(order) - idx - 1
            if len(selected) == 0 and remaining == 0:
                # Must keep at least 1 country in test.
                selected.append(c)
                cur_count += counts[c]
                cur_urban += urban_sums.get(c, 0.0)
                continue
            if len(selected) == len(order) - 1:
                # Must keep at least 1 country in train.
                continue

            add_count = cur_count + counts[c]
            add_urban = cur_urban + urban_sums.get(c, 0.0)
            s_skip = _score(cur_count, cur_urban) if selected else float("inf")
            s_add = _score(add_count, add_urban)
            if s_add <= s_skip:
                selected.append(c)
                cur_count = add_count
                cur_urban = add_urban

        if not selected or len(selected) >= len(unique_countries):
            continue
        final_score = _score(cur_count, cur_urban)
        if final_score < best_score - 1e-12:
            best_score = final_score
            best_test = sorted(selected)

    assert best_test is not None
    test_set = set(best_test)
    train_countries = sorted(c for c in unique_countries if c not in test_set)
    test_countries = best_test
    assert_zero_country_overlap(train_countries, test_countries)

    n_test = sum(counts[c] for c in test_countries)
    n_train = n_total - n_test
    split_hash = compute_split_hash(train_countries, test_countries, seed)

    result: dict[str, Any] = {
        "train_countries": train_countries,
        "test_countries": test_countries,
        "n_train_clusters": int(n_train),
        "n_test_clusters": int(n_test),
        "test_frac_target": float(test_frac),
        "test_frac_actual": float(n_test / n_total),
        "seed": int(seed),
        "split_hash": split_hash,
    }
    if u_arr is not None:
        test_u = sum(urban_sums[c] for c in test_countries)
        train_u = float(np.sum(u_arr)) - test_u
        result["train_urban_frac"] = float(train_u / n_train)
        result["test_urban_frac"] = float(test_u / n_test)
    return result


def iter_country_group_kfold(
    countries: Sequence[Any] | np.ndarray,
    n_splits: int = 5,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield (train_idx, val_idx) grouped strictly by country via GroupKFold."""
    c_arr = _normalize_country_labels(countries)
    unique = set(c_arr.tolist())
    if len(unique) < 2:
        raise ValueError(
            f"Need at least 2 unique countries for GroupKFold, got {len(unique)}."
        )
    if len(unique) < n_splits:
        raise ValueError(
            f"Cannot run {n_splits}-fold country GroupKFold with only "
            f"{len(unique)} unique countries."
        )
    gkf = GroupKFold(n_splits=n_splits)
    dummy = np.zeros(len(c_arr), dtype=np.int8)
    for train_idx, val_idx in gkf.split(dummy, groups=c_arr):
        yield train_idx, val_idx


def save_country_splits(split_dict: dict[str, Any], path: str | Path) -> str:
    """Validate, hash-stamp, and atomically write a country split JSON file."""
    train_c = split_dict["train_countries"]
    test_c = split_dict["test_countries"]
    seed = int(split_dict["seed"])
    assert_zero_country_overlap(train_c, test_c)

    expected_hash = compute_split_hash(train_c, test_c, seed)
    if "split_hash" in split_dict and split_dict["split_hash"] != expected_hash:
        raise ValueError(
            "split_hash mismatch before save: "
            f"got {split_dict['split_hash']}, expected {expected_hash}"
        )

    out_dict = dict(split_dict)
    out_dict["train_countries"] = sorted(str(c) for c in train_c)
    out_dict["test_countries"] = sorted(str(c) for c in test_c)
    out_dict["split_hash"] = expected_hash

    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(out_dict, f, indent=2, sort_keys=True)
        f.write("\n")
    os.replace(tmp, dst)
    return expected_hash


def load_country_splits(path: str | Path) -> dict[str, Any]:
    """Load a country split JSON file and verify zero overlap and hash integrity."""
    src = Path(path)
    with src.open("r", encoding="utf-8") as f:
        data = json.load(f)

    assert_zero_country_overlap(data["train_countries"], data["test_countries"])
    expected_hash = compute_split_hash(
        data["train_countries"],
        data["test_countries"],
        int(data["seed"]),
    )
    if data.get("split_hash") != expected_hash:
        raise ValueError(
            f"Corrupted split file {src}: split_hash {data.get('split_hash')} "
            f"!= expected {expected_hash}"
        )
    return data
