"""Prepare SustainBench DHS multispectral shards with strict country splits.

Guarantees:
1. Never fits global all-country mean/std before saving shards.
2. Sanitizes NaN/Inf nodata values per band/image *before* bilinear resizing.
3. ``--dtype float32`` (default) stores raw finite resized values without baking
   in global scaling; ``--dtype float16`` applies fixed physical scaling only
   (never data-fit stats) and clips to ``[-10, 10]`` before casting.
4. Fits ``norm_stats.json`` strictly over train-country shards ONLY.
5. Enforces zero country overlap between train and test splits and records the
   split SHA-256 hash in both ``norm_stats.json`` and ``manifest.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

# Ensure repository root is importable when executed as a standalone script.
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.data.splits import (  # noqa: E402
    BAND_NAMES,
    NTL_CHANNEL_IDX,
    assert_zero_country_overlap,
    make_country_split,
    save_country_splits,
)

OPTICAL_BAND_IDXS: tuple[int, ...] = (0, 1, 2, 3, 4, 6)
THERMAL_BAND_IDX: int = 5
LOG1P_CHANNELS: tuple[int, ...] = (NTL_CHANNEL_IDX,)
EXPECTED_NUM_BANDS: int = len(BAND_NAMES)  # 8


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_nchw(images: np.ndarray) -> np.ndarray:
    """Ensure image array is shaped ``(N, C, H, W)`` with ``C == 8``."""
    if images.ndim != 4:
        raise ValueError(f"Expected 4D image array, got shape {images.shape}.")
    if images.shape[1] == EXPECTED_NUM_BANDS:
        return images
    if images.shape[-1] == EXPECTED_NUM_BANDS:
        return np.transpose(images, (0, 3, 1, 2))
    raise ValueError(
        f"Expected {EXPECTED_NUM_BANDS} channels on axis 1 or 3, got shape {images.shape}."
    )


def sanitize_image_bands(img: np.ndarray) -> tuple[np.ndarray, int]:
    """Replace non-finite values per channel with that image/channel median.

    If an entire channel is non-finite, fills with ``0.0``. Computed strictly
    within a single image so no information leaks across images or countries.
    """
    out = np.asarray(img, dtype=np.float32).copy()
    n_replaced = 0
    for c in range(out.shape[0]):
        band = out[c]
        finite_mask = np.isfinite(band)
        n_bad = int((~finite_mask).sum())
        if n_bad == 0:
            continue
        fill_val = float(np.median(band[finite_mask])) if finite_mask.any() else 0.0
        band[~finite_mask] = fill_val
        n_replaced += n_bad
    return out, n_replaced


def sanitize_all_images(images: np.ndarray) -> tuple[np.ndarray, int]:
    """Sanitize NaN/Inf nodata pixels across an ``(N, C, H, W)`` batch."""
    images = ensure_nchw(images)
    out = np.empty(images.shape, dtype=np.float32)
    total_replaced = 0
    for i in range(images.shape[0]):
        out[i], bad = sanitize_image_bands(images[i])
        total_replaced += bad
    return out, total_replaced


def resize_images_bilinear(
    images: np.ndarray,
    img_size: int,
    chunk_size: int = 256,
) -> np.ndarray:
    """Resize sanitized ``(N, C, H, W)`` float32 images using bilinear interpolation."""
    if images.shape[2] == img_size and images.shape[3] == img_size:
        return np.asarray(images, dtype=np.float32)
    n, c, _, _ = images.shape
    out = np.empty((n, c, img_size, img_size), dtype=np.float32)
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        tensor = torch.from_numpy(np.ascontiguousarray(images[start:end], dtype=np.float32))
        resized = F.interpolate(
            tensor,
            size=(img_size, img_size),
            mode="bilinear",
            align_corners=False,
        )
        out[start:end] = resized.numpy()
    return out


def apply_fixed_physical_scaling(
    images: np.ndarray,
    reflectance_scale: float = 10000.0,
    clip_min: float = -10.0,
    clip_max: float = 10.0,
) -> np.ndarray:
    """Apply fixed, non-data-fit physical scaling before casting to ``float16``.

    - Optical / SWIR / NIR bands (0, 1, 2, 3, 4, 6): divide by ``reflectance_scale``.
    - Thermal band (5): ``(x - 290.0) / 50.0`` if image median > 100 (Kelvin-like),
      else ``x / 50.0`` (Celsius/scaled anomaly).
    - Nightlights band (7): ``log1p(clip(x, 0, None))``.
    - Clips all channels to ``[clip_min, clip_max]``.
    """
    if reflectance_scale <= 0:
        raise ValueError(f"reflectance_scale must be > 0, got {reflectance_scale}.")
    out = np.asarray(images, dtype=np.float32).copy()
    for c in OPTICAL_BAND_IDXS:
        out[:, c, :, :] /= np.float32(reflectance_scale)
    # Per-image Kelvin check keeps scaling completely local and deterministic.
    for i in range(out.shape[0]):
        therm = out[i, THERMAL_BAND_IDX]
        if float(np.median(therm)) > 100.0:
            out[i, THERMAL_BAND_IDX] = (therm - np.float32(290.0)) / np.float32(50.0)
        else:
            out[i, THERMAL_BAND_IDX] = therm / np.float32(50.0)
    out[:, NTL_CHANNEL_IDX, :, :] = np.log1p(np.clip(out[:, NTL_CHANNEL_IDX, :, :], 0.0, None))
    np.clip(out, clip_min, clip_max, out=out)
    return out


def _compute_ntl_sensor_stats(
    values: np.ndarray,
    mask: np.ndarray,
) -> dict[str, Any] | None:
    """Compute summary stats for nightlights pixels matching a sensor mask."""
    if not np.any(mask):
        return None
    sub = values[mask].astype(np.float64, copy=False).ravel()
    if sub.size == 0:
        return None
    p50, p90, p99 = np.percentile(sub, [50.0, 90.0, 99.0])
    return {
        "n_clusters": int(mask.sum()),
        "mean": float(sub.mean()),
        "std": float(sub.std()),
        "p50": float(p50),
        "p90": float(p90),
        "p99": float(p99),
        "frac_positive": float((sub > 0).mean()),
    }


def compute_train_norm_stats(
    train_images: np.ndarray,
    train_meta: dict[str, np.ndarray],
    split_hash: str,
    dtype_str: str,
    physical_scaling_applied: bool,
    band_names: list[str] | None = None,
    reflectance_scale: float | None = None,
    log1p_channels: tuple[int, ...] | list[int] | None = LOG1P_CHANNELS,
    log1p_applied_in_shard: bool = False,
    chunk_size: int = 512,
    sample_cap_per_band: int = 2_000_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute per-band normalization statistics strictly on train-country shards.

    Never accepts or touches test-split tiles. Uses ``float64`` accumulators
    for numerical stability on large multispectral arrays. When
    ``log1p_applied_in_shard`` is ``False``, applies ``log1p(clip(x, 0, None))``
    on a working copy of each channel in ``log1p_channels`` so statistics match
    ``DHSShardDataset`` without mutating raw ``float32`` shards or double-applying
    ``log1p`` on ``float16`` shards.
    """
    names = list(band_names) if band_names is not None else list(BAND_NAMES)
    n, c, h, w = train_images.shape
    if n == 0:
        raise ValueError("Cannot compute norm stats on empty train split.")
    if c != len(names):
        raise ValueError(f"Expected {len(names)} channels, got {c}.")

    log1p_list = [int(ch) for ch in (log1p_channels or ())]
    needs_log1p = set(log1p_list) if not log1p_applied_in_shard else set()

    total_pixels = n * h * w
    sum_c = np.zeros(c, dtype=np.float64)
    sumsq_c = np.zeros(c, dtype=np.float64)
    min_c = np.full(c, np.inf, dtype=np.float64)
    max_c = np.full(c, -np.inf, dtype=np.float64)

    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        chunk = np.array(train_images[start:end], dtype=np.float64, copy=True)
        if not np.isfinite(chunk).all():
            raise ValueError(f"Non-finite values found in train_images[{start}:{end}].")
        for ch in needs_log1p:
            if 0 <= ch < c:
                chunk[:, ch, :, :] = np.log1p(np.clip(chunk[:, ch, :, :], 0.0, None))
        sum_c += chunk.sum(axis=(0, 2, 3))
        sumsq_c += np.square(chunk).sum(axis=(0, 2, 3))
        min_c = np.minimum(min_c, chunk.min(axis=(0, 2, 3)))
        max_c = np.maximum(max_c, chunk.max(axis=(0, 2, 3)))

    mean_c = sum_c / total_pixels
    var_c = np.maximum(sumsq_c / total_pixels - np.square(mean_c), 0.0)
    std_c = np.sqrt(var_c)

    # Exact percentiles when small; deterministic uniform pixel subsample when huge.
    rng = np.random.default_rng(seed)
    p01_list: list[float] = []
    p99_list: list[float] = []
    if total_pixels <= sample_cap_per_band:
        flat_idx = None
    else:
        flat_idx = rng.choice(total_pixels, size=sample_cap_per_band, replace=False)

    for ch in range(c):
        vals = np.array(train_images[:, ch, :, :], dtype=np.float32, copy=True).ravel()
        if ch in needs_log1p:
            vals = np.log1p(np.clip(vals, 0.0, None))
        if flat_idx is not None:
            vals = vals[flat_idx]
        p01, p99 = np.percentile(vals, [1.0, 99.0])
        p01_list.append(float(p01))
        p99_list.append(float(p99))

    sensor_stats: dict[str, Any] = {}
    if "is_viirs" in train_meta and c > NTL_CHANNEL_IDX:
        is_viirs = np.asarray(train_meta["is_viirs"]).astype(bool)
        ntl = np.array(train_images[:, NTL_CHANNEL_IDX, :, :], dtype=np.float32, copy=True)
        if NTL_CHANNEL_IDX in needs_log1p:
            ntl = np.log1p(np.clip(ntl, 0.0, None))
        viirs_st = _compute_ntl_sensor_stats(ntl, is_viirs)
        dmsp_st = _compute_ntl_sensor_stats(ntl, ~is_viirs)
        if viirs_st is not None:
            sensor_stats["viirs"] = viirs_st
        if dmsp_st is not None:
            sensor_stats["dmsp"] = dmsp_st

    return {
        "computed_on": "train_countries_only",
        "split_hash": split_hash,
        "dtype": dtype_str,
        "physical_scaling_applied": bool(physical_scaling_applied),
        "log1p_channels": log1p_list,
        "log1p_applied_in_shard": bool(log1p_applied_in_shard),
        "reflectance_scale": (
            float(reflectance_scale)
            if physical_scaling_applied and reflectance_scale is not None
            else None
        ),
        "already_standardized": False,
        "band_names": names,
        "n_train_clusters": int(n),
        "mean": [float(v) for v in mean_c],
        "std": [float(v) for v in std_c],
        "p01": p01_list,
        "p99": p99_list,
        "min": [float(v) for v in min_c],
        "max": [float(v) for v in max_c],
        "sensor_stats": sensor_stats,
    }


def generate_mock_dhs(
    n_clusters: int = 240,
    n_countries: int = 12,
    raw_size: int = 128,
    seed: int = 42,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Generate realistic synthetic 8-band DHS-like clusters with DMSP/VIIRS mix."""
    if n_countries < 2:
        raise ValueError(f"n_countries must be >= 2, got {n_countries}.")
    if n_clusters < n_countries:
        raise ValueError(f"n_clusters ({n_clusters}) must be >= n_countries ({n_countries}).")

    rng = np.random.default_rng(seed)
    country_names = np.array([f"MOCK_C{i:02d}" for i in range(n_countries)])
    # Assign slightly imbalanced cluster counts per country.
    base_counts = np.full(n_countries, n_clusters // n_countries, dtype=np.int64)
    base_counts[: n_clusters % n_countries] += 1
    countries = np.repeat(country_names, base_counts)
    rng.shuffle(countries)

    country_to_wealth = {c: float(rng.normal(0.0, 0.8)) for c in country_names}
    country_to_lat = {c: float(rng.uniform(-15.0, 15.0)) for c in country_names}
    country_to_lon = {c: float(rng.uniform(0.0, 38.0)) for c in country_names}

    urban_rural = (rng.random(n_clusters) < 0.35).astype(np.int64)
    year = rng.integers(2009, 2017, size=n_clusters, dtype=np.int64)
    is_viirs = (year >= 2012).astype(np.int64)

    lat = np.array([country_to_lat[c] + rng.normal(0.0, 1.5) for c in countries], dtype=np.float32)
    lon = np.array([country_to_lon[c] + rng.normal(0.0, 1.5) for c in countries], dtype=np.float32)
    wealth = np.array(
        [
            country_to_wealth[c] + 1.1 * u + float(rng.normal(0.0, 0.45))
            for c, u in zip(countries, urban_rural)
        ],
        dtype=np.float32,
    )
    cluster_id = np.array([f"{c}_{y}_{i:05d}" for i, (c, y) in enumerate(zip(countries, year))])

    images = np.empty((n_clusters, EXPECTED_NUM_BANDS, raw_size, raw_size), dtype=np.float32)
    yy, xx = np.mgrid[0:raw_size, 0:raw_size].astype(np.float32)
    dist2 = np.square((yy - raw_size / 2.0) / (raw_size / 4.0)) + np.square(
        (xx - raw_size / 2.0) / (raw_size / 4.0)
    )
    spatial_blob = np.exp(-0.5 * dist2)

    for i in range(n_clusters):
        u = float(urban_rural[i])
        w_val = float(wealth[i])
        # Optical / SWIR / NIR raw Landsat-like reflectance (0..12000).
        for ch in OPTICAL_BAND_IDXS:
            base = 1200.0 + 400.0 * ch + 300.0 * w_val + 500.0 * u * spatial_blob
            noise = rng.normal(0.0, 350.0, size=(raw_size, raw_size))
            images[i, ch] = np.clip(base + noise, -50.0, 12000.0)
        # Thermal band in Kelvin (~285..315 K).
        images[i, THERMAL_BAND_IDX] = (
            294.0 + 3.0 * u * spatial_blob + rng.normal(0.0, 2.5, size=(raw_size, raw_size))
        )
        # Nightlights: mixed DMSP (pre-2012, 0..63) vs VIIRS (2012+, heavy-tailed).
        if is_viirs[i] == 1:
            lam = max(0.05, 0.2 + 1.8 * u + 0.4 * max(w_val, 0.0))
            ntl = np.where(
                rng.random((raw_size, raw_size)) < (0.75 - 0.35 * u),
                0.0,
                rng.exponential(scale=lam, size=(raw_size, raw_size)) * (0.3 + 2.0 * spatial_blob),
            )
            if u > 0.5:
                # Realistic urban radiance spike.
                ntl[raw_size // 2, raw_size // 2] = 120.0 + float(rng.uniform(0.0, 80.0))
            images[i, NTL_CHANNEL_IDX] = ntl.astype(np.float32)
        else:
            dmsp = np.clip(
                (5.0 + 38.0 * u) * spatial_blob + rng.normal(0.0, 3.0, size=(raw_size, raw_size)),
                0.0,
                63.0,
            )
            images[i, NTL_CHANNEL_IDX] = dmsp.astype(np.float32)

    # Inject NaN / +/-Inf nodata pixels (incl. one entire invalid channel) to test sanitization.
    n_corrupt = max(4, n_clusters // 12)
    for i in range(n_corrupt):
        ch = int(i % EXPECTED_NUM_BANDS)
        images[i, ch, 0:4, 0:4] = np.nan
        images[i, ch, 5:7, 5:7] = np.inf
        images[i, ch, 8:10, 8:10] = -np.inf
    # One single-channel all-NaN edge case (must fill with 0.0 cleanly).
    images[0, 3, :, :] = np.nan

    meta = {
        "wealth": wealth,
        "country": countries.astype(str),
        "urban_rural": urban_rural,
        "year": year,
        "is_viirs": is_viirs,
        "lat": lat,
        "lon": lon,
        "cluster_id": cluster_id.astype(str),
    }
    return images, meta


def _pick_key(data: Any, candidates: tuple[str, ...], required: bool = True) -> np.ndarray | None:
    keys = set(data.keys())
    for k in candidates:
        if k in keys:
            return np.asarray(data[k])
    if required:
        raise ValueError(
            f"Could not find any of keys {candidates} in archive (available: {sorted(keys)})."
        )
    return None


def _load_single_npz(path: Path) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    with np.load(path, allow_pickle=True) as z:
        imgs = _pick_key(z, ("images", "imgs", "X", "x"), required=True)
        assert imgs is not None
        imgs = ensure_nchw(imgs)
        n = imgs.shape[0]

        wealth = _pick_key(z, ("wealth", "asset_index", "wealthpooled", "y"), required=True)
        country = _pick_key(z, ("country", "countries", "country_name"), required=True)
        urban_raw = _pick_key(z, ("urban_rural", "urban", "rural"), required=False)
        if urban_raw is None:
            urban_rural = np.zeros(n, dtype=np.int64)
        elif "rural" in z.files and "urban" not in z.files and "urban_rural" not in z.files:
            urban_rural = (1 - np.asarray(urban_raw).astype(np.int64)).clip(0, 1)
        else:
            urban_rural = np.asarray(urban_raw).astype(np.int64)

        year_raw = _pick_key(z, ("year", "survey_year", "years"), required=False)
        year = (
            np.asarray(year_raw, dtype=np.int64)
            if year_raw is not None
            else np.zeros(n, dtype=np.int64)
        )
        is_viirs_raw = _pick_key(z, ("is_viirs",), required=False)
        is_viirs = (
            np.asarray(is_viirs_raw, dtype=np.int64)
            if is_viirs_raw is not None
            else (year >= 2012).astype(np.int64)
        )
        lat_raw = _pick_key(z, ("lat", "lats", "latitude"), required=False)
        lon_raw = _pick_key(z, ("lon", "lons", "longitude"), required=False)
        lat = (
            np.asarray(lat_raw, dtype=np.float32)
            if lat_raw is not None
            else np.zeros(n, dtype=np.float32)
        )
        lon = (
            np.asarray(lon_raw, dtype=np.float32)
            if lon_raw is not None
            else np.zeros(n, dtype=np.float32)
        )

        cid_raw = _pick_key(z, ("cluster_id", "cluster_ids", "id", "ids"), required=False)
        assert country is not None and wealth is not None
        country_str = np.array([str(c) for c in country], dtype=str)
        if cid_raw is None:
            cluster_id = np.array(
                [f"{c}_{y}_{i:06d}" for i, (c, y) in enumerate(zip(country_str, year))],
                dtype=str,
            )
        else:
            cluster_id = np.array([str(c) for c in cid_raw], dtype=str)

        meta = {
            "wealth": np.asarray(wealth, dtype=np.float32),
            "country": country_str,
            "urban_rural": urban_rural,
            "year": year,
            "is_viirs": is_viirs,
            "lat": lat,
            "lon": lon,
            "cluster_id": cluster_id,
        }
    return imgs, meta


def load_real_dhs_data(input_path: Path) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Load real SustainBench DHS `.npz` archive or directory of `.npz` files."""
    if not input_path.exists():
        raise FileNotFoundError(
            f"DHS input path not found: {input_path}\n"
            "Download SustainBench DHS (Yeh et al. 2020 / DHS_OOC) `.npz` archives "
            "or run with `--mock` for local pipeline verification."
        )
    if input_path.is_file():
        if input_path.suffix != ".npz":
            raise ValueError(
                f"Unsupported archive format '{input_path.suffix}'. "
                "Provide a `.npz` file or directory of `.npz` files."
            )
        return _load_single_npz(input_path)

    npz_files = sorted(input_path.rglob("*.npz"))
    if not npz_files:
        raise FileNotFoundError(
            f"No `.npz` files found under {input_path}. "
            "Extract SustainBench DHS `.npz` archives there or run with `--mock`."
        )
    all_imgs: list[np.ndarray] = []
    meta_lists: dict[str, list[np.ndarray]] = {}
    for p in npz_files:
        imgs, meta = _load_single_npz(p)
        all_imgs.append(imgs)
        for k, v in meta.items():
            meta_lists.setdefault(k, []).append(v)
    merged_meta = {k: np.concatenate(v, axis=0) for k, v in meta_lists.items()}
    return np.concatenate(all_imgs, axis=0), merged_meta


def subsample_country_stratified(
    meta: dict[str, np.ndarray],
    max_clusters: int,
    seed: int = 42,
) -> np.ndarray:
    """Select up to ``max_clusters`` indices stratified by ``(country, urban_rural)``.

    Never slices sequentially (which silently drops tail countries).
    """
    n_total = len(meta["country"])
    if max_clusters >= n_total:
        return np.arange(n_total, dtype=np.int64)
    if max_clusters <= 0:
        raise ValueError(f"max_clusters must be positive, got {max_clusters}.")

    print(
        f"WARNING: --max-clusters={max_clusters} subsamples {n_total} clusters "
        "using (country, urban_rural)-stratified sampling (never tail truncation). "
        "Default None uses all clusters."
    )
    rng = np.random.default_rng(seed)
    countries = meta["country"]
    urban = meta["urban_rural"]

    # Build strata map: (country, urban_rural) -> shuffled indices.
    strata: dict[tuple[str, int], np.ndarray] = {}
    for c in sorted(set(countries.tolist())):
        for u in (0, 1):
            idx = np.where((countries == c) & (urban == u))[0]
            if idx.size > 0:
                strata[(str(c), u)] = rng.permutation(idx)

    # Proportional allocation via largest-remainder method.
    keys = sorted(strata.keys())
    raw_alloc = {k: strata[k].size * max_clusters / n_total for k in keys}
    alloc = {k: int(np.floor(raw_alloc[k])) for k in keys}
    remainder = max_clusters - sum(alloc.values())
    order = sorted(keys, key=lambda k: raw_alloc[k] - alloc[k], reverse=True)
    for k in order:
        if remainder <= 0:
            break
        if alloc[k] < strata[k].size:
            alloc[k] += 1
            remainder -= 1

    # Ensure no country disappears completely if budget allows.
    countries_present = {k[0] for k in keys if alloc[k] > 0}
    missing_countries = sorted({k[0] for k in keys} - countries_present)
    if missing_countries and max_clusters >= len({k[0] for k in keys}):
        for mc in missing_countries:
            donor = max(
                (k for k in keys if alloc[k] > 1),
                key=lambda k: alloc[k],
                default=None,
            )
            receiver = next((k for k in keys if k[0] == mc and strata[k].size > 0), None)
            if donor is not None and receiver is not None:
                alloc[donor] -= 1
                alloc[receiver] += 1

    selected = np.concatenate([strata[k][: alloc[k]] for k in keys if alloc[k] > 0])
    selected.sort()
    return selected


def build_shards(
    output_dir: Path,
    splits_path: Path,
    *,
    input_path: Path | None = None,
    img_size: int = 96,
    dtype_str: str = "float32",
    test_frac: float = 0.20,
    seed: int = 42,
    max_clusters: int | None = None,
    mock: bool = False,
    mock_n_clusters: int = 240,
    mock_n_countries: int = 12,
    dry_run: bool = False,
    reflectance_scale: float = 10000.0,
) -> dict[str, Any]:
    """End-to-end shard preparation pipeline; returns manifest dict."""
    if dtype_str not in {"float32", "float16"}:
        raise ValueError(f"Unsupported dtype: {dtype_str}.")

    if dry_run:
        if mock:
            mock_n_clusters = min(mock_n_clusters, 40)
            mock_n_countries = min(mock_n_countries, 5)
        elif max_clusters is None:
            max_clusters = 40

    if mock:
        raw_images, meta = generate_mock_dhs(
            n_clusters=mock_n_clusters,
            n_countries=mock_n_countries,
            raw_size=max(img_size, 128),
            seed=seed,
        )
    else:
        if input_path is None:
            raise ValueError(
                "Either pass --input-path pointing to SustainBench DHS `.npz` files "
                "or pass --mock for synthetic local pipeline verification."
            )
        raw_images, meta = load_real_dhs_data(input_path)

    if max_clusters is not None:
        keep_idx = subsample_country_stratified(meta, max_clusters=max_clusters, seed=seed)
        raw_images = raw_images[keep_idx]
        meta = {k: v[keep_idx] for k, v in meta.items()}

    # 1. Strict country-level split (NEVER split a country across train/test).
    split_dict = make_country_split(
        countries=meta["country"],
        urban_rural=meta["urban_rural"],
        test_frac=test_frac,
        seed=seed,
    )
    train_countries = list(split_dict["train_countries"])
    test_countries = list(split_dict["test_countries"])
    assert_zero_country_overlap(train_countries, test_countries)

    train_country_set = set(train_countries)
    test_country_set = set(test_countries)
    train_mask = np.array([str(c) in train_country_set for c in meta["country"]], dtype=bool)
    test_mask = np.array([str(c) in test_country_set for c in meta["country"]], dtype=bool)
    assert train_mask.any() and test_mask.any(), "Split produced an empty train or test set."
    assert not np.any(train_mask & test_mask), "Cluster assigned to both train and test!"

    # 2. Sanitize NaN/Inf per image/channel BEFORE bilinear resizing.
    clean_images, n_replaced = sanitize_all_images(raw_images)

    # 3. Bilinear resize to target resolution.
    resized_images = resize_images_bilinear(clean_images, img_size=img_size)

    # 4. Optional fixed physical scaling for float16 (NO data-fit global stats!).
    physical_scaling = dtype_str == "float16"
    if physical_scaling:
        final_images = apply_fixed_physical_scaling(
            resized_images, reflectance_scale=reflectance_scale
        ).astype(np.float16)
    else:
        final_images = resized_images.astype(np.float32)

    if not np.isfinite(final_images).all():
        raise RuntimeError("Non-finite values survived sanitization/scaling!")

    # Split arrays & metadata.
    train_images = np.ascontiguousarray(final_images[train_mask])
    test_images = np.ascontiguousarray(final_images[test_mask])

    all_countries_sorted = sorted(set(train_countries) | set(test_countries))
    country_to_idx = {c: i for i, c in enumerate(all_countries_sorted)}
    country_idx_all = np.array([country_to_idx[str(c)] for c in meta["country"]], dtype=np.int64)

    def _subset_meta(mask: np.ndarray) -> dict[str, np.ndarray]:
        return {
            "wealth": meta["wealth"][mask].astype(np.float32),
            "country": meta["country"][mask].astype(str),
            "country_idx": country_idx_all[mask].astype(np.int64),
            "urban_rural": meta["urban_rural"][mask].astype(np.int64),
            "year": meta["year"][mask].astype(np.int64),
            "is_viirs": meta["is_viirs"][mask].astype(np.int64),
            "lat": meta["lat"][mask].astype(np.float32),
            "lon": meta["lon"][mask].astype(np.float32),
            "cluster_id": meta["cluster_id"][mask].astype(str),
        }

    train_meta = _subset_meta(train_mask)
    test_meta = _subset_meta(test_mask)

    # Persist splits file first so manifest records its exact SHA-256.
    output_dir.mkdir(parents=True, exist_ok=True)
    splits_path.parent.mkdir(parents=True, exist_ok=True)
    split_hash = save_country_splits(split_dict, splits_path)
    splits_file_sha = sha256_file(splits_path)

    # 5. Compute norm_stats.json STRICTLY over train-country shards ONLY.
    log1p_applied_in_shard = physical_scaling
    norm_stats = compute_train_norm_stats(
        train_images=train_images,
        train_meta=train_meta,
        split_hash=split_hash,
        dtype_str=dtype_str,
        physical_scaling_applied=physical_scaling,
        band_names=list(BAND_NAMES),
        reflectance_scale=reflectance_scale,
        log1p_channels=LOG1P_CHANNELS,
        log1p_applied_in_shard=log1p_applied_in_shard,
        seed=seed,
    )

    # Save shards, metadata, stats, and manifest.
    np.save(output_dir / "train_images.npy", train_images)
    np.save(output_dir / "test_images.npy", test_images)
    np.savez(output_dir / "train_meta.npz", **train_meta)
    np.savez(output_dir / "test_meta.npz", **test_meta)

    with (output_dir / "norm_stats.json").open("w", encoding="utf-8") as f:
        json.dump(norm_stats, f, indent=2)

    manifest = {
        "split_hash": split_hash,
        "splits_path": str(splits_path),
        "splits_sha256": splits_file_sha,
        "dtype": dtype_str,
        "img_size": int(img_size),
        "n_train": int(train_images.shape[0]),
        "n_test": int(test_images.shape[0]),
        "n_train_countries": len(train_countries),
        "n_test_countries": len(test_countries),
        "train_countries": train_countries,
        "test_countries": test_countries,
        "band_names": list(BAND_NAMES),
        "physical_scaling_applied": bool(physical_scaling),
        "log1p_channels": list(LOG1P_CHANNELS),
        "log1p_applied_in_shard": bool(log1p_applied_in_shard),
        "reflectance_scale": float(reflectance_scale) if physical_scaling else None,
        "seed": int(seed),
        "max_clusters": int(max_clusters) if max_clusters is not None else None,
        "sanitized_nonfinite_pixels": int(n_replaced),
        "is_mock": bool(mock),
        "dry_run": bool(dry_run),
    }
    with (output_dir / "manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare SustainBench DHS shards for Econ-JEPA.")
    parser.add_argument(
        "--input-path",
        type=Path,
        default=None,
        help="Path to SustainBench DHS .npz archive or directory of .npz files.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("data/shards"))
    parser.add_argument(
        "--splits-path",
        type=Path,
        default=Path("data/splits/country_splits.json"),
    )
    parser.add_argument("--img-size", type=int, default=96)
    parser.add_argument("--dtype", choices=["float32", "float16"], default="float32")
    parser.add_argument("--test-frac", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--max-clusters",
        type=int,
        default=None,
        help="Optional country-stratified cap (default None uses all clusters).",
    )
    parser.add_argument("--mock", action="store_true", help="Generate synthetic DHS-like data.")
    parser.add_argument("--mock-n-clusters", type=int, default=240)
    parser.add_argument("--mock-n-countries", type=int, default=12)
    parser.add_argument("--dry-run", action="store_true", help="Run a tiny pipeline check.")
    parser.add_argument(
        "--reflectance-scale",
        type=float,
        default=10000.0,
        help="Fixed physical divisor for Landsat reflectance bands when --dtype float16.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    manifest = build_shards(
        output_dir=args.output_dir,
        splits_path=args.splits_path,
        input_path=args.input_path,
        img_size=args.img_size,
        dtype_str=args.dtype,
        test_frac=args.test_frac,
        seed=args.seed,
        max_clusters=args.max_clusters,
        mock=args.mock,
        mock_n_clusters=args.mock_n_clusters,
        mock_n_countries=args.mock_n_countries,
        dry_run=args.dry_run,
        reflectance_scale=args.reflectance_scale,
    )
    print(
        f"[prepare_dhs_shards] Saved {manifest['n_train']} train "
        f"({manifest['n_train_countries']} countries) "
        f"/ {manifest['n_test']} test ({manifest['n_test_countries']} countries) shards "
        f"({manifest['dtype']}, {manifest['img_size']}x{manifest['img_size']}, "
        f"sanitized={manifest['sanitized_nonfinite_pixels']} bad px, "
        f"split_hash={manifest['split_hash'][:12]}) -> {args.output_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
