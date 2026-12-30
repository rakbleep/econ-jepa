"""Data loading, country-level splitting, and multispectral transforms for Econ-JEPA."""

from src.data.dhs_dataset import DHSShardDataset
from src.data.eurosat_dataset import EuroSATDataset, build_stratified_split_indices
from src.data.splits import (
    BAND_NAMES,
    NTL_CHANNEL_IDX,
    assert_zero_country_overlap,
    compute_split_hash,
    iter_country_group_kfold,
    load_country_splits,
    make_country_split,
    save_country_splits,
)
from src.data.transforms import (
    SatelliteBasicTransform,
    SatelliteEvalTransform,
    SatelliteMultiCropTransform,
    apply_ntl_dropout,
    normalize_with_stats,
)

__all__ = [
    "BAND_NAMES",
    "NTL_CHANNEL_IDX",
    "DHSShardDataset",
    "EuroSATDataset",
    "SatelliteBasicTransform",
    "SatelliteEvalTransform",
    "SatelliteMultiCropTransform",
    "apply_ntl_dropout",
    "assert_zero_country_overlap",
    "build_stratified_split_indices",
    "compute_split_hash",
    "iter_country_group_kfold",
    "load_country_splits",
    "make_country_split",
    "normalize_with_stats",
    "save_country_splits",
]
