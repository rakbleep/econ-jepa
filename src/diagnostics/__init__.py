"""Representation collapse diagnostics and downstream linear probes for Econ-JEPA."""

from src.diagnostics.collapse import RollingFeatureBuffer, compute_collapse_metrics
from src.diagnostics.probes import (
    extract_features,
    fit_dhs_ridge_cv,
    fit_eurosat_logreg_cv,
    run_label_efficiency_probe,
    within_country_r2,
)

__all__ = [
    "RollingFeatureBuffer",
    "compute_collapse_metrics",
    "extract_features",
    "fit_dhs_ridge_cv",
    "fit_eurosat_logreg_cv",
    "run_label_efficiency_probe",
    "within_country_r2",
]
