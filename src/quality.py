"""Batch-level analytical quality summaries for LC-HR-MS screening inputs.

These metrics describe signal availability only. They are not disease-risk scores
and do not replace instrument-specific laboratory QC procedures.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def build_batch_qc_report(
    table: pd.DataFrame,
    feature_ids: list[str] | tuple[str, ...],
) -> tuple[dict, pd.DataFrame]:
    """Return a batch summary and one QC row per sample.

    A detected signal is a finite, strictly positive intensity. Missing and
    zero-valued peaks are reported separately so the denominator is explicit.
    """
    if not isinstance(table, pd.DataFrame) or table.empty:
        raise ValueError("The feature table must be a non-empty DataFrame.")
    if "sample_id" not in table.columns:
        raise ValueError("The feature table must contain sample_id.")
    if not table.columns.is_unique:
        raise ValueError("The feature table contains duplicate column names.")

    features = list(feature_ids)
    if not features or len(set(features)) != len(features):
        raise ValueError("Provide a non-empty list of unique annotated feature IDs.")
    missing_columns = [feature for feature in features if feature not in table.columns]
    if missing_columns:
        raise ValueError("Missing annotated feature columns: " + ", ".join(map(str, missing_columns[:5])))

    raw = table.loc[:, features]
    numeric = raw.apply(pd.to_numeric, errors="coerce")
    invalid_text = raw.notna() & numeric.isna()
    if invalid_text.any().any():
        raise ValueError("Annotated feature intensities must be numeric or missing.")
    values = numeric.to_numpy(dtype=float)
    if not np.isfinite(values[~np.isnan(values)]).all():
        raise ValueError("Annotated feature intensities must be finite.")
    if (numeric.fillna(0) < 0).any().any():
        raise ValueError("Annotated feature intensities cannot be negative.")

    missing = numeric.isna()
    zero = numeric.eq(0)
    detected = numeric.gt(0)
    n_features = len(features)
    per_sample = pd.DataFrame({
        "sample_id": table["sample_id"].astype(str).to_numpy(),
        "annotated_features": n_features,
        "detected_features": detected.sum(axis=1).to_numpy(dtype=int),
        "missing_peak_count": missing.sum(axis=1).to_numpy(dtype=int),
        "zero_intensity_count": zero.sum(axis=1).to_numpy(dtype=int),
        "signal_completeness_pct": (100 * detected.sum(axis=1) / n_features).round(1).to_numpy(),
        "median_positive_intensity": numeric.where(detected).median(axis=1).to_numpy(),
        "total_ion_signal": numeric.fillna(0).sum(axis=1).to_numpy(dtype=float),
    })

    batch_count = int(table["batch"].nunique(dropna=False)) if "batch" in table else 1
    summary = {
        "sample_count": int(len(table)),
        "annotated_feature_count": n_features,
        "batch_count": batch_count,
        "detected_signal_pct": round(float(detected.to_numpy().mean() * 100), 1),
        "missing_peak_pct": round(float(missing.to_numpy().mean() * 100), 1),
        "zero_intensity_pct": round(float(zero.to_numpy().mean() * 100), 1),
        "samples_with_missing_peaks": int(missing.any(axis=1).sum()),
        "samples_with_zero_signals": int(zero.any(axis=1).sum()),
    }
    return summary, per_sample
