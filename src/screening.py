"""Inference API used by the Streamlit app and downstream scripts."""
from __future__ import annotations

from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from .config import DISORDERS
from .preprocessing import annotate_features, preprocess_table
from .explain import patient_abnormalities, patient_pathway_evidence, summarize_evidence_domains
from .model import score

DEFAULT_BUNDLE = Path(__file__).resolve().parents[1] / "models" / "screening_bundle.joblib"


def load_bundle(path=DEFAULT_BUNDLE):
    return joblib.load(path)


def _validate_screening_inputs(table: pd.DataFrame, fmeta: pd.DataFrame) -> pd.DataFrame:
    """Validate uploaded data. Individual missing peaks are allowed; all-missing
    matched analytes are rejected because their values cannot be recovered safely.
    """
    if not isinstance(table, pd.DataFrame) or table.empty:
        raise ValueError("The feature table must be a non-empty table.")
    if not isinstance(fmeta, pd.DataFrame) or fmeta.empty:
        raise ValueError("Feature metadata must be a non-empty table.")
    if not table.columns.is_unique or not fmeta.columns.is_unique:
        raise ValueError("Input contains duplicate column names.")
    if "sample_id" not in table.columns:
        raise ValueError("The feature table must contain a sample_id column.")

    required_meta = {"feature_id", "mz", "rt"}
    missing_meta = sorted(required_meta - set(fmeta.columns))
    if missing_meta:
        raise ValueError("Feature metadata is missing required columns: " + ", ".join(missing_meta))
    if fmeta["feature_id"].isna().any() or fmeta["feature_id"].astype(str).str.strip().eq("").any():
        raise ValueError("Feature metadata contains an empty feature_id.")
    if fmeta["feature_id"].duplicated().any():
        raise ValueError("Feature metadata contains duplicate feature_id values.")

    meta = fmeta.copy()
    for col in ("mz", "rt"):
        meta[col] = pd.to_numeric(meta[col], errors="coerce")
        if not np.isfinite(meta[col].to_numpy(dtype=float)).all():
            raise ValueError("Feature metadata column " + col + " must contain finite numeric values.")
    if (meta["mz"] <= 0).any() or (meta["rt"] < 0).any():
        raise ValueError("Feature metadata requires m/z > 0 and retention time >= 0.")

    sample_ids = table["sample_id"]
    if sample_ids.isna().any() or sample_ids.astype(str).str.strip().eq("").any():
        raise ValueError("Every sample must have a non-empty sample_id.")
    if sample_ids.astype(str).duplicated().any():
        raise ValueError("Sample IDs must be unique within an uploaded batch.")

    annotation = annotate_features(meta)
    matched_ids = annotation.loc[annotation["matched"], "feature_id"].dropna().tolist()
    missing_features = [fid for fid in matched_ids if fid not in table.columns]
    if missing_features:
        preview = ", ".join(map(str, missing_features[:5]))
        suffix = " ..." if len(missing_features) > 5 else ""
        raise ValueError("Feature table is missing annotated intensity columns: " + preview + suffix)

    clean = table.copy()
    for feature_id in matched_ids:
        values = pd.to_numeric(clean[feature_id], errors="coerce")
        invalid_text = clean[feature_id].notna() & values.isna()
        if invalid_text.any():
            raise ValueError("Intensity column " + str(feature_id) + " contains non-numeric values.")
        arr = values.to_numpy(dtype=float)
        if np.isinf(arr).any():
            raise ValueError("Intensity column " + str(feature_id) + " contains infinite values.")
        if (values.dropna() < 0).any():
            raise ValueError("Intensity column " + str(feature_id) + " contains negative values.")
        if values.isna().all():
            raise ValueError("Intensity column " + str(feature_id) + " is entirely missing; screening cannot continue.")
        clean[feature_id] = values

    intensity = clean[matched_ids].astype(float)
    positive_per_sample = (intensity > 0).sum(axis=1)
    minimum_positive = (len(matched_ids) // 2) + 1
    if (positive_per_sample < minimum_positive).any():
        bad_ids = clean.loc[positive_per_sample < minimum_positive, "sample_id"].astype(str).head(5).tolist()
        raise ValueError(
            "Too many zero or missing analyte signals for PQN normalization in sample(s): "
            + ", ".join(bad_ids)
        )
    if (intensity.max(axis=0) <= 0).any():
        raise ValueError("At least one annotated analyte has no positive signal in the uploaded batch.")

    if "batch" in clean and clean["batch"].nunique(dropna=False) > 1:
        if clean["batch"].isna().any() or clean["batch"].astype(str).str.strip().eq("").any():
            raise ValueError("Batch labels must be present for every sample when multiple batches are supplied.")
        for batch_name, batch_frame in clean.groupby("batch", dropna=False):
            if (batch_frame[matched_ids].median(axis=0) <= 0).any():
                raise ValueError("Batch " + str(batch_name) + " has a zero median for an annotated analyte; batch correction is unsafe.")

    clean["sample_id"] = sample_ids.astype(str)
    return clean


def screen(table: pd.DataFrame, fmeta: pd.DataFrame, bundle) -> pd.DataFrame:
    """Screen a batch of samples. Returns one row per sample with risk + reasons."""
    table = _validate_screening_inputs(table, fmeta)
    logX, _, _ = preprocess_table(table, fmeta, annotation=bundle["annotation"],
                                  pqn_reference=bundle["pqn_reference"])
    F = bundle["builder"].transform(logX)[bundle["feature_names"]]
    if F.empty or not np.isfinite(F.to_numpy(dtype=float)).all():
        raise ValueError("Preprocessing produced invalid model features; review input data and QC.")
    risk = score(bundle["model"], F)
    matched_ids = bundle["annotation"].loc[bundle["annotation"]["matched"], "feature_id"].dropna().tolist()
    raw_intensity = table[matched_ids].apply(pd.to_numeric, errors="coerce")
    missing_counts = raw_intensity.isna().sum(axis=1)
    zero_counts = raw_intensity.eq(0).sum(axis=1)
    completeness = 100.0 * (len(matched_ids) - missing_counts) / max(len(matched_ids), 1)
    qc_flags = []
    for missing, zeros in zip(missing_counts, zero_counts):
        flags = []
        if missing:
            flags.append("missing_peak_values")
        if zeros:
            flags.append("zero_intensity_values")
        qc_flags.append("; ".join(flags))
    tier1 = np.zeros(len(F), dtype=bool)
    for col in bundle["control_reference"].columns:
        tier1 |= F[col].values > np.percentile(bundle["control_reference"][col], 99.5)
    tier2 = tier1 & (score(bundle["tier2_model"], F) >= bundle["tier2_threshold"])
    disorder_proba = bundle["disorder_model"].predict_proba(F)
    classes = bundle["disorder_model"].classes_
    out = []
    for i, sid in enumerate(F.index):
        top = patient_abnormalities(F.iloc[i])
        pathway_report = patient_pathway_evidence(F.iloc[i])
        pathway_text = " | ".join(
            f"{row.pathway}: {row.evidence}"
            for row in pathway_report.itertuples()
        )
        metabolite_abnormality_count = int((top["type"] == "metabolite").sum())
        ratio_abnormality_count = int((top["type"] == "ratio").sum())
        strongest_pathway_deviation = (
            float(pathway_report["max_abs_z"].max()) if not pathway_report.empty else np.nan
        )
        j = int(np.argmax(disorder_proba[i]))
        high = bool(tier2[i])
        evidence_summary = summarize_evidence_domains(
            bool(tier1[i]),
            high,
            metabolite_abnormality_count,
            ratio_abnormality_count,
            qc_flags[i],
        )
        out.append({
            "sample_id": sid,
            "risk_score": float(risk[i]),
            "risk_score_interpretation": "model score; not a calibrated clinical probability",
            "analytical_qc_status": "REVIEW" if qc_flags[i] else "PASS",
            "analytical_qc_flags": qc_flags[i],
            "missing_peak_count": int(missing_counts.iloc[i]),
            "zero_intensity_count": int(zero_counts.iloc[i]),
            "signal_completeness_pct": float(completeness.iloc[i]),
            "tier1_cutoff_flag": bool(tier1[i]),
            "call": "HIGH RISK - specialist review" if high else "low risk",
            "suspected_disorder": DISORDERS[classes[j]]["label"] if high else "",
            "disorder_confidence": float(disorder_proba[i, j]) if high else np.nan,
            "key_abnormalities": "; ".join(f"{a} {d} (z={z})" for a, d, z in
                                           zip(top["analyte"], top["direction"], top["robust_z"])),
            "pathway_evidence": pathway_text,
            "metabolite_abnormality_count": metabolite_abnormality_count,
            "ratio_abnormality_count": ratio_abnormality_count,
            "pathway_count": int(len(pathway_report)),
            "strongest_pathway_deviation_abs_z": strongest_pathway_deviation,
            "model_evidence": evidence_summary["model_evidence"],
            "biochemical_evidence": evidence_summary["biochemical_evidence"],
            "analytical_qc_evidence": evidence_summary["analytical_qc_evidence"],
            "evidence_domains": evidence_summary["evidence_domains"],
        })
    return pd.DataFrame(out)
