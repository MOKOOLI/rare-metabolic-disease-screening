"""Structured, exportable case-review reports for the research screening prototype."""
from __future__ import annotations

import math
import pandas as pd


def _safe_value(value):
    """Convert pandas/numpy scalar values into JSON-friendly Python values."""
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def build_case_review_report(result: pd.Series | dict) -> dict:
    """Build a transparent case report without combining evidence into a risk score.

    The output is a research review artifact, not a diagnosis or clinical decision.
    """
    row = result if isinstance(result, dict) else result.to_dict()
    required = {"sample_id", "risk_score", "call", "analytical_qc_status"}
    missing = sorted(required - set(row))
    if missing:
        raise ValueError("Screening result is missing required fields: " + ", ".join(missing))

    call = str(row["call"])
    qc_status = str(row["analytical_qc_status"])
    review_reasons = []
    if call.startswith("HIGH"):
        review_reasons.append("model_high_risk_flag")
    if qc_status == "REVIEW":
        review_reasons.append("analytical_qc_warning")

    return {
        "report_schema_version": "1.0",
        "sample_id": str(row["sample_id"]),
        "review_status": "REVIEW_REQUIRED" if review_reasons else "NO_CONFIGURED_FLAG",
        "review_reasons": review_reasons,
        "model_evidence": {
            "call": call,
            "risk_score": _safe_value(row.get("risk_score")),
            "score_interpretation": _safe_value(row.get("risk_score_interpretation")),
            "tier1_cutoff_flag": bool(row.get("tier1_cutoff_flag", False)),
            "suspected_disorder_model_output": _safe_value(row.get("suspected_disorder")),
            "disorder_confidence_uncalibrated": _safe_value(row.get("disorder_confidence")),
            "evidence_summary": _safe_value(row.get("model_evidence", "none")),
        },
        "biochemical_evidence": {
            "key_abnormalities": _safe_value(row.get("key_abnormalities", "")),
            "evidence_summary": _safe_value(row.get("biochemical_evidence", "none")),
            "metabolite_abnormality_count_in_displayed_top_findings": int(row.get("metabolite_abnormality_count", 0)),
            "ratio_abnormality_count_in_displayed_top_findings": int(row.get("ratio_abnormality_count", 0)),
            "pathway_count": int(row.get("pathway_count", 0)),
            "pathway_context": _safe_value(row.get("pathway_evidence", "")),
            "strongest_pathway_deviation_abs_z": _safe_value(row.get("strongest_pathway_deviation_abs_z")),
        },
        "analytical_quality": {
            "status": qc_status,
            "flags": _safe_value(row.get("analytical_qc_flags", "")),
            "evidence_summary": _safe_value(row.get("analytical_qc_evidence", "none")),
            "signal_completeness_pct": _safe_value(row.get("signal_completeness_pct")),
            "missing_peak_count": int(row.get("missing_peak_count", 0)),
            "zero_intensity_count": int(row.get("zero_intensity_count", 0)),
        },
        "interpretation_limits": [
            "Research prototype using synthetic cohort data; not a medical device.",
            "Model scores and disorder confidence values are uncalibrated and are not clinical probabilities.",
            "Biochemical deviations and pathway groupings are descriptive; they do not establish pathway flux, causality, or diagnosis.",
            "Analytical QC flags are separate from disease-related evidence and are not specimen acceptance criteria.",
            "Specialist review and independent laboratory confirmation are required before any clinical action.",
        ],
    }
