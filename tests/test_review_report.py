import pytest

from src.review_report import build_case_review_report


def _sample(**overrides):
    row = {
        "sample_id": "S-001",
        "risk_score": 0.73,
        "risk_score_interpretation": "model score; not a calibrated clinical probability",
        "call": "HIGH RISK - specialist review",
        "tier1_cutoff_flag": True,
        "suspected_disorder": "Example model class",
        "disorder_confidence": 0.81,
        "model_evidence": "tier1_cutoff; tier2_model",
        "key_abnormalities": "Phenylalanine high (z=4.1)",
        "biochemical_evidence": "metabolite_deviation",
        "metabolite_abnormality_count": 1,
        "ratio_abnormality_count": 0,
        "pathway_count": 1,
        "pathway_evidence": "Phenylalanine / tyrosine metabolism: Phenylalanine increased (z=+4.1)",
        "strongest_pathway_deviation_abs_z": 4.1,
        "analytical_qc_status": "REVIEW",
        "analytical_qc_flags": "missing_peak_values",
        "analytical_qc_evidence": "missing_peak_values",
        "signal_completeness_pct": 95.0,
        "missing_peak_count": 1,
        "zero_intensity_count": 0,
    }
    row.update(overrides)
    return row


def test_case_report_keeps_three_evidence_domains_separate():
    report = build_case_review_report(_sample())

    assert report["sample_id"] == "S-001"
    assert report["review_status"] == "REVIEW_REQUIRED"
    assert report["review_reasons"] == ["model_high_risk_flag", "analytical_qc_warning"]
    assert report["model_evidence"]["evidence_summary"] == "tier1_cutoff; tier2_model"
    assert report["biochemical_evidence"]["evidence_summary"] == "metabolite_deviation"
    assert report["analytical_quality"]["evidence_summary"] == "missing_peak_values"
    assert "risk_score" not in report


def test_qc_warning_alone_does_not_create_model_or_biochemical_flags():
    report = build_case_review_report(_sample(
        call="low risk",
        tier1_cutoff_flag=False,
        suspected_disorder="",
        disorder_confidence=float("nan"),
        model_evidence="none",
        biochemical_evidence="none",
        metabolite_abnormality_count=0,
        ratio_abnormality_count=0,
        pathway_count=0,
        pathway_evidence="",
        strongest_pathway_deviation_abs_z=float("nan"),
    ))

    assert report["review_status"] == "REVIEW_REQUIRED"
    assert report["review_reasons"] == ["analytical_qc_warning"]
    assert report["model_evidence"]["evidence_summary"] == "none"
    assert report["biochemical_evidence"]["evidence_summary"] == "none"
    assert report["model_evidence"]["disorder_confidence_uncalibrated"] is None


def test_no_flags_is_not_presented_as_clinical_clearance():
    report = build_case_review_report(_sample(
        call="low risk",
        tier1_cutoff_flag=False,
        analytical_qc_status="PASS",
        analytical_qc_flags="",
        analytical_qc_evidence="none",
        model_evidence="none",
    ))

    assert report["review_status"] == "NO_CONFIGURED_FLAG"
    assert report["review_reasons"] == []
    assert any("not a medical device" in item for item in report["interpretation_limits"])


def test_required_screening_fields_are_validated():
    with pytest.raises(ValueError, match="sample_id"):
        build_case_review_report({"call": "low risk", "risk_score": 0.1, "analytical_qc_status": "PASS"})
