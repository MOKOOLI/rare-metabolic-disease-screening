import pytest

from src.explain import summarize_evidence_domains


def test_evidence_domains_keep_model_biochemistry_and_qc_separate():
    result = summarize_evidence_domains(
        tier1_flag=True,
        tier2_flag=False,
        metabolite_abnormality_count=2,
        ratio_abnormality_count=1,
        analytical_qc_flags="missing_peak_values; zero_intensity_values",
    )

    assert result["model_evidence"] == "tier1_cutoff"
    assert result["biochemical_evidence"] == "metabolite_deviation; diagnostic_ratio_deviation"
    assert result["analytical_qc_evidence"] == "missing_peak_values; zero_intensity_values"
    assert result["evidence_domains"] == "model; biochemical; analytical_qc"


def test_qc_warning_does_not_create_model_or_biochemical_evidence():
    result = summarize_evidence_domains(False, False, 0, 0, "missing_peak_values")

    assert result["model_evidence"] == "none"
    assert result["biochemical_evidence"] == "none"
    assert result["analytical_qc_evidence"] == "missing_peak_values"
    assert result["evidence_domains"] == "analytical_qc"


def test_no_flags_are_explicitly_reported():
    result = summarize_evidence_domains(False, False, 0, 0, "")

    assert result["evidence_domains"] == "no_configured_flags"


@pytest.mark.parametrize("count", [-1, 1.5, "2"])
def test_negative_or_non_integer_evidence_counts_are_rejected(count):
    with pytest.raises(ValueError, match="non-negative integers"):
        summarize_evidence_domains(False, False, count, 0, "")
