import pandas as pd
import pytest

from src.explain import patient_pathway_evidence


def test_pathway_evidence_groups_metabolites_by_biochemical_pathway():
    row = pd.Series({
        "z_Phe": 4.2,
        "z_Tyr": -3.1,
        "z_Xle": 0.4,
        "z_aIle": 3.8,
        "r_Phe/Tyr": 5.0,
    })

    report = patient_pathway_evidence(row, cutoff=2.0)

    assert report.iloc[0]["pathway"] == "Phenylalanine / tyrosine metabolism"
    assert report.iloc[0]["feature_count"] == 2
    assert "Phenylalanine increased" in report.iloc[0]["evidence"]
    assert "Tyrosine decreased" in report.iloc[0]["evidence"]
    assert "Branched-chain amino-acid metabolism" in report["pathway"].tolist()
    assert "Diagnostic ratio context" not in report["pathway"].tolist()


def test_pathway_evidence_returns_empty_report_below_cutoff():
    report = patient_pathway_evidence(pd.Series({"z_Phe": 1.2}), cutoff=2.0)
    assert report.empty
    assert list(report.columns) == ["pathway", "evidence", "max_abs_z", "feature_count"]


def test_pathway_evidence_rejects_non_positive_cutoff():
    with pytest.raises(ValueError, match="positive"):
        patient_pathway_evidence(pd.Series({"z_Phe": 4.0}), cutoff=0)
