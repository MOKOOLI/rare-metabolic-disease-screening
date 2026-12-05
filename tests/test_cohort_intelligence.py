import numpy as np
import pandas as pd
import pytest

from src.cohort_intelligence import build_cohort_summary, cluster_cohort


def test_cohort_summary_keeps_model_and_qc_domains_separate():
    results = pd.DataFrame({
        "sample_id": ["S1", "S2", "S3"],
        "risk_score": [0.2, 0.8, 0.4],
        "call": ["low risk", "HIGH RISK - specialist review", "low risk"],
        "analytical_qc_status": ["PASS", "REVIEW", "REVIEW"],
        "pathway_evidence": [
            "Phenylalanine / tyrosine metabolism: Phe increased",
            "Phenylalanine / tyrosine metabolism: Tyr decreased | BCAA: Xle increased",
            "",
        ],
    })
    summary, pathways = build_cohort_summary(results)
    assert summary["sample_count"] == 3
    assert summary["model_high_flag_count"] == 1
    assert summary["analytical_qc_review_count"] == 2
    assert summary["both_model_and_qc_count"] == 1
    assert summary["risk_score_median"] == pytest.approx(0.4)
    assert pathways.iloc[0]["sample_count"] == 2


def test_cohort_summary_rejects_duplicate_sample_ids():
    results = pd.DataFrame({
        "sample_id": ["S1", "S1"], "risk_score": [0.1, 0.2],
        "call": ["low risk", "low risk"], "analytical_qc_status": ["PASS", "PASS"],
    })
    with pytest.raises(ValueError, match="unique"):
        build_cohort_summary(results)


def test_clustering_uses_only_intensity_features_and_is_deterministic():
    table = pd.DataFrame({
        "sample_id": [f"S{i}" for i in range(12)],
        "f1": [10, 11, 9, 10, 12, 11, 100, 110, 95, 105, 98, 108],
        "f2": [20, 19, 21, 22, 18, 20, 200, 190, 210, 220, 180, 205],
        "f3": [5, 6, 5, 7, 6, 5, 50, 55, 48, 52, 49, 54],
    })
    first, metadata = cluster_cohort(table, ["f1", "f2", "f3"])
    second, _ = cluster_cohort(table, ["f1", "f2", "f3"])
    assert first["exploratory_cluster"].tolist() == second["exploratory_cluster"].tolist()
    assert metadata["cluster_count"] >= 2
    assert np.isfinite(first[["PC1", "PC2"]].to_numpy()).all()
    assert "not disease classes" in metadata["interpretation"]


def test_clustering_rejects_small_cohort_and_invalid_intensities():
    small = pd.DataFrame({"sample_id": ["S1", "S2"], "f1": [1, 2], "f2": [2, 3]})
    with pytest.raises(ValueError, match="at least 6"):
        cluster_cohort(small, ["f1", "f2"])
    invalid = pd.DataFrame({
        "sample_id": [f"S{i}" for i in range(6)],
        "f1": [-1, 2, 3, 4, 5, 6], "f2": [1, 2, 3, 4, 5, 6],
    })
    with pytest.raises(ValueError, match="non-negative"):
        cluster_cohort(invalid, ["f1", "f2"])
