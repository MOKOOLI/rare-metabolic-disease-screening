import pandas as pd
import pytest

from src.quality import build_batch_qc_report


def test_batch_qc_reports_missing_zero_and_detected_signals():
    table = pd.DataFrame({
        "sample_id": ["S1", "S2"],
        "batch": ["A", "B"],
        "f1": [10.0, 0.0],
        "f2": [None, 5.0],
        "f3": [2.0, 5.0],
    })

    summary, samples = build_batch_qc_report(table, ["f1", "f2", "f3"])

    assert summary["sample_count"] == 2
    assert summary["annotated_feature_count"] == 3
    assert summary["batch_count"] == 2
    assert summary["detected_signal_pct"] == pytest.approx(66.7, abs=0.1)
    assert summary["missing_peak_pct"] == pytest.approx(16.7, abs=0.1)
    assert summary["zero_intensity_pct"] == pytest.approx(16.7, abs=0.1)
    assert samples.loc[0, "missing_peak_count"] == 1
    assert samples.loc[1, "zero_intensity_count"] == 1


@pytest.mark.parametrize(
    "table, feature_ids, message",
    [
        (pd.DataFrame({"f1": [1]}), ["f1"], "sample_id"),
        (pd.DataFrame({"sample_id": ["S1"], "f1": [1]}), [], "non-empty"),
        (pd.DataFrame({"sample_id": ["S1"], "f1": ["bad"]}), ["f1"], "numeric"),
        (pd.DataFrame({"sample_id": ["S1"], "f1": [-1]}), ["f1"], "negative"),
        (pd.DataFrame({"sample_id": ["S1"], "f1": [1]}), ["missing"], "Missing annotated"),
    ],
)
def test_batch_qc_rejects_invalid_inputs(table, feature_ids, message):
    with pytest.raises(ValueError, match=message):
        build_batch_qc_report(table, feature_ids)


def test_batch_qc_requires_unique_feature_ids():
    table = pd.DataFrame({"sample_id": ["S1"], "f1": [1]})
    with pytest.raises(ValueError, match="unique"):
        build_batch_qc_report(table, ["f1", "f1"])
