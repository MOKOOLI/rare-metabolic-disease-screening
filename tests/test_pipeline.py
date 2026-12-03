import pytest
import numpy as np

from src.config import MET_BY_KEY
from src.simulate import simulate_concentrations, to_feature_table
from src.preprocessing import annotate_features, preprocess_table, ClinicalFeatureBuilder, ppm_error, pqn_normalize
from src.augmentation import pca_jitter
from src.model import threshold_for_sensitivity
from src.screening import _validate_screening_inputs


def _small():
    conc, meta = simulate_concentrations(n_controls=400, n_per_disorder=5, seed=1)
    table, fmeta = to_feature_table(conc, seed=1)
    return conc, meta, table, fmeta


def test_exact_masses():
    assert abs(MET_BY_KEY["Phe"].mz - 166.0863) < 1e-3
    assert abs(MET_BY_KEY["C8"].mz - 288.2169) < 1e-3


def test_annotation_resolves_isobars_by_rt():
    _, _, _, fmeta = _small()
    ann = annotate_features(fmeta).set_index("key")
    assert ann.matched.all()
    assert ann.loc["Xle", "feature_id"] != ann.loc["aIle", "feature_id"]
    assert (ann.ppm_error.abs() <= 5).all()


def test_pqn_removes_dilution():
    _, _, table, fmeta = _small()
    logX, _, _ = preprocess_table(table, fmeta)
    X = 2 ** logX
    Xd = X.copy(); Xd.iloc[0] *= 3.0
    ref = X.median()
    a, _ = pqn_normalize(X, ref); b, _ = pqn_normalize(Xd, ref)
    assert np.allclose(a.iloc[0], b.iloc[0], rtol=1e-6)


def test_features_no_nan_and_markers_high():
    _, meta, table, fmeta = _small()
    logX, _, _ = preprocess_table(table, fmeta)
    F = ClinicalFeatureBuilder().fit(logX, (meta.label == 0).values).transform(logX)
    assert not F.isna().any().any()
    pku = (meta.disorder == "PKU").values
    assert F.loc[pku, "r_Phe/Tyr"].median() > 5


def test_augmentation_only_adds_positives():
    _, meta, table, fmeta = _small()
    logX, _, _ = preprocess_table(table, fmeta)
    F = ClinicalFeatureBuilder().fit(logX, (meta.label == 0).values).transform(logX)
    y = meta.label.values
    Xa, ya = pca_jitter(F.reset_index(drop=True), y, meta.disorder.values, n_new_per_pos=3)
    assert (ya[len(y):] == 1).all() and len(ya) == len(y) + 3 * y.sum()


def test_threshold_hits_target_sensitivity():
    rng = np.random.default_rng(0)
    y = np.r_[np.zeros(1000), np.ones(100)].astype(int)
    s = np.r_[rng.normal(0, 1, 1000), rng.normal(3, 1, 100)]
    thr = threshold_for_sensitivity(y, s, 0.95)
    assert (s[y == 1] >= thr).mean() >= 0.95


def test_screening_input_rejects_duplicate_sample_ids():
    _, _, table, fmeta = _small()
    table.loc[1, "sample_id"] = table.loc[0, "sample_id"]
    with pytest.raises(ValueError, match="unique"):
        _validate_screening_inputs(table, fmeta)


def test_screening_input_rejects_negative_intensities():
    _, _, table, fmeta = _small()
    matched = annotate_features(fmeta)
    feature_id = matched.loc[matched.matched, "feature_id"].iloc[0]
    table.loc[0, feature_id] = -1
    with pytest.raises(ValueError, match="negative"):
        _validate_screening_inputs(table, fmeta)


def test_screening_input_rejects_entirely_missing_analyte():
    _, _, table, fmeta = _small()
    matched = annotate_features(fmeta)
    feature_id = matched.loc[matched.matched, "feature_id"].iloc[0]
    table[feature_id] = np.nan
    with pytest.raises(ValueError, match="entirely missing"):
        _validate_screening_inputs(table, fmeta)


def test_screening_input_allows_individual_missing_peaks():
    _, _, table, fmeta = _small()
    matched = annotate_features(fmeta)
    feature_id = matched.loc[matched.matched, "feature_id"].iloc[0]
    original_missing = table[feature_id].isna().sum()
    table.loc[0, feature_id] = np.nan
    clean = _validate_screening_inputs(table, fmeta)
    assert clean[feature_id].isna().sum() == original_missing + 1


def test_screening_input_rejects_sample_with_too_many_zero_signals():
    _, _, table, fmeta = _small()
    matched_ids = annotate_features(fmeta).loc[lambda x: x.matched, "feature_id"].tolist()
    table.loc[0, matched_ids[:9]] = 0
    with pytest.raises(ValueError, match="PQN normalization"):
        _validate_screening_inputs(table, fmeta)


def test_screening_input_rejects_analyte_with_no_positive_signal():
    _, _, table, fmeta = _small()
    matched_ids = annotate_features(fmeta).loc[lambda x: x.matched, "feature_id"].tolist()
    table[matched_ids[0]] = 0
    with pytest.raises(ValueError, match="no positive signal"):
        _validate_screening_inputs(table, fmeta)
