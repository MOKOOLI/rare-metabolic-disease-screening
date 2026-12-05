"""Interpretability: which metabolites / pathways drive a 'high risk' call."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance


def global_importance(model, X, y, n_repeats=5, seed=0) -> pd.DataFrame:
    """Permutation importance measured as drop in PR-AUC (robust for imbalance)."""
    r = permutation_importance(model, X, y, scoring="average_precision", n_repeats=n_repeats,
                               random_state=seed, n_jobs=-1)
    return (pd.DataFrame({"feature": X.columns, "importance": r.importances_mean, "std": r.importances_std})
            .sort_values("importance", ascending=False).reset_index(drop=True))


def shap_values(model, X):  # pragma: no cover - optional dependency
    """TreeSHAP if `shap` is installed (pip install shap)."""
    import shap
    return shap.TreeExplainer(model).shap_values(X)


def patient_abnormalities(z_row: pd.Series, top=5, cutoff=3.0) -> pd.DataFrame:
    """Top abnormal analytes/ratios for one patient (|robust z| >= cutoff)."""
    s = z_row[[c for c in z_row.index if c.startswith(("z_", "r_"))]]
    s = s[s.abs() >= cutoff].sort_values(key=np.abs, ascending=False).head(top)
    return pd.DataFrame({"analyte": [c[2:] for c in s.index],
                         "type": ["metabolite" if c.startswith("z_") else "ratio" for c in s.index],
                         "robust_z": s.values.round(1),
                         "direction": np.where(s.values > 0, "high", "low")})


# Human-readable pathway context (not a diagnosis)
_PATHWAY_LABELS = {
    "phenylalanine_tyrosine": "Phenylalanine / tyrosine metabolism",
    "bcaa": "Branched-chain amino-acid metabolism",
    "sulfur_aa": "Sulfur amino-acid metabolism",
    "urea_cycle": "Urea cycle",
    "tyrosine_catabolism": "Tyrosine catabolism",
    "carnitine_shuttle": "Carnitine shuttle",
    "propionate_metabolism": "Propionate metabolism",
    "leucine_catabolism": "Leucine catabolism",
    "lysine_catabolism": "Lysine catabolism",
    "fatty_acid_oxidation": "Fatty-acid oxidation",
}


def patient_pathway_evidence(z_row: pd.Series, cutoff: float = 2.0) -> pd.DataFrame:
    """Group observed metabolite deviations into pathway context.

    Values are robust z-scores relative to the model's training-control reference.
    A pathway label groups measured features; it does not prove pathway flux,
    establish a disease, or provide independent clinical confirmation.
    """
    from .config import MET_BY_KEY

    if cutoff <= 0:
        raise ValueError("cutoff must be positive.")
    rows = []
    for key, metabolite in MET_BY_KEY.items():
        feature = f"z_{key}"
        if feature not in z_row.index:
            continue
        value = float(z_row[feature])
        if not np.isfinite(value) or abs(value) < cutoff:
            continue
        rows.append({
            "pathway": _PATHWAY_LABELS.get(metabolite.pathway, metabolite.pathway),
            "feature": metabolite.name,
            "direction": "increased" if value > 0 else "decreased",
            "robust_z": round(value, 1),
            "abs_z": abs(value),
        })

    if not rows:
        return pd.DataFrame(columns=["pathway", "evidence", "max_abs_z", "feature_count"])

    evidence = pd.DataFrame(rows)
    grouped = []
    for pathway, group in evidence.groupby("pathway", sort=False):
        group = group.sort_values("abs_z", ascending=False)
        details = ", ".join(
            f'{r.feature} {r.direction} (z={r.robust_z:+.1f})'
            for r in group.itertuples()
        )
        grouped.append({
            "pathway": pathway,
            "evidence": details,
            "max_abs_z": round(float(group["abs_z"].max()), 1),
            "feature_count": int(len(group)),
        })
    return pd.DataFrame(grouped).sort_values("max_abs_z", ascending=False).reset_index(drop=True)
