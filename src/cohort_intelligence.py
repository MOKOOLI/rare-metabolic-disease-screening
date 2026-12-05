"""Exploratory cohort-level summaries and unsupervised pattern discovery.

These helpers describe the uploaded cohort. They do not use disorder labels,
clinical calls, or model scores to form clusters and do not produce a new risk score.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import RobustScaler


def build_cohort_summary(results: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """Summarize model/QC outputs and descriptive pathway recurrence."""
    required = {"sample_id", "risk_score", "call", "analytical_qc_status"}
    missing = sorted(required - set(results.columns))
    if missing:
        raise ValueError("Results are missing required columns: " + ", ".join(missing))
    if results.empty:
        raise ValueError("Cohort results must contain at least one sample.")
    if results["sample_id"].isna().any() or results["sample_id"].astype(str).duplicated().any():
        raise ValueError("Cohort sample IDs must be present and unique.")

    scores = pd.to_numeric(results["risk_score"], errors="coerce")
    if not np.isfinite(scores.to_numpy(dtype=float)).all():
        raise ValueError("Risk scores must be finite numeric values.")

    high = results["call"].astype(str).str.startswith("HIGH")
    qc = results["analytical_qc_status"].eq("REVIEW")
    summary = {
        "sample_count": int(len(results)),
        "model_high_flag_count": int(high.sum()),
        "analytical_qc_review_count": int(qc.sum()),
        "both_model_and_qc_count": int((high & qc).sum()),
        "risk_score_median": float(scores.median()),
        "risk_score_q1": float(scores.quantile(0.25)),
        "risk_score_q3": float(scores.quantile(0.75)),
        "risk_score_interpretation": "Descriptive distribution of uncalibrated model outputs; not clinical probability.",
    }

    pathway_counts: dict[str, int] = {}
    if "pathway_evidence" in results.columns:
        for value in results["pathway_evidence"].fillna("").astype(str):
            seen = set()
            for item in value.split(" | "):
                label = item.split(":", 1)[0].strip()
                if label:
                    seen.add(label)
            for label in seen:
                pathway_counts[label] = pathway_counts.get(label, 0) + 1
    pathways = pd.DataFrame(
        [{"pathway": name, "sample_count": count,
          "sample_pct": 100.0 * count / len(results)}
         for name, count in sorted(pathway_counts.items(), key=lambda item: (-item[1], item[0]))],
        columns=["pathway", "sample_count", "sample_pct"],
    )
    return summary, pathways


def cluster_cohort(
    table: pd.DataFrame,
    feature_ids: list[str],
    *,
    min_samples: int = 6,
    max_clusters: int = 4,
) -> tuple[pd.DataFrame, dict]:
    """Cluster samples using measured annotated intensities only.

    Intensities are log1p-transformed, median-imputed, robust-scaled and clustered
    with deterministic K-means. Neither model scores nor disorder labels/calls are
    accepted as inputs. PCA coordinates are visualization aids, not classifiers.
    """
    if not isinstance(table, pd.DataFrame) or table.empty:
        raise ValueError("A non-empty feature table is required.")
    if "sample_id" not in table.columns:
        raise ValueError("Feature table must contain sample_id.")
    if table["sample_id"].isna().any() or table["sample_id"].astype(str).duplicated().any():
        raise ValueError("Sample IDs must be present and unique.")
    if not feature_ids or len(set(feature_ids)) != len(feature_ids):
        raise ValueError("Provide a non-empty list of unique annotated feature IDs.")
    missing = [feature for feature in feature_ids if feature not in table.columns]
    if missing:
        raise ValueError("Missing annotated feature columns: " + ", ".join(map(str, missing)))
    if len(table) < min_samples:
        raise ValueError(f"Exploratory clustering requires at least {min_samples} samples.")

    raw = table[feature_ids].apply(pd.to_numeric, errors="coerce")
    if np.isinf(raw.to_numpy(dtype=float)).any() or (raw < 0).any().any():
        raise ValueError("Intensity values must be finite and non-negative.")
    raw = raw.loc[:, raw.notna().any(axis=0)]
    raw = raw.loc[:, raw.nunique(dropna=True) > 1]
    if raw.shape[1] < 2:
        raise ValueError("At least two variable annotated features are required.")
    raw = raw.fillna(raw.median())
    transformed = np.log1p(raw)
    scaled = RobustScaler().fit_transform(transformed)
    if not np.isfinite(scaled).all():
        raise ValueError("Feature scaling produced non-finite values.")

    upper_k = min(max_clusters, len(table) - 1)
    candidates = []
    for k in range(2, upper_k + 1):
        labels = KMeans(n_clusters=k, random_state=42, n_init=20).fit_predict(scaled)
        if len(np.unique(labels)) < 2 or len(np.unique(labels)) >= len(table):
            continue
        candidates.append((silhouette_score(scaled, labels), k, labels))
    if not candidates:
        raise ValueError("The cohort does not support a stable multi-cluster partition.")
    silhouette, selected_k, labels = max(candidates, key=lambda item: (item[0], -item[1]))

    coordinates = PCA(n_components=2, random_state=42).fit_transform(scaled)
    assignments = pd.DataFrame({
        "sample_id": table["sample_id"].astype(str).to_numpy(),
        "exploratory_cluster": [f"Cluster {int(label) + 1}" for label in labels],
        "PC1": coordinates[:, 0],
        "PC2": coordinates[:, 1],
    })
    metadata = {
        "cluster_count": int(selected_k),
        "silhouette_score": float(silhouette),
        "feature_count": int(raw.shape[1]),
        "sample_count": int(len(table)),
        "method": "log1p intensity + median imputation + RobustScaler + K-means; PCA projection",
        "interpretation": "Exploratory similarity groups only; not disease classes, diagnoses, or risk strata.",
    }
    return assignments, metadata
