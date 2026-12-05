"""
Interactive screening demo with a human-in-the-loop review queue.

    streamlit run app/streamlit_app.py
"""
import json
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.screening import load_bundle, screen  # noqa: E402
from src.quality import build_batch_qc_report  # noqa: E402
from src.review_report import build_case_review_report  # noqa: E402
from src.cohort_intelligence import build_cohort_summary, cluster_cohort  # noqa: E402

st.set_page_config(page_title="Rare IEM Screening AI", page_icon="🧬", layout="wide")
st.title("🧬 Rare metabolic disease screening (LC-HR-MS)")
st.caption(
    "Research prototype on synthetic data. NOT a medical device. The model score is not a calibrated clinical probability. "
    "Every HIGH RISK call and every analytical QC warning requires specialist review before any clinical action."
)


@st.cache_resource
def bundle():
    return load_bundle()


B = bundle()
fmeta = pd.read_csv(ROOT / "data/raw/feature_metadata.csv")

with st.sidebar:
    st.header("Model")
    st.write("**Two-tier screening**")
    st.write("Tier 1: classic cut-off (any primary marker > 99.5th centile of healthy controls)")
    st.write(f"Tier 2: **{B['tier2_name']}** re-ranks tier-1 positives (threshold `{B['tier2_threshold']:.3f}`)")
    st.write(f"Stand-alone risk score: {B['model_name']}")
    up = st.file_uploader("Upload LC-HR-MS feature table (CSV)", type="csv")
    st.download_button(
        "Download example table",
        (ROOT / "data/raw/example_feature_table.csv").read_bytes(),
        "example_feature_table.csv",
    )

table = pd.read_csv(up) if up else pd.read_csv(ROOT / "data/raw/example_feature_table.csv")
try:
    res = screen(table, fmeta, B)
except ValueError as exc:
    st.error(f"Input validation failed: {exc}")
    st.info("Expected format: one unique sample_id per row and non-negative numeric peak intensities.")
    st.stop()

high_risk_mask = res.call.astype(str).str.startswith("HIGH")
qc_review_mask = res.analytical_qc_status.eq("REVIEW")
review_mask = high_risk_mask | qc_review_mask

c1, c2, c3, c4 = st.columns(4)
c1.metric("Samples screened", len(res))
c2.metric("High risk", int(high_risk_mask.sum()))
c3.metric("Low risk", int((res.call == "low risk").sum()))
c4.metric("QC review", int(qc_review_mask.sum()))

matched_feature_ids = B["annotation"].loc[B["annotation"]["matched"], "feature_id"].dropna().tolist()
batch_qc, sample_qc = build_batch_qc_report(table, matched_feature_ids)

st.subheader("Analytical quality overview")
st.caption("Signal availability across annotated LC-HR-MS features. These are analytical QC descriptors, not disease-risk estimates.")
q1, q2, q3, q4 = st.columns(4)
q1.metric("Detected signal", f'{batch_qc["detected_signal_pct"]:.1f}%')
q2.metric("Missing peaks", f'{batch_qc["missing_peak_pct"]:.1f}%')
q3.metric("Zero-intensity peaks", f'{batch_qc["zero_intensity_pct"]:.1f}%')
q4.metric("Acquisition batches", batch_qc["batch_count"])
with st.expander("Batch QC details", expanded=False):
    st.write({
        "Samples": batch_qc["sample_count"],
        "Annotated features": batch_qc["annotated_feature_count"],
        "Samples with missing peaks": batch_qc["samples_with_missing_peaks"],
        "Samples with zero signals": batch_qc["samples_with_zero_signals"],
    })
    st.dataframe(sample_qc, use_container_width=True)
    st.download_button(
        "Export sample-level QC report",
        sample_qc.to_csv(index=False).encode("utf-8-sig"),
        "sample_level_analytical_qc.csv",
        mime="text/csv",
    )

st.subheader("Cohort intelligence")
st.caption(
    "Exploratory cohort descriptors only. Model outputs and analytical QC remain separate; "
    "unsupervised clusters use annotated measured intensities, not disease labels or model calls."
)
cohort_summary, pathway_recurrence = build_cohort_summary(res)
cohort_a, cohort_b, cohort_c, cohort_d = st.columns(4)
cohort_a.metric("Cohort size", cohort_summary["sample_count"])
cohort_b.metric("Model high flags", cohort_summary["model_high_flag_count"])
cohort_c.metric("QC review flags", cohort_summary["analytical_qc_review_count"])
cohort_d.metric("Both flag types", cohort_summary["both_model_and_qc_count"])
st.write(
    "**Model-score distribution (uncalibrated):** "
    f"median {cohort_summary['risk_score_median']:.3f} "
    f"(IQR {cohort_summary['risk_score_q1']:.3f}–{cohort_summary['risk_score_q3']:.3f})"
)
st.caption(cohort_summary["risk_score_interpretation"])
if not pathway_recurrence.empty:
    st.markdown("**Recurring pathway evidence (descriptive)**")
    st.dataframe(pathway_recurrence, use_container_width=True, hide_index=True)
else:
    st.info("No pathway-level evidence met the configured descriptive threshold in this cohort.")

with st.expander("Exploratory intensity-pattern clustering", expanded=False):
    st.caption(
        "Requires at least six samples. Intensities are log1p-transformed, median-imputed and robust-scaled; "
        "K-means groups similar measured profiles. PCA coordinates are a visualization aid only."
    )
    try:
        cluster_assignments, cluster_metadata = cluster_cohort(table, matched_feature_ids)
        st.write(
            f"**{cluster_metadata['cluster_count']} exploratory clusters** · "
            f"{cluster_metadata['sample_count']} samples · "
            f"{cluster_metadata['feature_count']} variable annotated features · "
            f"silhouette {cluster_metadata['silhouette_score']:.3f}"
        )
        st.scatter_chart(
            cluster_assignments,
            x="PC1",
            y="PC2",
            color="exploratory_cluster",
        )
        st.dataframe(cluster_assignments, use_container_width=True, hide_index=True)
        st.download_button(
            "Export exploratory cluster assignments (CSV)",
            cluster_assignments.to_csv(index=False).encode("utf-8-sig"),
            "exploratory_cohort_clusters.csv",
            mime="text/csv",
        )
        st.caption(cluster_metadata["interpretation"])
    except ValueError as exc:
        st.info(f"Clustering unavailable for this cohort: {exc}")

st.subheader("Results")
filter_col1, filter_col2 = st.columns([2, 1])
with filter_col1:
    sample_query = st.text_input("Search sample ID", placeholder="Enter all or part of a sample ID")
with filter_col2:
    status_filter = st.selectbox("Show", ["All samples", "High risk", "QC review", "Review queue", "Low risk"])

visible = res.copy()
if sample_query.strip():
    visible = visible[visible.sample_id.astype(str).str.contains(sample_query.strip(), case=False, na=False)]
if status_filter == "High risk":
    visible = visible[high_risk_mask.loc[visible.index]]
elif status_filter == "QC review":
    visible = visible[qc_review_mask.loc[visible.index]]
elif status_filter == "Review queue":
    visible = visible[review_mask.loc[visible.index]]
elif status_filter == "Low risk":
    visible = visible[visible.call.eq("low risk")]

st.caption(f"Showing {len(visible)} of {len(res)} samples")
st.dataframe(
    visible.style.apply(
        lambda r: ["background-color:#fde2e1" if str(r.call).startswith("HIGH") else ""] * len(r),
        axis=1,
    ),
    use_container_width=True,
)
st.download_button(
    "Download displayed results (CSV)",
    visible.to_csv(index=False).encode("utf-8-sig"),
    "screening_results_filtered.csv",
    mime="text/csv",
)
st.download_button(
    "Download complete batch results (CSV)",
    res.to_csv(index=False).encode("utf-8-sig"),
    "screening_results_all.csv",
    mime="text/csv",
)

st.subheader("Individual case report")
st.caption("Export a structured JSON review artifact for any sample, including samples without configured review flags.")
selected_sample_id = st.selectbox("Select sample for case report", res.sample_id.astype(str).tolist())
selected_case = res.loc[res.sample_id.astype(str).eq(selected_sample_id)].iloc[0]
selected_report = build_case_review_report(selected_case)
st.download_button(
    "Export selected case report (JSON)",
    json.dumps(selected_report, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8"),
    f"case_review_{selected_sample_id}.json",
    mime="application/json",
    key="selected-case-report",
)

st.subheader("👩‍🔬 Specialist review queue (human-in-the-loop)")
if "decisions" not in st.session_state:
    st.session_state.decisions = []
queue = res.loc[review_mask].copy()
if queue.empty:
    st.success("No samples currently meet the configured high-risk or analytical-QC review criteria.")
else:
    st.caption("Queue includes high-risk model calls and/or analytical QC warnings. A QC warning is not itself a disease-risk classification.")
    for _, r in queue.iterrows():
        reasons = []
        if str(r.call).startswith("HIGH"):
            reasons.append("model high-risk flag")
        if r.analytical_qc_status == "REVIEW":
            reasons.append("analytical QC warning")
        reason_text = " + ".join(reasons)
        with st.expander(f"{r.sample_id} | {reason_text} | score {r.risk_score:.2f}"):
            st.write("**Suspected disorder (model output):**", r.suspected_disorder)
            st.markdown("**Evidence breakdown**")
            evidence_a, evidence_b, evidence_c = st.columns(3)
            evidence_a.metric("Model flags", 2 if "tier2_model" in r.model_evidence else (1 if "tier1_cutoff" in r.model_evidence else 0))
            evidence_b.metric("Top biochemical findings", int(r.metabolite_abnormality_count + r.ratio_abnormality_count))
            evidence_c.metric("Pathway groups", int(r.pathway_count))
            st.write("**Model evidence:**", r.model_evidence)
            st.write("**Biochemical evidence:**", r.biochemical_evidence)
            st.write("**Analytical QC evidence:**", r.analytical_qc_evidence)
            st.write("**Key abnormalities:**", r.key_abnormalities or "none above |z|>=3")
            st.write(
                "**Pathway context (research explanation):**",
                r.pathway_evidence or "No annotated metabolite deviation met the pathway-evidence threshold."
            )
            st.caption(
                "Pathway context groups measured deviations relative to the model's training controls. "
                "It does not establish pathway flux or diagnose a disorder."
            )
            st.write(
                f"**Analytical QC:** {r.analytical_qc_status} — "
                f"{r.signal_completeness_pct:.1f}% signal completeness; "
                f"{r.missing_peak_count} missing peaks; {r.zero_intensity_count} zero signals."
            )
            st.write("Check peak shape, isotope pattern, MS/MS match, retention time, and internal-standard recovery.")
            col_a, col_b, col_c = st.columns(3)
            for col, label in [
                (col_a, "Confirm: refer for diagnostic test"),
                (col_b, "Reject: analytical artefact"),
                (col_c, "Request repeat sample"),
            ]:
                if col.button(label, key=f"{r.sample_id}-{label}"):
                    st.session_state.decisions.append(
                        {"sample_id": r.sample_id, "decision": label,
                         "time": datetime.now().isoformat(timespec="seconds")}
                    )

if st.session_state.decisions:
    log = pd.DataFrame(st.session_state.decisions)
    st.write("Review activity log (current session only)")
    st.dataframe(log, use_container_width=True)
    st.download_button("Export review activity log", log.to_csv(index=False).encode("utf-8-sig"),
                       "review_activity_log.csv", mime="text/csv")
    st.info("This demo keeps review activity in Streamlit session state; it is not yet a durable, database-backed audit trail.")
