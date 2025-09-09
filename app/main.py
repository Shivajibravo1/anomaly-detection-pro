# app/main.py — Streamlit entrypoint for Anomaly Detection PRO

# --- import safety guard: ensure project root is on sys.path ---
import os, sys
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
# ---------------------------------------------------------------

import streamlit as st

# UI
from app.ui.sidebar import get_sidebar_inputs
from app.ui.panels import (
    render_preview,
    render_results_supervised,
    render_results_unsupervised,
    render_sanity_panel,
    render_summaries,
)

# Pipeline
from app.pipeline.load import robust_read
from app.pipeline.preprocess import (
    normalize_columns,
    detect_event_time,
    apply_masking,
    build_model_frame,
)
from app.pipeline.detect import (
    run_business_auto,
    run_supervised,
    run_unsupervised,
    add_pseudo_labels,
)

# RAG
from app.rag.openai_client import build_rag_prompt, generate_rag_summary

# Utils
from app.utils.helpers import extract_cves

# Reports (PDF)
from app.reports.pdf import generate_pdf_report


# ------------------------------------------------------------------------------------
# Streamlit App
# ------------------------------------------------------------------------------------
st.set_page_config(page_title="Anomaly Detection PRO", layout="wide")
st.title("🔍 Anomaly Detection PRO")
st.caption("The Intelligent Bot for Anamoly Threat Analysis")
st.caption("Developed by SHIVAJI P, IT PM")

# Initialize session vars
if "result" not in st.session_state:
    st.session_state["result"] = None
if "rag_text" not in st.session_state:
    st.session_state["rag_text"] = None

# Sidebar inputs
inputs = get_sidebar_inputs()

# Require upload
if not inputs.upload:
    st.info("Upload a CSV/TSV/LOG file to begin.")
    st.stop()

# Load + preview
try:
    df_raw, enc, sep = robust_read(inputs.upload, sample=inputs.sample_rows if inputs.do_sampling else None)
except Exception as e:
    st.error(f"Failed to read file: {e}")
    st.stop()

st.success(f"Loaded: shape={df_raw.shape} • encoding={enc} • delimiter='{sep}'")
render_preview(df_raw, inputs.preview_n)

# Normalize + time + optional masking
df = normalize_columns(df_raw)
event_time = detect_event_time(df)  # sets _event_time & _event_time_s inside df if found
if inputs.mask_identifiers:
    df = apply_masking(df)

# Build modeling frame (numeric + encoded categoricals)
try:
    X, df_work = build_model_frame(df)
except Exception as e:
    st.error(f"Preprocessing produced no usable features: {e}")
    st.stop()

# Business (Auto) vs Analyst
if inputs.ux_mode == "Business":
    if st.button("▶️ Run (Auto)"):
        st.session_state["result"] = run_business_auto(X, df_work, event_time)
else:
    # Analyst controls
    if inputs.mode == "Supervised":
        if st.button("Train Supervised"):
            try:
                st.session_state["result"] = run_supervised(
                    X, df_work, event_time,
                    n_trees=inputs.rf_trees,
                    max_depth=inputs.rf_max_depth,
                    test_size=inputs.test_size,
                    random_state=inputs.random_state,
                )
            except Exception as e:
                st.error(str(e))
    else:
        if st.button("Run Unsupervised"):
            st.session_state["result"] = run_unsupervised(
                X, df_work, event_time,
                n_trees=inputs.if_trees,
                contamination=inputs.contamination,
                random_state=inputs.random_state,
            )
        if st.session_state.get("result"):
            if st.button("✅ Propose labels from unsupervised"):
                st.session_state["result"] = add_pseudo_labels(st.session_state["result"])
                st.success("Pseudo-labels added. Switch to Supervised to evaluate.")

# Results
result = st.session_state.get("result")
if result:
    if result["mode"].startswith("Supervised"):
        render_results_supervised(result)
    else:
        render_results_unsupervised(result)

    render_sanity_panel(result)

    # --- RAG Executive Summary ---
    st.markdown("---")
    st.subheader("🧠 Executive Summary")
    api_key = st.text_input("OpenAI API Key", type="password", placeholder="sk-...")
    model = st.selectbox("Model", ["gpt-4o-mini", "gpt-4o"], index=0)

    if st.button("Generate Report"):
        if not api_key:
            st.error("Enter your OpenAI API key.")
        else:
            try:
                # Build prompt from context + quick KB retrieval
                prompt = build_rag_prompt(result, extract_cves(result.get("df")) if result.get("df") is not None else [])
                st.session_state["rag_text"] = generate_rag_summary(api_key, model, prompt)
                st.success("Summary generated.")
            except Exception as e:
                st.error(f"OpenAI summary failed: {e}")

    # Show Classic + RAG summaries with downloads
    render_summaries(result, st.session_state.get("rag_text"), inputs.no_persist)

    # --- PDF Report download ---
    # Build anomalies_df (unsupervised predictions preferred; fallback to labeled)
    dfw = result.get("df")
    anomalies_df = None
    if dfw is not None:
        if "_is_anomaly_pred" in dfw.columns:
            anomalies_df = dfw[dfw["_is_anomaly_pred"] == 1].copy()
        elif "is_anomaly" in dfw.columns:
            anomalies_df = dfw[dfw["is_anomaly"] == 1].copy()

    # CVEs from the working dataframe
    try:
        cves = extract_cves(dfw) if dfw is not None else []
    except Exception:
        cves = []

    # Create PDF bytes
    pdf_bytes = generate_pdf_report(
        title="Anomaly Detection Report",
        context=dict(
            mode=result.get("mode"),
            total=result.get("total", 0),
            anomalies=result.get("anomalies", 0),
            pct=result.get("pct", 0.0),
            top_features=result.get("top_features", []),
            notes=result.get("note", ""),
        ),
        rag_summary=st.session_state.get("rag_text"),
        anomalies_df=anomalies_df,
        cve_ids=cves,
    )

    # Download (respect no-persist)
    if not inputs.no_persist:
        st.download_button(
            "⬇️ Download Report",
            data=pdf_bytes,
            file_name="anomaly_report.pdf",
            mime="application/pdf",
            help="Board-ready PDF with anomalies, risk/CVE mapping, criticality, and mitigation plan.",
        )

else:
    st.info("Run detection (Business or Analyst) to see results and exports.")
