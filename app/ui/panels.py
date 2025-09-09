# app/ui/panels.py

from __future__ import annotations
from typing import Optional
import io

import pandas as pd
import streamlit as st
import plotly.express as px

from app.pipeline.summarize import classic_business_summary
from app.ui.charts import bar_counts, hist_scores, fig_bytes


def render_preview(df: pd.DataFrame, n: int) -> None:
    """Show a compact preview of the uploaded dataset."""
    st.subheader("Preview")
    st.dataframe(df.head(n), use_container_width=True)


def render_results_supervised(result: dict, no_persist: bool = False) -> None:
    """Show supervised evaluation artifacts (report, confusion matrix, feature importances)."""
    st.subheader("📊 Supervised Performance")
    st.code(result["report"], language="text")

    cm = result["cm"]
    if cm.size == 4:
        tn, fp, fn, tp = cm.ravel()
        st.write(f"Confusion Matrix: TN={tn}, FP={fp}, FN={fn}, TP={tp}")

    feat_imp = result.get("feat_imp")
    if feat_imp is not None and not feat_imp.empty:
        st.markdown("Top 20 Feature Importances")
        st.dataframe(feat_imp.head(20).to_frame("importance"))

        # Plot top 10 with Plotly
        top10 = feat_imp.head(10).sort_values(ascending=True)
        fig = px.bar(
            top10,
            x=top10.values,
            y=top10.index,
            orientation="h",
            title="Top 10 Features",
            labels={"x": "importance", "y": "feature"},
        )
        st.plotly_chart(fig, use_container_width=True)


def render_results_unsupervised(result: dict, no_persist: bool = False) -> None:
    """Show unsupervised summary, evidence view, and robust exports."""
    st.subheader("📈 Unsupervised Summary")
    df = result["df"]

    # Counts & charts
    counts = df["_is_anomaly_pred"].map({0: "Normal", 1: "Anomaly"}).value_counts()
    st.write(counts)

    fig1 = bar_counts(counts, "Normal vs Anomaly (Count)", {"x": "Class", "y": "Records"})
    st.plotly_chart(fig1, use_container_width=True)
    st.session_state["png_anomaly_distribution"] = fig_bytes(fig1)

    fig2 = hist_scores(df, "_anomaly_score", "Anomaly Score Distribution (lower = more suspicious)")
    st.plotly_chart(fig2, use_container_width=True)
    st.session_state["png_score_hist"] = fig_bytes(fig2)

    # Trend (if available)
    if "event_time" in result and result["event_time"] is not None:
        trend = pd.DataFrame({"t": result["event_time"], "anom": df["_is_anomaly_pred"]}).dropna()
        if not trend.empty:
            daily = trend.groupby(trend["t"].dt.floor("D"))["anom"].sum()
            st.line_chart(daily, x=None, y=None)

    # Evidence view (top-50 by score for on-screen triage)
    st.markdown("**Top 50 most suspicious rows (by score):**")
    top50 = df.sort_values("_anomaly_score").head(50)
    st.dataframe(top50, use_container_width=True)

    # Robust exports (ALL anomalies, Top-N by score, and Excel)
    flagged_all = df[df["_is_anomaly_pred"] == 1].copy()
    if flagged_all.empty:
        st.info("No anomalies flagged; nothing to export.")
        return

    if no_persist:
        st.info("Downloads are disabled by no-persist mode.")
        return

    c1, c2, c3 = st.columns(3)

    with c1:
        # Export ALL anomalies (CSV) using Excel-friendly encoding and line endings
        st.download_button(
            "⬇️ Download ALL Anomalies (.csv)",
            flagged_all.to_csv(index=False, encoding="utf-8-sig", lineterminator="\r\n"),
            file_name="anomalies_all.csv",
            mime="text/csv",
            help="UTF-8 with BOM and Windows line breaks for Excel compatibility.",
        )

    with c2:
        # Export Top-N anomalies by score (default 1000)
        topn = st.number_input("Top-N by score (CSV)", min_value=10, max_value=100_000, value=1000, step=10)
        topn_df = flagged_all.sort_values("_anomaly_score").head(int(topn))
        st.download_button(
            "⬇️ Download Top-N by Score (.csv)",
            topn_df.to_csv(index=False, encoding="utf-8-sig", lineterminator="\r\n"),
            file_name=f"anomalies_top{int(topn)}.csv",
            mime="text/csv",
            help="Highest-risk anomalies first (lower score = more suspicious).",
        )

    with c3:
        # Excel export (great for wide tables / commas/newlines in cells)
        try:
            buf = io.BytesIO()
            flagged_all.to_excel(buf, index=False, sheet_name="Anomalies")
            buf.seek(0)
            st.download_button(
                "⬇️ Download ALL Anomalies (.xlsx)",
                data=buf.getvalue(),
                file_name="anomalies_all.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                help="Excel format avoids CSV quoting/wrap issues.",
            )
        except Exception as e:
            st.warning(f"Excel export unavailable: {e}")


def render_sanity_panel(result: dict) -> None:
    """Key metrics at a glance."""
    st.markdown("---")
    st.subheader("✅ Sanity Panel")
    a, b, c, d = st.columns(4)
    a.metric("Mode", result.get("mode", "-"))
    b.metric("Total", f"{result.get('total', 0):,}")
    c.metric("Anomalies", f"{result.get('anomalies', 0):,}")
    d.metric("Anomaly Rate", f"{result.get('pct', 0.0):.2f}%")


def render_summaries(result: dict, rag_text: Optional[str], no_persist: bool = False) -> None:
    """Classic business summary + (optional) RAG executive summary with downloads."""
    st.markdown("---")
    st.subheader("📄 Summaries")

    # Classic business summary
    classic = classic_business_summary(
        result.get("total", 0),
        result.get("anomalies", 0),
        result.get("pct", 0.0),
        result.get("mode", "-"),
        result.get("top_features", []),
        result.get("note"),
    )
    st.markdown("**Classic Business Summary (Markdown)**")
    st.code(classic, language="markdown")

    if not no_persist:
        st.download_button(
            "⬇️ Download Classic Summary (.md)",
            data=classic.encode("utf-8"),
            file_name="business_summary.md",
            mime="text/markdown",
        )

    # RAG executive summary (if available)
    if rag_text:
        st.markdown("**Executive Summary (RAG + OpenAI)**")
        st.markdown(rag_text)
        if not no_persist:
            st.download_button(
                "⬇️ Download AI Summary (.md)",
                data=rag_text.encode("utf-8"),
                file_name="ai_anomaly_summary.md",
                mime="text/markdown",
            )
