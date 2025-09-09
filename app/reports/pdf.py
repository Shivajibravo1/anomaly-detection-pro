from io import BytesIO
from typing import List, Dict, Optional
import pandas as pd

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_JUSTIFY, TA_LEFT, TA_CENTER
from reportlab.platypus import (
    BaseDocTemplate, PageTemplate, Frame,
    Paragraph, Spacer, LongTable, TableStyle, KeepTogether
)
from reportlab.pdfbase.pdfmetrics import stringWidth


# -----------------------------
# Layout & Styles
# -----------------------------
PAGE_SIZE = A4
MARGINS = dict(left=36, right=36, top=40, bottom=48)  # comfortable margins

styles = getSampleStyleSheet()
styles.add(ParagraphStyle(name="H1", parent=styles["Heading1"], fontSize=16, leading=20, spaceAfter=10))
styles.add(ParagraphStyle(name="H2", parent=styles["Heading2"], fontSize=12, leading=16, spaceAfter=6))
styles.add(ParagraphStyle(name="Body", parent=styles["BodyText"], fontSize=9, leading=12, alignment=TA_JUSTIFY))
styles.add(ParagraphStyle(name="Cell", parent=styles["BodyText"], fontSize=9, leading=12, alignment=TA_LEFT))
styles.add(ParagraphStyle(name="Footer", parent=styles["BodyText"], fontSize=8, leading=10, alignment=TA_CENTER, textColor=colors.HexColor("#666666")))


# -----------------------------
# Footer
# -----------------------------
FOOTER_TEXT = "The Application built by Shivaji P, IT PM & Cybersecurity Professional."

def _on_page(canvas, doc):
    canvas.saveState()
    footer_y = MARGINS["bottom"] - 18
    w = stringWidth(FOOTER_TEXT, "Helvetica", 8)
    page_w, page_h = PAGE_SIZE
    x = (page_w - w) / 2.0
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#666666"))
    canvas.drawString(x, footer_y, FOOTER_TEXT)
    canvas.restoreState()


# -----------------------------
# Helpers
# -----------------------------
def _p(text: str, style_name: str = "Cell") -> Paragraph:
    if text is None:
        text = "—"
    return Paragraph(str(text).replace("\n", "<br/>"), styles[style_name])

def _mk_long_table(data, col_widths=None):
    t = LongTable(data, colWidths=col_widths, repeatRows=1, splitByRow=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F2F2F2")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#333333")),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("ALIGN", (0, 0), (-1, -1), "LEFT"),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LINEBEFORE", (0, 0), (0, -1), 0.25, colors.HexColor("#CCCCCC")),
        ("LINEAFTER", (-1, 0), (-1, -1), 0.25, colors.HexColor("#CCCCCC")),
        ("INNERGRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#DDDDDD")),
        ("BOX", (0, 0), (-1, -1), 0.25, colors.HexColor("#CCCCCC")),
        ("BOTTOMPADDING", (0, 0), (-1, 0), 8),
        ("TOPPADDING", (0, 1), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 1), (-1, -1), 6),
    ]))
    # Alternating row shading for readability
    for r in range(1, len(data)):
        if r % 2 == 1:
            t.setStyle(TableStyle([("BACKGROUND", (0, r), (-1, r), colors.whitesmoke)]))
    return t

def _criticality_from_rate(pct: float, has_cves: bool) -> str:
    # Simple, transparent mapping; tune if needed
    if has_cves or pct >= 5.0:
        return "High"
    if pct >= 1.0:
        return "Medium"
    return "Low"

def _default_mitigations(has_cves: bool) -> List[Dict[str, str]]:
    base = [
        {
            "Risk/Issue": "Anomalous traffic patterns",
            "Criticality": "Medium",
            "Mitigation": "Tune detection thresholds; add baseline allow/deny; create SIEM correlation rules",
            "Owner": "SOC Lead", "Timeline": "2 weeks"
        },
        {
            "Risk/Issue": "Excessive failed authentication",
            "Criticality": "Medium",
            "Mitigation": "Enforce MFA; lockout policies; monitor password spraying indicators",
            "Owner": "IAM Team", "Timeline": "1 week"
        },
        {
            "Risk/Issue": "Insufficient logging/retention",
            "Criticality": "Low",
            "Mitigation": "Enable structured audit logs; 90-day hot retention; centralize to SIEM",
            "Owner": "Platform", "Timeline": "3 weeks"
        },
    ]
    if has_cves:
        base.insert(0, {
            "Risk/Issue": "Known vulnerabilities (CVE matched)",
            "Criticality": "High",
            "Mitigation": "Patch/upgrade per vendor advisory; apply compensating WAF/IPS rules; verify post-change",
            "Owner": "SecOps + App Owners",
            "Timeline": "Immediate (≤72h)"
        })
    return base


# -----------------------------
# Main: PDF Generator
# -----------------------------
def generate_pdf_report(
    title: str,
    context: Dict,                # expects: mode,total,anomalies,pct,top_features,notes
    rag_summary: Optional[str],
    anomalies_df: Optional[pd.DataFrame],
    cve_ids: List[str]
) -> bytes:
    # BaseDocTemplate + PageTemplate (for footer)
    buf = BytesIO()
    doc = BaseDocTemplate(
        buf, pagesize=PAGE_SIZE,
        leftMargin=MARGINS["left"], rightMargin=MARGINS["right"],
        topMargin=MARGINS["top"], bottomMargin=MARGINS["bottom"]
    )
    frame = Frame(
        doc.leftMargin, doc.bottomMargin,
        doc.width, doc.height,
        id="normal"
    )
    doc.addPageTemplates(PageTemplate(id="with-footer", frames=[frame], onPage=_on_page))

    story = []

    # Header
    story.append(Paragraph(title, styles["H1"]))
    story.append(Spacer(1, 4))
    story.append(Paragraph("Executive Anomaly Report (Auto-generated)", styles["Body"]))
    story.append(Spacer(1, 10))

    # Overview (key metrics)
    story.append(Paragraph("Overview", styles["H2"]))
    keys_data = [
        [_p("Metric", "Cell"), _p("Value", "Cell")],
        [_p("Detection Mode"), _p(context.get("mode", "-"))],
        [_p("Total Records"), _p(f"{context.get('total', 0):,}")],
        [_p("Anomalies Flagged"), _p(f"{context.get('anomalies', 0):,} ({context.get('pct', 0.0):.2f}%)")],
        [_p("Observed CVE IDs"), _p(", ".join(cve_ids) if cve_ids else "None found in dataset text")],
        [_p("Top Signals/Features"), _p(", ".join(context.get("top_features", [])[:8]) or "N/A")],
    ]
    # Table: use comfortable widths within page frame
    # A4 width ~ 595; content width is doc.width (page minus margins)
    # We'll split as 30% / 70%
    keys_table = _mk_long_table(keys_data, col_widths=[doc.width * 0.30, doc.width * 0.70])
    story.append(keys_table)
    story.append(Spacer(1, 10))

    # Threat Context (technical tone)
    has_cves = bool(cve_ids)
    crit = _criticality_from_rate(context.get("pct", 0.0), has_cves)
    story.append(Paragraph("Threat Context (Technical)", styles["H2"]))
    jargon = (
        "Anomaly telemetry indicates deviations from baseline traffic/behavior distributions. "
        "Signals suggest potential tactics aligned with MITRE ATT&CK (e.g., Discovery, Lateral Movement), "
        "subject to triage and validation. Overall criticality: <b>%s</b> based on anomaly prevalence and CVE presence."
        % crit
    )
    story.append(Paragraph(jargon, styles["Body"]))
    story.append(Spacer(1, 10))

    # Anomaly Details
    story.append(Paragraph("Anomaly Details", styles["H2"]))
    details_header = [_p("Description (Cybersecurity Tone)"), _p("Criticality"), _p("Related CVEs")]
    details_data = [details_header]

    if anomalies_df is not None and not anomalies_df.empty:
        score_col = None
        for col in anomalies_df.columns:
            if col.lower() in ("_anomaly_score", "anomaly_score"):
                score_col = col
                break
        df_show = anomalies_df.copy()
        if score_col is not None:
            df_show = df_show.sort_values(score_col).head(10)
        else:
            df_show = df_show.head(10)

        for _, row in df_show.iterrows():
            desc_parts = ["Outlier event detected across operational metrics"]
            if score_col:
                desc_parts.append(f"(score={row.get(score_col, 'n/a')})")
            # (Optional) enrich description with src/dst/method/uri if available
            desc = " ".join(desc_parts)
            details_data.append([_p(desc), _p(crit), _p(", ".join(cve_ids) if has_cves else "—")])
    else:
        details_data.append([_p("No per-row anomalies captured in this run."), _p("—"), _p("—")])

    # Wider first column; balanced others
    details_table = _mk_long_table(details_data, col_widths=[doc.width * 0.60, doc.width * 0.18, doc.width * 0.22])
    story.append(details_table)
    story.append(Spacer(1, 10))

    # Mitigation Plan
    story.append(Paragraph("Mitigation Plan", styles["H2"]))
    mitigations = _default_mitigations(has_cves)
    mit_data = [[_p("Risk/Issue"), _p("Criticality"), _p("Mitigation"), _p("Owner"), _p("Timeline")]]
    for m in mitigations:
        mit_data.append([
            _p(m["Risk/Issue"]), _p(m["Criticality"]),
            _p(m["Mitigation"]), _p(m["Owner"]), _p(m["Timeline"])
        ])
    # Column widths: issue(26%), crit(10%), mitigation(44%), owner(12%), timeline(8%)
    mit_table = _mk_long_table(
        mit_data,
        col_widths=[
            doc.width * 0.26,
            doc.width * 0.10,
            doc.width * 0.44,
            doc.width * 0.12,
            doc.width * 0.08,
        ],
    )
    story.append(mit_table)
    story.append(Spacer(1, 10))

    # RAG Executive Summary (optional)
    if rag_summary:
        story.append(Paragraph("Executive Summary (RAG)", styles["H2"]))
        # Split paragraphs to avoid extremely long chunks
        for para in rag_summary.split("\n"):
            if para.strip():
                story.append(Paragraph(para.strip(), styles["Body"]))
        story.append(Spacer(1, 6))

    # References
    story.append(Spacer(1, 6))
    story.append(Paragraph(
        "References: NIST CSF 2.0, ISO/IEC 27001:2022, MITRE ATT&CK, OWASP ASVS, CVE/CVSS.",
        styles["Body"]
    ))

    doc.build(story)
    buf.seek(0)
    return buf.read()
