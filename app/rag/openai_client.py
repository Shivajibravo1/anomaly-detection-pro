from typing import List, Tuple
from openai import OpenAI
from app.rag.kb import retrieve

def build_rag_prompt(result: dict, cves: List[str]) -> str:
    mode = result["mode"]; total = result["total"]; anomalies = result["anomalies"]; pct = result["pct"]
    top_features = ", ".join(result.get("top_features", [])[:8]) or "N/A"
    trends = "Yes" if result.get("event_time") is not None else "No"
    models_used = "RandomForest (supervised) and/or IsolationForest (unsupervised)"
    cve_text = ", ".join(sorted(set(cves))) if cves else "None observed in dataset text."

    # RAG retrieve against our mini-KB
    qry = f"anomaly rate {pct:.2f}% features {top_features} CVEs {cve_text}"
    refs = retrieve(qry, topk=3)
    refs_text = "\n".join([f"- {t}: {x}" for (t,x) in refs])

    return f"""
You are a senior cyber risk analyst writing for executives. Produce a comprehensive (≈250–350 words) but crisp summary.

Context:
- Detection Mode: {mode}
- Total Records: {total}
- Anomalies Flagged: {anomalies} ({pct:.2f}%)
- Top Signals/Features: {top_features}
- Time Trend Available: {trends}
- Models: {models_used}
- Observed CVE IDs: {cve_text}

Incorporate references (synthesize, don't copy): 
{refs_text}

**Structure (use bold section headers):**
1) **Overview**
2) **Key Findings**
3) **Business Impact & Risk** (tie to NIST CSF / ISO 27001)
4) **Threat Context** (map to MITRE ATT&CK; cite any CVEs)
5) **Mitigations & Next Steps** (5–8 bullets)

No code. Board-ready language.
"""

def generate_rag_summary(api_key: str, model: str, prompt: str) -> str:
    client = OpenAI(api_key=api_key)
    resp = client.responses.create(model=model, input=[{"role":"user","content":prompt}])
    text = getattr(resp, "output_text", None)
    if not text:
        try:
            text = resp.choices[0].message.content[0].text
        except Exception:
            text = "Unable to parse model output."
    return text
