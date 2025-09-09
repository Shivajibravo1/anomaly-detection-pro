import re
import pandas as pd

_CVE_RE = re.compile(r"\bCVE-\d{4}-\d{4,7}\b", flags=re.IGNORECASE)

def extract_cves(df: pd.DataFrame):
    hits = set()
    for c in df.columns:
        if df[c].dtype == object:
            df[c].dropna().astype(str).str.findall(_CVE_RE).apply(lambda lst: [hits.add(h.upper()) for h in lst])
    return sorted(hits)
