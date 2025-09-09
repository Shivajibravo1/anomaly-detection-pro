from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

KB_DOCS = [
    ("NIST CSF 2.0","Identify→Protect→Detect→Respond→Recover; risk-based controls and outcomes."),
    ("ISO/IEC 27001:2022","ISMS focus: risk treatment, Annex A controls, logging, supplier risk, continual improvement."),
    ("MITRE ATT&CK","Tactics/techniques across kill-chain; map anomalies to techniques for triage."),
    ("OWASP ASVS / Top 10","AppSec verification; auth, input validation, logging, session, privilege."),
    ("CVE/CVSS","CVE IDs identify vulns; CVSS indicates severity; combine with asset criticality/exploitability.")
]
KB_TEXTS = [f"{t} - {x}" for t,x in KB_DOCS]
VEC = TfidfVectorizer(stop_words="english").fit(KB_TEXTS)
KB_EMB = VEC.transform(KB_TEXTS)

def retrieve(query:str, topk:int=3):
    qv = VEC.transform([query])
    sims = cosine_similarity(qv, KB_EMB).ravel()
    idx = sims.argsort()[::-1][:topk]
    return [KB_DOCS[i] for i in idx]
