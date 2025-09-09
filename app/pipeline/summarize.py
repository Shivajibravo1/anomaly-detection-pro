from typing import List, Optional

def classic_business_summary(total:int, anomalies:int, pct:float, mode:str, top_features:Optional[list]=None, notes:Optional[str]=None)->str:
    lines = ["# Anomaly Detection – Executive Summary\n"]
    lines.append(f"- **Mode:** {mode}")
    lines.append(f"- **Total records analyzed:** {total:,}")
    lines.append(f"- **Anomalies flagged:** {anomalies:,} (**{pct:.2f}%**)")
    if top_features:
        lines.append(f"- **Top signal drivers:** {', '.join(top_features[:8])}")
    if notes:
        lines.append(f"- **Notes:** {notes}")
    lines.append("\n**Interpretation:** Lower (more negative) `anomaly_score` indicates more suspicious events.\n")
    return "\n".join(lines)
