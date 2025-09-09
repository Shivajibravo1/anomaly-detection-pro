import csv, re
from io import StringIO
from typing import Optional, Tuple
import pandas as pd

POSSIBLE_ENCODINGS = ['utf-8','utf-8-sig','latin1']
POSSIBLE_DELIMS = [',',';','\t','|']

def robust_read(uploaded_file, sample: Optional[int] = None) -> Tuple[pd.DataFrame,str,str]:
    raw = uploaded_file.read()
    uploaded_file.seek(0)
    for enc in POSSIBLE_ENCODINGS:
        try:
            text = raw.decode(enc, errors='replace')
            try:
                dialect = csv.Sniffer().sniff(text[:20000])
                sep = dialect.delimiter
            except Exception:
                first = next((ln for ln in text.splitlines() if ln.strip()), '')
                sep = max(POSSIBLE_DELIMS, key=lambda d: len(first.split(d)))
            df = pd.read_csv(StringIO(text), sep=sep, engine='python', on_bad_lines='skip')
            if df.shape[1] == 1:  # try regex split
                df = pd.read_csv(StringIO(text), sep=r'[,\t;|]+', engine='python', on_bad_lines='skip', regex=True)
            if sample and len(df) > sample:
                df = df.sample(n=sample, random_state=42)
            return df, enc, sep
        except Exception:
            continue
    uploaded_file.seek(0)
    df = pd.read_csv(uploaded_file, engine='python', on_bad_lines='skip')
    if sample and len(df) > sample:
        df = df.sample(n=sample, random_state=42)
    return df, 'unknown', 'auto'
