from typing import Optional, Tuple
import pandas as pd
import numpy as np

ID_LIKE_KEYS = ['ip','addr','mac','user','account','session','uri','url','path','hostname','email','device','client','server']

def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = (
        df.columns.astype(str).str.strip().str.lower()
          .str.replace(r'\s+','_',regex=True)
          .str.replace(r'[^0-9a-z_]', '', regex=True)
    )
    return df

def detect_event_time(df: pd.DataFrame) -> Optional[pd.Series]:
    for c in df.columns:
        if any(k in c for k in ['time','date','timestamp','ts']):
            dt = pd.to_datetime(df[c], errors='coerce', utc=True)
            if dt.notna().any():
                df['_event_time'] = dt
                df['_event_time_s'] = (dt.view('int64') // 10**9)
                return dt
    return None

def apply_masking(df: pd.DataFrame) -> pd.DataFrame:
    def mask_series(s: pd.Series) -> pd.Series:
        return s.astype(str).apply(lambda x: f"mask_{abs(hash(x)) % 10**8}")
    for c in df.columns:
        if any(k in c for k in ID_LIKE_KEYS):
            try:
                df[c] = mask_series(df[c])
            except Exception:
                pass
    return df

def _encode_categoricals(df_num: pd.DataFrame, df_all: pd.DataFrame, max_onehot=12) -> pd.DataFrame:
    df_out = df_num.copy()
    cat_cols = [c for c in df_all.columns if df_all[c].dtype == object]
    for c in cat_cols:
        vc = df_all[c].astype(str).value_counts()
        if len(vc) == 0:
            continue
        if len(vc) <= max_onehot:
            oh = pd.get_dummies(df_all[c].astype(str), prefix=c)
            df_out = pd.concat([df_out, oh], axis=1)
        else:
            freq_map = (vc / vc.sum()).to_dict()
            df_out[c + "_freq"] = df_all[c].astype(str).map(freq_map).fillna(0.0)
    return df_out

def build_model_frame(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    df_all = df.copy()
    df_num = pd.DataFrame(index=df_all.index)

    if '_event_time_s' in df_all.columns:
        df_num['_event_time_s'] = pd.to_numeric(df_all['_event_time_s'], errors='coerce')

    for c in df_all.columns:
        if pd.api.types.is_numeric_dtype(df_all[c]):
            df_num[c] = pd.to_numeric(df_all[c], errors='coerce')

    X = _encode_categoricals(df_num, df_all)
    X = X.dropna(axis=1, how='all').fillna(0.0)
    if X.empty:
        raise ValueError("No usable features after preprocessing.")
    return X, df_all
