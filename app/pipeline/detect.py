from typing import Dict, Any, Optional
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

LABEL_ALIASES = ['label','labels','class','attack','category','tag','malicious','outcome','is_anomaly','anomaly']

def _autodetect_labels(df: pd.DataFrame) -> Optional[str]:
    for c in LABEL_ALIASES:
        if c in df.columns:
            return c
    return None

def _normalize_label_series(s: pd.Series) -> pd.Series:
    def to_anomaly(v):
        v = str(v).strip().upper()
        return 0 if v in {'BENIGN','0','FALSE','NORMAL','CLEAN'} or 'BENIGN' in v else 1
    return s.map(to_anomaly)

def run_business_auto(X: pd.DataFrame, df: pd.DataFrame, event_time) -> Dict[str, Any]:
    label_col = _autodetect_labels(df)
    if label_col is not None:
        y = _normalize_label_series(df[label_col]).astype(int)
        if y.nunique() >= 2:
            return run_supervised(X, df, event_time, 200, 0, 0.2, 42)
    # else unsupervised
    return run_unsupervised(X, df, event_time, n_trees=400, contamination='auto', random_state=42)

def run_supervised(X, df, event_time, n_trees, max_depth, test_size, random_state) -> Dict[str, Any]:
    label_col = _autodetect_labels(df)
    if label_col is None:
        raise ValueError("No label column detected.")
    y = _normalize_label_series(df[label_col]).astype(int)
    if y.nunique() < 2:
        raise ValueError("Label column has only one class.")

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, stratify=y, random_state=random_state)
    clf = RandomForestClassifier(n_estimators=n_trees, max_depth=None if max_depth==0 else max_depth, random_state=random_state, n_jobs=-1)
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)

    feat_imp = pd.Series(clf.feature_importances_, index=X.columns).sort_values(ascending=False)
    cm = confusion_matrix(y_test, preds)
    report = classification_report(y_test, preds, digits=4)
    total = len(X_test)
    anomalies = int((preds==1).sum())
    pct = (anomalies/total*100) if total else 0

    return dict(
        mode="Supervised (RandomForest)",
        total=int(total), anomalies=int(anomalies), pct=float(pct),
        top_features=list(feat_imp.head(10).index),
        feat_imp=feat_imp, cm=cm, report=report,
        df=df, event_time=event_time, preds=pd.Series(preds, index=X_test.index)
    )

def run_unsupervised(X, df, event_time, n_trees=400, contamination='auto', random_state=42) -> Dict[str, Any]:
    iso = IsolationForest(n_estimators=n_trees, contamination=contamination, random_state=random_state, n_jobs=-1)
    iso.fit(X)
    df = df.copy()
    df['_anomaly_score'] = iso.decision_function(X)
    df['_is_anomaly_pred'] = (iso.predict(X) == -1).astype(int)

    total = len(df)
    anomalies = int(df['_is_anomaly_pred'].sum())
    pct = (anomalies/total*100) if total else 0
    return dict(
        mode="Unsupervised (IsolationForest)",
        total=int(total), anomalies=int(anomalies), pct=float(pct),
        df=df, event_time=event_time
    )

def add_pseudo_labels(result: Dict[str, Any]) -> Dict[str, Any]:
    if "df" in result and "_is_anomaly_pred" in result["df"].columns:
        result = result.copy()
        result["df"] = result["df"].copy()
        result["df"]["is_anomaly"] = result["df"]["_is_anomaly_pred"]
        result["note"] = "Pseudo-labels added (is_anomaly). Re-run Supervised to evaluate."
    return result
