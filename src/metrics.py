"""ONE evaluation code path for every model (fairness requirement 3.3)."""
import numpy as np
import pandas as pd

from config import (GENDER_NAMES, RACE_NAMES, REPORT_AGE_EDGES,
                    REPORT_AGE_LABELS)


def regression_metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_pred - y_true
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return {"n": int(len(y_true)), "MAE": mae, "RMSE": rmse, "R2": r2,
            "bias_mean_error": float(err.mean())}


def add_report_groups(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["age_group"] = pd.cut(df["age"], bins=REPORT_AGE_EDGES,
                             labels=REPORT_AGE_LABELS, right=False)
    df["gender_name"] = df["gender"].map(GENDER_NAMES)
    df["race_name"] = df["race"].map(RACE_NAMES)
    return df


def group_metrics(df: pd.DataFrame, y_pred, by: str) -> pd.DataFrame:
    """Error per group (gender / race / age_group) -> bias analysis."""
    df = add_report_groups(df)
    df["pred"] = np.asarray(y_pred, dtype=float)
    rows = []
    for g, sub in df.groupby(by, observed=True):
        m = regression_metrics(sub["age"], sub["pred"])
        rows.append({by: g, **m})
    return pd.DataFrame(rows)
