"""Step 1.3 - Data pre-processing.

Summary statistics, missing value check, imputation of numeric columns,
data types and normalisation.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from pipeline.config import ID_COL, NUMERIC_COLS


def clean_raw(df: pd.DataFrame) -> pd.DataFrame:
    """Basic cleanup needed before we can profile the data.

    TotalCharges comes in as text because 11 rows have a blank space instead
    of a number. Converting it exposes those as real NaN values.
    """
    out = df.copy()
    out = out.replace(r"^\s*$", np.nan, regex=True)
    out["TotalCharges"] = pd.to_numeric(out["TotalCharges"], errors="coerce")
    out = out.drop_duplicates(subset=ID_COL)
    return out


def summary_statistics(df: pd.DataFrame):
    num = df.select_dtypes(include="number").describe().T
    num["skew"] = df.select_dtypes(include="number").skew()
    num = num.round(3)

    cat = df.select_dtypes(exclude="number").drop(columns=[ID_COL], errors="ignore")
    cat = cat.describe().T
    return num, cat


def missing_value_report(df: pd.DataFrame) -> pd.DataFrame:
    rep = pd.DataFrame({
        "missing_count": df.isna().sum(),
        "missing_pct": (df.isna().mean() * 100).round(3),
    })
    return rep.sort_values("missing_count", ascending=False)


def impute_numeric(df: pd.DataFrame, strategy: str = "median"):
    """Fill NaNs in numeric columns. Median is used by default because
    TotalCharges is right-skewed, so the mean would be pulled up."""
    out = df.copy()
    filled = {}
    for col in out.select_dtypes(include="number").columns:
        n_missing = int(out[col].isna().sum())
        if n_missing == 0:
            continue
        value = out[col].median() if strategy == "median" else out[col].mean()
        out[col] = out[col].fillna(value)
        filled[col] = {"rows_filled": n_missing, "fill_value": round(float(value), 3)}
    return out, filled


def dtype_report(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "unique_values": df.nunique(),
        "example": df.iloc[0],
    })


def normalize(df: pd.DataFrame, cols=None):
    """Min-max scale the continuous columns to [0, 1].

    Returns the scaled frame and a small before/after table so the change
    can be shown in the report and on the dashboard.
    """
    cols = cols or NUMERIC_COLS
    scaler = MinMaxScaler()
    out = df.copy()
    out[cols] = scaler.fit_transform(df[cols])

    check = pd.DataFrame({
        "min_before": df[cols].min(),
        "max_before": df[cols].max(),
        "mean_before": df[cols].mean(),
        "min_after": out[cols].min(),
        "max_after": out[cols].max(),
        "mean_after": out[cols].mean(),
    }).round(3)
    return out, check
