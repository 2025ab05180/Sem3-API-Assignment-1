"""Step 1.2 - Data ingestion.

Run on its own:   python -m pipeline.ingestion
"""

import io

import pandas as pd
import requests

from pipeline.config import (
    DATA_URL, EXPECTED_COLUMNS, FEATURE_DESCRIPTIONS, ID_COL, KAGGLE_URL, MIN_ROWS, RAW_FILE,
    REPORT_DIR, TARGET, ensure_dirs,
)


def download_dataset(url: str = DATA_URL, timeout: int = 30) -> pd.DataFrame:
    resp = requests.get(url, timeout=timeout)
    resp.raise_for_status()
    return pd.read_csv(io.StringIO(resp.text))


def load_dataset(url: str = DATA_URL, local_copy=RAW_FILE):
    """Pull the CSV from the public URL and keep a local copy.

    If the network call fails we fall back to the last copy saved in
    data/raw so that a scheduled run does not fail just because GitHub
    was slow for a moment.
    Returns (dataframe, source_used).
    """
    try:
        df = download_dataset(url)
        local_copy.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(local_copy, index=False)
        return df, url
    except Exception as exc:  # network / HTTP errors
        if not local_copy.exists():
            raise RuntimeError(f"Download failed and no local copy found: {exc}") from exc
        return pd.read_csv(local_copy), str(local_copy)


def validate_dataset(df: pd.DataFrame) -> dict:
    missing_cols = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset is missing expected columns: {missing_cols}")
    if len(df) < MIN_ROWS:
        raise ValueError(f"Only {len(df)} rows found, need at least {MIN_ROWS}")
    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "duplicate_ids": int(df["customerID"].duplicated().sum()),
    }


def data_dictionary(df: pd.DataFrame) -> pd.DataFrame:
    """One row per column: role, raw dtype, unique count, example values, description."""
    rows = []
    for col in df.columns:
        role = "identifier" if col == ID_COL else "target" if col == TARGET else "feature"
        examples = ", ".join(map(str, df[col].dropna().unique()[:4]))
        rows.append({
            "column": col,
            "role": role,
            "raw_dtype": str(df[col].dtype),
            "unique_values": int(df[col].nunique()),
            "example_values": examples,
            "description": FEATURE_DESCRIPTIONS.get(col, ""),
        })
    return pd.DataFrame(rows)


def dataset_overview(df: pd.DataFrame, source: str) -> dict:
    churn = df[TARGET].value_counts()
    return {
        "source_used": source,
        "kaggle_page": KAGGLE_URL,
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "features": int(df.shape[1] - 2),  # minus customerID and Churn
        "target": TARGET,
        "churn_yes": int(churn.get("Yes", 0)),
        "churn_no": int(churn.get("No", 0)),
        "churn_rate_pct": round(100 * churn.get("Yes", 0) / len(df), 2),
        # TotalCharges is blank (not NaN) for brand-new customers in the raw file
        "blank_total_charges": int((df["TotalCharges"].astype(str).str.strip() == "").sum()),
    }


if __name__ == "__main__":
    ensure_dirs()
    data, used = load_dataset()
    checks = validate_dataset(data)
    overview = dataset_overview(data, used)
    dictionary = data_dictionary(data)

    pd.Series(overview).to_frame("value").to_csv(REPORT_DIR / "dataset_overview.csv")
    dictionary.to_csv(REPORT_DIR / "data_dictionary.csv", index=False)

    pd.set_option("display.width", 200)
    pd.set_option("display.max_colwidth", 60)
    print("=== Data ingestion ===")
    for k, v in {**overview, **checks}.items():
        print(f"{k:22}: {v}")
    print("\n=== First 5 rows ===")
    print(data.head().to_string())
    print("\n=== Data dictionary ===")
    print(dictionary[["column", "role", "raw_dtype", "unique_values", "description"]].to_string(index=False))
    print(f"\nSaved local copy to {RAW_FILE}")
    print(f"Saved dataset_overview.csv and data_dictionary.csv to {REPORT_DIR}")
