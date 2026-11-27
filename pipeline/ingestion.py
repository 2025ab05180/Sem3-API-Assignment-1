"""Step 1.2 - Data ingestion."""

import io

import pandas as pd
import requests

from pipeline.config import DATA_URL, EXPECTED_COLUMNS, MIN_ROWS, RAW_FILE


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
