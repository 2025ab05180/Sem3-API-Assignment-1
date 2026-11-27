"""Step 1.5 - DataOps workflow (Prefect).

Every activity from 1.3 and 1.4 is a Prefect task. The flow is deployed with
a 2 minute cron schedule (see deploy.py). Logs go to Prefect Cloud through the
run logger and are also written to outputs/logs/pipeline.log. Key results are
published as Prefect artifacts so they show up on the Cloud dashboard.

Run once locally:   python -m pipeline.flow
"""

import csv
import json
import logging
import sys
import time
from datetime import datetime
from pathlib import Path

# the Prefect runner loads this file by path, so make sure the project root
# is importable when it does
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from prefect import flow, get_run_logger, task  # noqa: E402
from prefect.artifacts import create_markdown_artifact, create_table_artifact  # noqa: E402
from prefect.cache_policies import NO_CACHE  # noqa: E402
from prefect.exceptions import MissingContextError  # noqa: E402
from prefect.runtime import flow_run  # noqa: E402

from pipeline import eda, ingestion, preprocessing  # noqa: E402
from pipeline.config import (  # noqa: E402
    DATA_URL, FLOW_NAME, LOG_FILE, PROCESSED_DIR, REPORT_DIR, RUN_HISTORY_FILE, ensure_dirs,
)

ensure_dirs()

_file_log = logging.getLogger("telco_pipeline")
if not _file_log.handlers:
    _h = logging.FileHandler(LOG_FILE, encoding="utf-8")
    _h.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s"))
    _file_log.addHandler(_h)
    _file_log.setLevel(logging.INFO)
    _file_log.propagate = False


def log(msg: str, level: str = "info") -> None:
    """Send the message to the Prefect run logger (-> Cloud) and the local file."""
    run_id = ""
    try:
        getattr(get_run_logger(), level)(msg)
        run_id = f"[{flow_run.name}] " if flow_run.name else ""
    except MissingContextError:
        pass
    getattr(_file_log, level)(run_id + msg)


def _records(df, index_name=None):
    d = df.reset_index().rename(columns={"index": index_name}) if index_name else df
    return json.loads(d.to_json(orient="records"))


# ------------------------------------------------------------------ ingestion
@task(name="ingest-data", retries=2, retry_delay_seconds=15, cache_policy=NO_CACHE)
def ingest_data(source_url: str):
    df, source = ingestion.load_dataset(source_url)
    log(f"Loaded {df.shape[0]} rows x {df.shape[1]} columns from {source}")
    return df


@task(name="validate-data", cache_policy=NO_CACHE)
def validate_data(df):
    info = ingestion.validate_dataset(df)
    log(f"Validation passed: {info}")
    return info


# -------------------------------------------------------------- preprocessing
@task(name="clean-raw-data", cache_policy=NO_CACHE)
def clean_data(df):
    out = preprocessing.clean_raw(df)
    log(f"TotalCharges converted to numeric, dtype now {out['TotalCharges'].dtype}")
    return out


@task(name="summary-statistics", cache_policy=NO_CACHE)
def summary_stats(df):
    num, cat = preprocessing.summary_statistics(df)
    num.to_csv(REPORT_DIR / "summary_statistics_numeric.csv")
    cat.to_csv(REPORT_DIR / "summary_statistics_categorical.csv")
    log("Numeric summary:\n" + num.to_string())
    create_table_artifact(key="telco-summary-statistics", table=_records(num, "column"),
                          description="Summary statistics of numeric columns")
    return num


@task(name="check-missing-values", cache_policy=NO_CACHE)
def check_missing(df):
    rep = preprocessing.missing_value_report(df)
    rep.to_csv(REPORT_DIR / "missing_values.csv")
    total = int(rep["missing_count"].sum())
    with_missing = rep[rep["missing_count"] > 0]
    if total:
        log(f"Found {total} missing values: {with_missing['missing_count'].to_dict()}", "warning")
    else:
        log("No missing values found")
    create_table_artifact(key="telco-missing-values", table=_records(rep, "column"),
                          description="Missing value count per column (before imputation)")
    return total


@task(name="impute-numeric", cache_policy=NO_CACHE)
def impute(df):
    out, filled = preprocessing.impute_numeric(df, strategy="median")
    log(f"Imputation done (median): {filled}" if filled else "Nothing to impute")
    log(f"Missing values remaining after imputation: {int(out.isna().sum().sum())}")
    return out, filled


@task(name="data-types", cache_policy=NO_CACHE)
def data_types(df):
    rep = preprocessing.dtype_report(df)
    rep.to_csv(REPORT_DIR / "data_types.csv")
    log("Data types: " + ", ".join(f"{k}={v}" for k, v in rep["dtype"].value_counts().items()))
    return rep


@task(name="normalize-numeric", cache_policy=NO_CACHE)
def normalize(df):
    scaled, check = preprocessing.normalize(df)
    check.to_csv(REPORT_DIR / "normalization_check.csv")
    scaled.to_csv(PROCESSED_DIR / "telco_churn_normalized.csv", index=False)
    df.to_csv(PROCESSED_DIR / "telco_churn_clean.csv", index=False)
    log("Min-max scaling applied:\n" + check.to_string())
    return scaled


# ------------------------------------------------------------------------ EDA
@task(name="correlation-analysis", cache_policy=NO_CACHE)
def correlation(df):
    pearson, spearman = eda.numeric_correlation(df)
    pearson.to_csv(REPORT_DIR / "correlation_pearson.csv")
    spearman.to_csv(REPORT_DIR / "correlation_spearman.csv")
    log("Pearson correlation with churn: " + pearson["churn_flag"].drop("churn_flag").to_dict().__str__())
    return pearson


@task(name="categorical-association", cache_policy=NO_CACHE)
def categorical_assoc(df):
    assoc = eda.categorical_association(df)
    assoc.to_csv(REPORT_DIR / "categorical_association_chi2.csv", index=False)
    top = assoc.head(3)[["feature", "cramers_v"]].to_dict(orient="records")
    log(f"Strongest categorical associations with churn: {top}")
    return assoc


@task(name="binning", cache_policy=NO_CACHE)
def binning(df):
    binned, tenure_rate, charge_rate = eda.bin_features(df)
    tenure_rate.to_csv(REPORT_DIR / "churn_rate_by_tenure_group.csv")
    charge_rate.to_csv(REPORT_DIR / "churn_rate_by_charge_band.csv")
    log("Churn rate by tenure group: " + tenure_rate["churn_rate_pct"].to_dict().__str__())
    return binned, tenure_rate


@task(name="encoding", cache_policy=NO_CACHE)
def encoding(binned):
    encoded, summary = eda.encode_features(binned)
    encoded.to_csv(PROCESSED_DIR / "telco_churn_encoded.csv", index=False)
    log(f"Label encoded {len(summary['label_encoded'])} cols, one-hot encoded "
        f"{len(summary['one_hot_encoded'])} cols -> {summary['columns_after_encoding']} columns")
    return encoded, summary


@task(name="feature-importance", cache_policy=NO_CACHE)
def importance(encoded):
    top, full, metrics = eda.feature_importance(encoded)
    full.to_csv(REPORT_DIR / "feature_importance.csv", index=False)
    log(f"Random forest check model: accuracy={metrics['accuracy']}, roc_auc={metrics['roc_auc']}")
    log("Top 5 features: " + ", ".join(top["feature"].head(5)))
    create_table_artifact(key="telco-feature-importance", table=_records(top),
                          description="Top 15 features (Random Forest importance and mutual information)")
    return top, metrics


@task(name="visualisations", cache_policy=NO_CACHE)
def charts(df, pearson, tenure_rate, assoc, top):
    paths = eda.create_all_charts(df, pearson, tenure_rate, assoc, top)
    log(f"Saved {len(paths)} charts to outputs/figures")
    return [p.name for p in paths]


@task(name="publish-run-summary", cache_policy=NO_CACHE)
def publish_summary(info, n_missing, filled, metrics, tenure_rate, assoc, top, chart_files, started):
    duration = round(time.time() - started, 2)
    run_name = flow_run.name or "local-run"
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    md = f"""# Telco churn pipeline - run summary

**Run:** {run_name}  |  **Finished:** {ts}  |  **Duration:** {duration} s

| Item | Value |
|---|---|
| Rows ingested | {info['rows']} |
| Columns | {info['columns']} |
| Missing values found | {n_missing} |
| Imputation | {filled if filled else 'not needed'} |
| Check model accuracy | {metrics['accuracy']} |
| Check model ROC-AUC | {metrics['roc_auc']} |
| Charts generated | {len(chart_files)} |

### Churn rate by tenure group
{tenure_rate.to_markdown()}

### Top 5 categorical drivers (Cramer's V)
{assoc.head(5)[['feature', 'cramers_v', 'p_value']].to_markdown(index=False)}

### Top 5 features (Random Forest)
{top.head(5)[['feature', 'rf_importance']].to_markdown(index=False)}
"""
    create_markdown_artifact(key="telco-pipeline-run-summary", markdown=md,
                             description="Latest run of the churn data pipeline")

    new_file = not RUN_HISTORY_FILE.exists()
    with open(RUN_HISTORY_FILE, "a", newline="") as fh:
        w = csv.writer(fh)
        if new_file:
            w.writerow(["timestamp", "run_name", "rows", "missing_found", "accuracy", "roc_auc",
                        "charts", "duration_s"])
        w.writerow([ts, run_name, info["rows"], n_missing, metrics["accuracy"], metrics["roc_auc"],
                    len(chart_files), duration])
    log(f"Run finished in {duration} s")
    return duration


# ----------------------------------------------------------------------- flow
@flow(name=FLOW_NAME, description="Ingest, pre-process and explore the Telco customer churn data.",
      log_prints=True)
def telco_churn_pipeline(source_url: str = DATA_URL):
    started = time.time()
    log("Pipeline started")

    raw = ingest_data(source_url)
    info = validate_data(raw)

    # 1.3 pre-processing
    df = clean_data(raw)
    summary_stats(df)
    n_missing = check_missing(df)
    df, filled = impute(df)
    data_types(df)
    normalize(df)

    # 1.4 EDA
    pearson = correlation(df)
    assoc = categorical_assoc(df)
    binned, tenure_rate = binning(df)
    encoded, _ = encoding(binned)
    top, metrics = importance(encoded)
    chart_files = charts(df, pearson, tenure_rate, assoc, top)

    duration = publish_summary(info, n_missing, filled, metrics, tenure_rate, assoc, top,
                               chart_files, started)
    return {"rows": info["rows"], "missing_found": n_missing, "accuracy": metrics["accuracy"],
            "roc_auc": metrics["roc_auc"], "duration_s": duration}


if __name__ == "__main__":
    print(telco_churn_pipeline())
