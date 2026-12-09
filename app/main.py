"""REST API + dashboard for the Telco churn DataOps application.

    uvicorn app.main:app --port 8000

Open http://127.0.0.1:8000 for the dashboard and /docs for Swagger UI.
Pipeline / application details come from the Prefect REST API (Prefect Cloud
when you are logged in with `prefect cloud login`), data and model details come
from the files the pipeline writes on every run.
"""

import json
import threading
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app import prefect_service as pf
from app.schemas import CustomerFeatures, PredictionResponse, RunTriggered
from pipeline import model as churn_model
from pipeline.config import (
    DEPLOYMENT_NAME, FIGURE_DIR, FLOW_NAME, KAGGLE_URL, MODEL_FILE, PROCESSED_DIR, REPORT_DIR,
    SCHEDULE_CRON,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"

tags_metadata = [
    {"name": "Health", "description": "Liveness check"},
    {"name": "Application (Prefect)", "description": "Flow, deployment, schedule, runs, tasks, logs "
     "and artifacts read from the Prefect REST API"},
    {"name": "Data and EDA", "description": "Results written by the pipeline on its latest run"},
    {"name": "Model", "description": "Model comparison and churn prediction"},
]

app = FastAPI(
    title="Telco Churn DataOps API",
    version="1.0.0",
    description="Group 107 - AIMLCZG549 Assignment 1. Exposes the Prefect data pipeline, its EDA "
                "results and the churn model through REST endpoints.",
    openapi_tags=tags_metadata,
)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
FIGURE_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/figures", StaticFiles(directory=FIGURE_DIR), name="figures")


# ------------------------------------------------------------------ helpers
_model_lock = threading.Lock()
_model_cache = {"mtime": None, "bundle": None}


def get_model():
    """Load the model, and reload it whenever a pipeline run has saved a new one."""
    if not MODEL_FILE.exists():
        raise HTTPException(503, "Model not trained yet - run the pipeline first")
    mtime = MODEL_FILE.stat().st_mtime
    with _model_lock:
        if _model_cache["mtime"] != mtime:
            _model_cache["bundle"] = churn_model.load_model()
            _model_cache["mtime"] = mtime
        return _model_cache["bundle"]


def _csv(name, **kw):
    path = REPORT_DIR / name
    if not path.exists():
        raise HTTPException(503, f"{name} not found - run the pipeline first")
    return pd.read_csv(path, **kw)


def _json(name):
    path = REPORT_DIR / name
    if not path.exists():
        raise HTTPException(503, f"{name} not found - run the pipeline first")
    return json.loads(path.read_text())


def _records(df):
    return json.loads(df.to_json(orient="records"))


def prefect_call(fn, *args):
    try:
        return fn(*args)
    except pf.PrefectNotFound:
        raise HTTPException(404, "Not found in Prefect")
    except pf.PrefectUnavailable as exc:
        raise HTTPException(503, str(exc))


def _run_row(r):
    return {
        "id": r["id"], "name": r["name"], "state": r["state_name"], "state_type": r["state_type"],
        "start_time": r.get("start_time"), "end_time": r.get("end_time"),
        "duration_s": round(r.get("total_run_time") or 0, 2), "tags": r.get("tags", []),
    }


# ------------------------------------------------------------------- routes
@app.get("/", include_in_schema=False)
def dashboard():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health", tags=["Health"])
def health():
    return {
        "status": "ok",
        "model_available": MODEL_FILE.exists(),
        "prefect_api_configured": pf.api_url() is not None,
    }


@app.get("/api/app/info", tags=["Application (Prefect)"])
def app_info():
    """Key application details: flow, deployment and schedule."""
    flow = prefect_call(pf.get_flow)
    dep = prefect_call(pf.get_deployment)
    schedules = prefect_call(pf.get_schedules, dep["id"])
    return {
        "application": "Telco customer churn data pipeline",
        "prefect_api": pf.api_url(),
        "flow": {"id": flow["id"], "name": flow["name"], "created": flow["created"]},
        "deployment": {
            "id": dep["id"], "name": dep["name"], "version": dep.get("version"),
            "status": dep.get("status"), "paused": dep.get("paused"), "tags": dep.get("tags"),
            "entrypoint": dep.get("entrypoint"), "description": dep.get("description"),
            "last_polled": dep.get("last_polled"),
        },
        "schedules": [{"cron": s["schedule"].get("cron"), "timezone": s["schedule"].get("timezone") or "UTC",
                       "active": s.get("active")} for s in schedules],
    }


@app.get("/api/pipeline/status", tags=["Application (Prefect)"])
def pipeline_status():
    """Latest run, run counts by state, success rate and next scheduled run."""
    flow = prefect_call(pf.get_flow)
    counts = {s.lower(): prefect_call(pf.count_runs, flow["id"], [s])
              for s in ["COMPLETED", "FAILED", "CRASHED", "RUNNING", "SCHEDULED"]}
    finished = counts["completed"] + counts["failed"] + counts["crashed"]
    recent = prefect_call(pf.recent_runs, flow["id"], 20)
    done = [r for r in recent if r["state_type"] == "COMPLETED"]
    nxt = prefect_call(pf.next_scheduled_run, flow["id"])
    return {
        "flow": FLOW_NAME,
        "deployment": DEPLOYMENT_NAME,
        "schedule": SCHEDULE_CRON,
        "latest_run": _run_row(recent[0]) if recent else None,
        "run_counts": counts,
        "total_executions": finished,
        "success_rate_pct": round(100 * counts["completed"] / finished, 1) if finished else None,
        "avg_duration_s": round(sum(r["total_run_time"] for r in done) / len(done), 2) if done else None,
        "next_run": {"name": nxt["name"], "expected_start_time": nxt["expected_start_time"],
                     "seconds_remaining": pf.seconds_until(nxt["expected_start_time"])} if nxt else None,
    }


@app.get("/api/pipeline/history", tags=["Application (Prefect)"])
def pipeline_history(limit: int = Query(10, ge=1, le=100)):
    flow = prefect_call(pf.get_flow)
    return [_run_row(r) for r in prefect_call(pf.recent_runs, flow["id"], limit)]


@app.get("/api/pipeline/runs/{run_id}", tags=["Application (Prefect)"])
def pipeline_run(run_id: str):
    return _run_row(prefect_call(pf.get_flow_run, run_id))


@app.get("/api/pipeline/runs/{run_id}/tasks", tags=["Application (Prefect)"])
def pipeline_run_tasks(run_id: str):
    prefect_call(pf.get_flow_run, run_id)  # 404 for an unknown run
    return [{"name": t["name"], "state": t["state_name"], "start_time": t.get("start_time"),
             "duration_s": round(t.get("total_run_time") or 0, 2)}
            for t in prefect_call(pf.task_runs, run_id)]


@app.get("/api/pipeline/runs/{run_id}/logs", tags=["Application (Prefect)"])
def pipeline_run_logs(run_id: str, limit: int = Query(200, ge=1, le=200)):
    prefect_call(pf.get_flow_run, run_id)
    levels = {10: "DEBUG", 20: "INFO", 30: "WARNING", 40: "ERROR", 50: "CRITICAL"}
    return [{"timestamp": lg["timestamp"], "level": levels.get(lg["level"], lg["level"]),
             "message": lg["message"]} for lg in prefect_call(pf.run_logs, run_id, limit)]


@app.get("/api/pipeline/artifacts", tags=["Application (Prefect)"])
def pipeline_artifacts():
    return [{"key": a["key"], "type": a["type"], "description": a.get("description"),
             "updated": a.get("updated")} for a in prefect_call(pf.latest_artifacts)]


@app.post("/api/pipeline/run", status_code=202, response_model=RunTriggered,
          tags=["Application (Prefect)"])
def run_pipeline_now():
    """Ask Prefect to start an extra run of the deployment right away (202 Accepted)."""
    dep = prefect_call(pf.get_deployment)
    run = prefect_call(pf.trigger_run, dep["id"])
    return RunTriggered(message="Flow run created - the serving process will pick it up",
                        flow_run_id=run["id"], flow_run_name=run["name"], state=run["state_name"],
                        expected_start_time=run.get("expected_start_time"))


@app.get("/api/dataset/summary", tags=["Data and EDA"])
def dataset_summary():
    overview = _csv("dataset_overview.csv", index_col=0)["value"].to_dict()
    missing = _csv("missing_values.csv", index_col=0)
    dtypes = _csv("data_types.csv", index_col=0)
    numeric = _csv("summary_statistics_numeric.csv", index_col=0)
    last = _json("last_run_summary.json")
    return {
        "dataset": "Telco Customer Churn",
        "kaggle": KAGGLE_URL,
        "rows": last["rows"],
        "columns": last["columns"],
        "churn_rate_pct": float(overview.get("churn_rate_pct", 0)),
        "missing_values_before_imputation": {k: int(v) for k, v in missing["missing_count"].items() if v > 0},
        "imputation": last["imputed"],
        "dtype_counts": dtypes["dtype"].value_counts().to_dict(),
        "numeric_summary": json.loads(numeric.to_json(orient="index")),
        "last_processed_by_run": last["run_name"],
        "last_processed_at": last["finished_at"],
    }


@app.get("/api/dataset/sample", tags=["Data and EDA"])
def dataset_sample(n: int = Query(5, ge=1, le=50)):
    path = PROCESSED_DIR / "telco_churn_clean.csv"
    if not path.exists():
        raise HTTPException(503, "Processed data not found - run the pipeline first")
    return _records(pd.read_csv(path, nrows=n))


@app.get("/api/eda", tags=["Data and EDA"])
def eda_results():
    pearson = _csv("correlation_pearson.csv", index_col=0)
    assoc = _csv("categorical_association_chi2.csv")
    tenure = _csv("churn_rate_by_tenure_group.csv")
    charges = _csv("churn_rate_by_charge_band.csv")
    fi = _csv("feature_importance.csv")
    charts = sorted(p.name for p in FIGURE_DIR.glob("*.png"))
    return {
        "correlation_with_churn": pearson["churn_flag"].drop("churn_flag").round(3).to_dict(),
        "categorical_association": _records(assoc[["feature", "chi2", "p_value", "cramers_v"]]),
        "churn_rate_by_tenure_group": _records(tenure),
        "churn_rate_by_monthly_charge_band": _records(charges),
        "top_features": _records(fi.head(10)),
        "charts": [{"name": c, "url": f"/figures/{c}"} for c in charts],
    }


@app.get("/api/model/metrics", tags=["Model"])
def model_metrics():
    return _json("model_comparison.json")


@app.post("/api/predict", response_model=PredictionResponse, tags=["Model"])
def predict(customer: CustomerFeatures):
    """Churn probability for one customer, using the model saved by the latest pipeline run."""
    result = churn_model.predict_one(get_model(), customer.model_dump())
    return PredictionResponse(**result, input=customer)
