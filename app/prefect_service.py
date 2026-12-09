"""Thin wrapper around the Prefect REST API (Prefect Cloud or a Prefect server).

The FastAPI app uses this to read the application details that Prefect keeps:
flow, deployment, schedule, flow runs, task runs, logs and artifacts.
"""

import os
from datetime import datetime, timezone

import requests

from pipeline.config import DEPLOYMENT_NAME, FLOW_NAME


class PrefectUnavailable(Exception):
    pass


class PrefectNotFound(Exception):
    pass


def _connection():
    url = os.getenv("PREFECT_API_URL")
    key = os.getenv("PREFECT_API_KEY")
    if not url:
        try:
            from prefect.settings import PREFECT_API_KEY, PREFECT_API_URL
            url = PREFECT_API_URL.value()
            profile_key = PREFECT_API_KEY.value()
            if not key and profile_key:
                # plain str in recent Prefect versions, SecretStr in older ones
                key = getattr(profile_key, "get_secret_value", lambda: profile_key)()
        except Exception:  # prefect not configured
            url = None
    if not url:
        raise PrefectUnavailable("PREFECT_API_URL is not set - run `prefect cloud login` first")
    return url.rstrip("/"), key


def _request(method, path, body=None):
    base, key = _connection()
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    try:
        resp = requests.request(method, base + path, json=body, headers=headers, timeout=15)
    except requests.RequestException as exc:
        raise PrefectUnavailable(f"Prefect API not reachable: {exc}") from exc
    if resp.status_code == 404:
        raise PrefectNotFound(path)
    if resp.status_code >= 400:
        raise PrefectUnavailable(f"Prefect API returned {resp.status_code}: {resp.text[:200]}")
    return resp.json()


def api_url():
    try:
        return _connection()[0]
    except PrefectUnavailable:
        return None


def get_flow():
    return _request("GET", f"/flows/name/{FLOW_NAME}")


def get_deployment():
    return _request("GET", f"/deployments/name/{FLOW_NAME}/{DEPLOYMENT_NAME}")


def get_schedules(deployment_id):
    return _request("GET", f"/deployments/{deployment_id}/schedules")


def count_runs(flow_id, state_types):
    return _request("POST", "/flow_runs/count", {
        "flows": {"id": {"any_": [flow_id]}},
        "flow_runs": {"state": {"type": {"any_": state_types}}},
    })


def recent_runs(flow_id, limit=10):
    return _request("POST", "/flow_runs/filter", {
        "flows": {"id": {"any_": [flow_id]}},
        "flow_runs": {"state": {"type": {"not_any_": ["SCHEDULED"]}}},
        "sort": "START_TIME_DESC",
        "limit": limit,
    })


def next_scheduled_run(flow_id):
    now = datetime.now(timezone.utc).isoformat()
    runs = _request("POST", "/flow_runs/filter", {
        "flows": {"id": {"any_": [flow_id]}},
        "flow_runs": {"state": {"type": {"any_": ["SCHEDULED"]}},
                      "expected_start_time": {"after_": now}},
        "sort": "EXPECTED_START_TIME_ASC",
        "limit": 1,
    })
    return runs[0] if runs else None


def get_flow_run(run_id):
    return _request("GET", f"/flow_runs/{run_id}")


def task_runs(run_id):
    return _request("POST", "/task_runs/filter", {
        "flow_runs": {"id": {"any_": [run_id]}},
        "sort": "EXPECTED_START_TIME_ASC",
        "limit": 100,
    })


def run_logs(run_id, limit=200):
    return _request("POST", "/logs/filter", {
        "logs": {"flow_run_id": {"any_": [run_id]}},
        "sort": "TIMESTAMP_ASC",
        "limit": limit,
    })


def latest_artifacts():
    return _request("POST", "/artifacts/latest/filter", {
        "artifacts": {"key": {"like_": "telco-"}},
        "limit": 20,
    })


def trigger_run(deployment_id, tag="triggered-via-app-api"):
    return _request("POST", f"/deployments/{deployment_id}/create_flow_run", {"tags": [tag]})


def seconds_until(ts):
    if not ts:
        return None
    when = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    return max(0, round((when - datetime.now(timezone.utc)).total_seconds()))
