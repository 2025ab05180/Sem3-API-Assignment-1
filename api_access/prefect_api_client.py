"""Sub-objective 2 - read application details through Prefect's REST API.

Uses the API URL / key of the active Prefect profile (set by
`prefect cloud login`). They can also be passed as environment variables
PREFECT_API_URL and PREFECT_API_KEY.

    python -m api_access.prefect_api_client            # read-only calls
    python -m api_access.prefect_api_client --trigger  # also starts an ad-hoc run (201)

Every response is saved under api_access/sample_responses and a pass/fail
table of the HTTP status codes is printed at the end.
"""

import argparse
import csv
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline.config import DEPLOYMENT_NAME, FLOW_NAME  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "sample_responses"
DUMMY_ID = "00000000-0000-0000-0000-000000000000"


def get_connection():
    url = os.getenv("PREFECT_API_URL")
    key = os.getenv("PREFECT_API_KEY")
    if not url:
        from prefect.settings import PREFECT_API_KEY, PREFECT_API_URL
        url = PREFECT_API_URL.value()
        profile_key = PREFECT_API_KEY.value()
        if not key and profile_key:
            # plain str in recent Prefect versions, SecretStr in older ones
            key = getattr(profile_key, "get_secret_value", lambda: profile_key)()
    if not url:
        sys.exit("No API URL found. Run `prefect cloud login` first or set PREFECT_API_URL.")
    return url.rstrip("/"), key


class PrefectAPI:
    def __init__(self, base_url, api_key):
        self.base_url = base_url
        self.session = requests.Session()
        self.session.headers.update({"Content-Type": "application/json"})
        if api_key:
            self.session.headers["Authorization"] = f"Bearer {api_key}"
        self.results = []
        OUT_DIR.mkdir(exist_ok=True)

    def call(self, name, method, path, body=None, expected=200, headers=None):
        url = f"{self.base_url}{path}"
        start = time.perf_counter()
        resp = self.session.request(method, url, json=body, headers=headers, timeout=30)
        ms = round((time.perf_counter() - start) * 1000)
        try:
            data = resp.json()
        except ValueError:
            data = resp.text

        ok = resp.status_code == expected
        self.results.append({"test": name, "method": method, "endpoint": path,
                             "expected": expected, "actual": resp.status_code,
                             "time_ms": ms, "result": "PASS" if ok else "FAIL"})
        with open(OUT_DIR / f"{name}.json", "w", encoding="utf-8") as fh:
            json.dump({"request": {"method": method, "endpoint": path, "body": body},
                       "status_code": resp.status_code, "elapsed_ms": ms, "response": data},
                      fh, indent=2, default=str)
        print(f"  {method:<6} {path:<60} -> {resp.status_code} ({ms} ms)")
        return resp.status_code, data


def fmt_time(ts):
    if not ts:
        return "-"
    return datetime.fromisoformat(ts.replace("Z", "+00:00")).astimezone().strftime("%d-%b-%Y %H:%M:%S")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trigger", action="store_true", help="create an ad-hoc flow run (POST, 201)")
    args = parser.parse_args()

    base_url, key = get_connection()
    api = PrefectAPI(base_url, key)
    print(f"Prefect API: {base_url}\n")

    # 1. flow
    _, flow = api.call("01_flow_by_name", "GET", f"/flows/name/{FLOW_NAME}")
    if not isinstance(flow, dict) or "id" not in flow:
        sys.exit("Flow not found - run the pipeline / deployment at least once first.")
    flow_id = flow["id"]

    api.call("02_list_flows", "POST", "/flows/filter", {"limit": 10, "sort": "CREATED_DESC"})

    # 2. deployment + schedule
    _, dep = api.call("03_deployment_by_name", "GET", f"/deployments/name/{FLOW_NAME}/{DEPLOYMENT_NAME}")
    dep_id = dep.get("id") if isinstance(dep, dict) else None
    schedules = []
    if dep_id:
        _, schedules = api.call("04_deployment_schedules", "GET", f"/deployments/{dep_id}/schedules")

    # 3. flow runs
    run_filter = {"flows": {"id": {"any_": [flow_id]}}}
    # Prefect creates future runs in advance, so skip the ones still waiting to start
    _, runs = api.call("05_recent_flow_runs", "POST", "/flow_runs/filter",
                       {**run_filter, "flow_runs": {"state": {"type": {"not_any_": ["SCHEDULED"]}}},
                        "sort": "START_TIME_DESC", "limit": 10})
    counts = {}
    for state in ["COMPLETED", "FAILED", "SCHEDULED", "RUNNING"]:
        body = {"flows": run_filter["flows"], "flow_runs": {"state": {"type": {"any_": [state]}}}}
        _, counts[state] = api.call(f"06_count_runs_{state.lower()}", "POST", "/flow_runs/count", body)

    # 4. task runs + logs of the latest finished run
    last_done = next((r for r in runs if r["state_type"] == "COMPLETED"), None) if isinstance(runs, list) else None
    tasks, logs = [], []
    if last_done:
        api.call("07_flow_run_details", "GET", f"/flow_runs/{last_done['id']}")
        _, tasks = api.call("08_task_runs_of_latest_run", "POST", "/task_runs/filter",
                            {"flow_runs": {"id": {"any_": [last_done["id"]]}}, "sort": "EXPECTED_START_TIME_ASC",
                             "limit": 50})
        _, logs = api.call("09_logs_of_latest_run", "POST", "/logs/filter",
                           {"logs": {"flow_run_id": {"any_": [last_done["id"]]}}, "sort": "TIMESTAMP_ASC",
                            "limit": 200})

    # 5. artifacts published by the pipeline
    _, artifacts = api.call("10_latest_artifacts", "POST", "/artifacts/latest/filter",
                            {"artifacts": {"key": {"like_": "telco-"}}, "limit": 10})

    # 6. optional ad-hoc run
    if args.trigger and dep_id:
        api.call("11_trigger_flow_run", "POST", f"/deployments/{dep_id}/create_flow_run",
                 {"tags": ["triggered-via-api"]}, expected=201)

    # 7. negative tests - the API should reject these
    api.call("12_unknown_flow_404", "GET", f"/flows/{DUMMY_ID}", expected=404)
    api.call("13_bad_request_body_422", "POST", "/flow_runs/filter", {"limit": "ten"}, expected=422)
    if "api.prefect.cloud" in base_url:
        api.call("14_invalid_api_key_401", "GET", f"/flows/name/{FLOW_NAME}", expected=401,
                 headers={"Authorization": "Bearer pnu_invalid_key_for_testing"})

    # ---------------------------------------------------------- report
    line = "-" * 78
    print(f"\n{line}\nAPPLICATION DETAILS (retrieved via Prefect REST API)\n{line}")
    print(f"[1] Flow        : {flow['name']}  (id {flow_id})")
    print(f"                  created {fmt_time(flow.get('created'))}")
    if isinstance(dep, dict) and dep_id:
        print(f"[2] Deployment  : {dep['name']}  version {dep.get('version')}  status {dep.get('status')}")
        print(f"                  entrypoint {dep.get('entrypoint')}  paused={dep.get('paused')}")
        print(f"                  tags {dep.get('tags')}")
        for s in schedules if isinstance(schedules, list) else []:
            sch = s.get("schedule", {})
            print(f"[3] Schedule    : cron '{sch.get('cron')}' ({sch.get('timezone') or 'UTC'})  active={s.get('active')}")
    print("[4] Run counts  : " + ", ".join(f"{k.title()}={v}" for k, v in counts.items()))
    print("[5] Recent flow runs:")
    for r in runs[:8] if isinstance(runs, list) else []:
        print(f"      {r['name']:<24} {r['state_name']:<10} start {fmt_time(r.get('start_time')):<22}"
              f" runtime {r.get('total_run_time', 0):.1f}s")
    if last_done:
        print(f"[6] Tasks in latest completed run ({last_done['name']}):")
        for t in tasks:
            print(f"      {t['name']:<36} {t['state_name']:<10} {t.get('total_run_time', 0):.2f}s")
        print(f"[7] Log lines captured for that run: {len(logs)}")
    if isinstance(artifacts, list):
        print("[8] Artifacts on the dashboard: " + ", ".join(a["key"] for a in artifacts))

    print(f"\n{line}\nHTTP STATUS CODE CHECKS\n{line}")
    for r in api.results:
        print(f"  {r['result']:<5} {r['method']:<5} {r['endpoint'][:52]:<52} expected {r['expected']} got {r['actual']}")
    passed = sum(r["result"] == "PASS" for r in api.results)
    print(f"\n{passed}/{len(api.results)} checks passed. Responses saved in {OUT_DIR}")

    with open(OUT_DIR / "api_test_summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=api.results[0].keys())
        w.writeheader()
        w.writerows(api.results)


if __name__ == "__main__":
    main()
