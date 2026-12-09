# Telco Customer Churn - Cloud Data Pipeline with Prefect

AIMLCZG549 - API-driven Cloud Native Solutions, Assignment 1
Group 107

| Name | ID |
|---|---|
| Aswathy H | 2025ab05203 |
| Srineveda R S | 2025ab05206 |
| Arthika G | 2025ab05180 |
| Rudresh R | 2025aa05787 |

The full write-up (business problem, screenshots, results, contributions) is in `Group107.docx`.
This file only explains how to set up and run the code.

---

## Folder structure

```
.
├── Group107.docx                  report
├── README.md
├── requirements.txt
├── data/
│   ├── raw/                       Telco-Customer-Churn.csv (Kaggle dataset)
│   └── processed/                 clean, normalised and encoded files written by the pipeline
├── pipeline/
│   ├── config.py                  paths, dataset URL, Prefect flow/deployment names
│   ├── ingestion.py               1.2  download + validation
│   ├── preprocessing.py           1.3  summary stats, missing values, imputation, dtypes, normalisation
│   ├── eda.py                     1.4  correlation, chi-square / Cramer's V, binning, encoding,
│   │                                   feature importance, charts
│   ├── flow.py                    1.5  Prefect flow - every step above is a task
│   └── deploy.py                  1.5  deployment with the 2 minute schedule
├── api_access/
│   ├── prefect_api_client.py      2    reads flow / deployment / runs / tasks / logs via REST API
│   ├── postman/                   Postman collection + environment for API testing
│   └── sample_responses/          JSON responses saved by the API client
├── outputs/
│   ├── figures/                   12 charts (univariate + bivariate)
│   ├── reports/                   CSV outputs of every pre-processing / EDA step
│   └── logs/                      pipeline.log and run_history.csv
├── docs/                          architecture diagram, 01_business_understanding_and_ingestion.md
└── screenshots/                   Prefect Cloud / Postman screenshots used in the report
```

---

## 1. Prerequisites

- Python 3.10 or newer (developed and tested on Python 3.14)
- A free Prefect Cloud account - https://app.prefect.cloud
- Postman (desktop or web) for the API testing part; Node.js if you want to run the collection with newman
- Docker Desktop (optional, for section 9)
- Internet access (the dataset is pulled from GitHub on every run, with a local fallback)

## 2. Setup

Windows (PowerShell):

```powershell
cd Sem3-API-Assignment-1
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

macOS / Linux:

```bash
cd Sem3-API-Assignment-1
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> If PowerShell blocks the activate script, run
> `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once and try again.

All commands below are run from the project root with the virtual environment active.

## 3. Connect to Prefect Cloud

1. Sign in to https://app.prefect.cloud and create a workspace (we used `group107`).
2. Create an API key: click your profile picture > **API keys** > **Create API key**. Copy it.
3. Log in from the terminal:

   ```bash
   prefect cloud login -k <YOUR_API_KEY>
   ```

   Pick the workspace when asked. Check it worked:

   ```bash
   prefect config view
   ```

   `PREFECT_API_URL` should look like
   `https://api.prefect.cloud/api/accounts/<account-id>/workspaces/<workspace-id>`.
   Note it down - it is also the `base_url` for Postman.

## 4. Run the pipeline once (manual run)

To run only the ingestion step (download, validation, dataset overview and data dictionary
written to `outputs/reports/`):

```bash
python -m pipeline.ingestion
```

Full pipeline:

```bash
python -m pipeline.flow
```

This runs ingestion, pre-processing, EDA and model training in one go (10-40 seconds depending on the machine) and:

- writes charts to `outputs/figures/`
- writes CSV results to `outputs/reports/`
- writes cleaned / normalised / encoded data to `data/processed/`
- trains Logistic Regression and Random Forest, saves the better one to `models/churn_model.joblib`
  and the comparison to `outputs/reports/model_comparison.json`
- appends to `outputs/logs/pipeline.log` and `outputs/logs/run_history.csv`
- shows the run, its 16 tasks, logs and 5 artifacts in Prefect Cloud (**Runs** page)

## 5. Schedule it every 2 minutes (DataOps)

```bash
python -m pipeline.deploy
```

This creates the deployment `telco-churn-data-pipeline/telco-churn-every-2-min` in Prefect Cloud
with the cron schedule `*/2 * * * *` and keeps polling for scheduled runs. **Leave this terminal open**;
a new run starts every 2 minutes. Press `Ctrl+C` to stop (the schedule is paused on exit).

Where to look in Prefect Cloud:

| What | Where |
|---|---|
| Run history (every 2 min) | Dashboard, **Runs** |
| Deployment and schedule | **Deployments** > `telco-churn-every-2-min` |
| Task graph of a run | open any run > graph / task runs |
| Logs of a run | open any run > **Logs** tab |
| Summary tables published by the pipeline | **Artifacts** (`telco-pipeline-run-summary`, `telco-summary-statistics`, `telco-missing-values`, `telco-feature-importance`, `telco-model-comparison`) |

To start an extra run manually while the deployment is being served:

```bash
prefect deployment run "telco-churn-data-pipeline/telco-churn-every-2-min"
```

## 6. REST API and dashboard (FastAPI)

In another terminal (venv active, same Prefect profile):

```bash
uvicorn app.main:app --port 8000
```

- Dashboard: http://127.0.0.1:8000 - pipeline status, next run countdown, run history, task activity,
  run log, application details, EDA charts, model comparison and a churn risk estimator
- Swagger UI: http://127.0.0.1:8000/docs - try every endpoint from the browser

| Endpoint | Method | What it returns |
|---|---|---|
| `/health` | GET | liveness, model and Prefect availability |
| `/api/app/info` | GET | flow, deployment and schedule (from Prefect) |
| `/api/pipeline/status` | GET | latest run, run counts, success rate, next scheduled run |
| `/api/pipeline/history?limit=10` | GET | recent runs |
| `/api/pipeline/runs/{id}` / `/tasks` / `/logs` | GET | one run, its task runs, its logs (404 if unknown) |
| `/api/pipeline/artifacts` | GET | artifacts published by the pipeline |
| `/api/pipeline/run` | POST | starts an extra run now (202 Accepted) |
| `/api/dataset/summary`, `/api/dataset/sample?n=5` | GET | dataset facts, first rows |
| `/api/eda` | GET | correlations, Cramer's V, churn by bins, top features, chart URLs |
| `/api/model/metrics` | GET | model comparison |
| `/api/predict` | POST | churn probability for one customer (422 on invalid input) |

The API reads Prefect details from the Prefect REST API (so the deployment must exist) and data / model
results from the files written by the pipeline. The model is reloaded automatically after every run.

## 7. API access - Python client

Open a **second terminal** (activate the venv again) while the deployment is running and at least one run has completed:

```bash
python -m api_access.prefect_api_client
```

It uses the URL and key saved by `prefect cloud login` and prints:

- flow details, deployment details, schedule, run counts by state, recent flow runs,
  task runs and log count of the latest run, and the artifacts
- a PASS/FAIL table of the expected vs actual HTTP status codes (200, 404, 422, 401)

To also create a new flow run through the API (expects `201 Created`):

```bash
python -m api_access.prefect_api_client --trigger
```

Every response is saved as JSON in `api_access/sample_responses/`, and the status code
checks go to `api_access/sample_responses/api_test_summary.csv`.

## 8. API testing with Postman

1. In Postman, **Import** both files from `api_access/postman/`:
   - `Group107_Prefect_API.postman_collection.json`
   - `Group107_Prefect_Cloud.postman_environment.json`
2. Select the environment **Group107 - Prefect Cloud** and fill in:
   - `base_url` - the `PREFECT_API_URL` value from step 3
   - `api_key` - your Prefect Cloud API key
   - `app_url` - `http://127.0.0.1:8000` (the FastAPI app from section 6)
3. The collection has two folders: **A - Prefect REST API** (14 requests) and
   **B - Application REST API** (12 requests). Run them in order, or use **Run collection**.
   A01, A03, A05 and B04 save `flow_id`, `deployment_id`, `flow_run_id` and `app_run_id`
   into the environment, so the later requests work without copying IDs by hand.
4. Each request has tests that check the status code (and a couple of fields in the body);
   results are in the **Test Results** tab.

Command-line run with an HTML report (Node.js needed):

```bash
npx -p newman -p newman-reporter-htmlextra newman run api_access/postman/Group107_Prefect_API.postman_collection.json -e api_access/postman/Group107_Prefect_Cloud.postman_environment.json --env-var "base_url=<PREFECT_API_URL>" --env-var "api_key=<API_KEY>" -r cli,htmlextra --reporter-htmlextra-export api_access/test_reports/newman_report.html
```

Folder A:

| # | Request | Expected |
|---|---|---|
| 01 | GET `/flows/name/{flow_name}` | 200 |
| 02 | POST `/flows/filter` | 200 |
| 03 | GET `/deployments/name/{flow_name}/{deployment_name}` | 200 |
| 04 | GET `/deployments/{id}/schedules` | 200 |
| 05 | POST `/flow_runs/filter` | 200 |
| 06 | POST `/flow_runs/count` | 200 |
| 07 | GET `/flow_runs/{id}` | 200 |
| 08 | POST `/task_runs/filter` | 200 |
| 09 | POST `/logs/filter` | 200 |
| 10 | POST `/artifacts/latest/filter` | 200 |
| 11 | POST `/deployments/{id}/create_flow_run` | 201 |
| 12 | GET `/flows/<all-zero uuid>` | 404 |
| 13 | POST `/flow_runs/filter` with a bad body | 422 |
| 14 | GET with an invalid API key | 401 (Prefect Cloud only - skipped against a local server) |

Folder B: health 200, app info 200, status 200, history 200, task runs 200 (16 tasks), dataset 200,
EDA 200, model metrics 200, predict 200, predict with bad input 422, run now 202, unknown run 404.

## 9. Docker

Build and run the API / dashboard in a container:

```bash
docker build -t group107/telco-churn:1.0 .
docker run -d -p 8000:8000 -e PREFECT_API_URL=<PREFECT_API_URL> -e PREFECT_API_KEY=<API_KEY> group107/telco-churn:1.0
```

Or run the scheduled pipeline and the API together - create a `.env` file next to
`docker-compose.yml` (it is git-ignored):

```
PREFECT_API_URL=https://api.prefect.cloud/api/accounts/<account-id>/workspaces/<workspace-id>
PREFECT_API_KEY=<API_KEY>
```

then

```bash
docker compose up --build
```

## 10. Dataset

Telco Customer Churn (IBM sample data) - 7,043 customers, 21 columns.
Kaggle: https://www.kaggle.com/datasets/blastchar/telco-customer-churn

The pipeline downloads the same file from IBM's public GitHub copy
(`pipeline/config.py, DATA_URL`) so no Kaggle login is needed for scheduled runs.
If the download fails it falls back to `data/raw/Telco-Customer-Churn.csv`.

## 11. Troubleshooting

| Problem | Fix |
|---|---|
| `Flow not found` from the API client | Run `python -m pipeline.flow` or the deployment at least once first. |
| Runs stay in *Scheduled* / *Late* | The `python -m pipeline.deploy` terminal was closed - start it again. |
| Terminal shows `scheduled runs skipped (at capacity)` | Normal. The deployment runs one flow at a time (`limit=1`), so a run that is due while another is still going waits for it to finish. |
| `401 Unauthorized` everywhere | API key expired or wrong workspace - repeat `prefect cloud login`. |
| `ModuleNotFoundError: pipeline` | Run commands from the project root, not from inside `pipeline/`. |
| API returns 503 | The pipeline has not run yet (no outputs / model) or Prefect is not reachable - check `prefect config view`. |
| Dashboard shows OFFLINE | The deployment does not exist in the Prefect workspace the API points to - start `python -m pipeline.deploy`. |
| Docker container cannot reach a local Prefect server | Use `PREFECT_API_URL=http://host.docker.internal:4200/api`. |
| Want to run without Prefect Cloud | `prefect server start` in one terminal, then `prefect config set PREFECT_API_URL=http://127.0.0.1:4200/api` and run the same commands (local UI at http://127.0.0.1:4200). |
