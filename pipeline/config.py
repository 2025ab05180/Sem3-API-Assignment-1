"""Paths and constants shared by the pipeline modules."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

KAGGLE_URL = "https://www.kaggle.com/datasets/blastchar/telco-customer-churn"
# The same CSV is published by IBM on GitHub, which lets the pipeline pull it
# without Kaggle credentials on every scheduled run.
DATA_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)

RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
RAW_FILE = RAW_DIR / "Telco-Customer-Churn.csv"

OUTPUT_DIR = BASE_DIR / "outputs"
FIGURE_DIR = OUTPUT_DIR / "figures"
REPORT_DIR = OUTPUT_DIR / "reports"
LOG_DIR = OUTPUT_DIR / "logs"
LOG_FILE = LOG_DIR / "pipeline.log"
RUN_HISTORY_FILE = LOG_DIR / "run_history.csv"

MODEL_DIR = BASE_DIR / "models"
MODEL_FILE = MODEL_DIR / "churn_model.joblib"

ID_COL = "customerID"
TARGET = "Churn"
NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]

EXPECTED_COLUMNS = [
    "customerID", "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
    "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
    "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
    "MonthlyCharges", "TotalCharges", "Churn",
]
MIN_ROWS = 1000

FEATURE_DESCRIPTIONS = {
    "customerID": "Unique customer identifier",
    "gender": "Customer gender (Male / Female)",
    "SeniorCitizen": "1 if the customer is 65 or older, else 0",
    "Partner": "Whether the customer has a partner",
    "Dependents": "Whether the customer has dependents",
    "tenure": "Number of months the customer has stayed with the company",
    "PhoneService": "Whether the customer has phone service",
    "MultipleLines": "Whether the customer has multiple lines (Yes / No / No phone service)",
    "InternetService": "Internet provider type (DSL / Fiber optic / No)",
    "OnlineSecurity": "Online security add-on (Yes / No / No internet service)",
    "OnlineBackup": "Online backup add-on (Yes / No / No internet service)",
    "DeviceProtection": "Device protection add-on (Yes / No / No internet service)",
    "TechSupport": "Tech support add-on (Yes / No / No internet service)",
    "StreamingTV": "Streaming TV service (Yes / No / No internet service)",
    "StreamingMovies": "Streaming movies service (Yes / No / No internet service)",
    "Contract": "Contract term (Month-to-month / One year / Two year)",
    "PaperlessBilling": "Whether the customer uses paperless billing",
    "PaymentMethod": "Payment method (electronic check, mailed check, bank transfer, credit card)",
    "MonthlyCharges": "Amount charged to the customer each month (USD)",
    "TotalCharges": "Total amount charged over the tenure (USD); stored as text in the raw file",
    "Churn": "Target - whether the customer left within the last month (Yes / No)",
}

RANDOM_STATE = 42

# Prefect names - also used by the API client to look the objects up
FLOW_NAME = "telco-churn-data-pipeline"
DEPLOYMENT_NAME = "telco-churn-every-2-min"
SCHEDULE_CRON = "*/2 * * * *"


def ensure_dirs() -> None:
    for d in (RAW_DIR, PROCESSED_DIR, FIGURE_DIR, REPORT_DIR, LOG_DIR, MODEL_DIR):
        d.mkdir(parents=True, exist_ok=True)
