"""Churn model training, comparison and prediction.

Two classifiers are trained on the cleaned data:
  - Logistic Regression  (baseline)
  - Random Forest        (non-linear model)

Encoding and scaling live inside a scikit-learn Pipeline, so they are fitted on
the training split only and the saved model can take raw customer fields
straight from the API.
"""

import json
import os
from datetime import datetime

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import OneHotEncoder, StandardScaler  # noqa: E402

from pipeline.fileutils import replace_with_retry  # noqa: E402
from pipeline.config import (  # noqa: E402
    FIGURE_DIR, MODEL_DIR, MODEL_FILE, NUMERIC_COLS, RANDOM_STATE, REPORT_DIR, TARGET,
)

CATEGORICAL_COLS = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines", "InternetService",
    "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
    "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
]
FLAG_COLS = ["SeniorCitizen"]
FEATURES = NUMERIC_COLS + FLAG_COLS + CATEGORICAL_COLS


def _preprocessor():
    return ColumnTransformer([
        ("num", StandardScaler(), NUMERIC_COLS),
        ("flag", "passthrough", FLAG_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLS),
    ])


def candidate_models():
    return {
        "LogisticRegression": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "RandomForestClassifier": RandomForestClassifier(
            n_estimators=200, max_depth=10, min_samples_leaf=5, class_weight="balanced",
            random_state=RANDOM_STATE, n_jobs=-1),
    }


def split(df: pd.DataFrame):
    X = df[FEATURES]
    y = (df[TARGET] == "Yes").astype(int)
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)


def _metrics(y_true, y_pred, y_prob):
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred)), 4),
        "recall": round(float(recall_score(y_true, y_pred)), 4),
        "f1": round(float(f1_score(y_true, y_pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
    }


def train_and_compare(df: pd.DataFrame):
    """Train both models, evaluate on the 20% hold-out set and pick the one
    with the higher ROC-AUC. Returns (comparison dict, fitted pipelines, test data)."""
    X_train, X_test, y_train, y_test = split(df)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    results, fitted = {}, {}
    for name, estimator in candidate_models().items():
        pipe = Pipeline([("prep", _preprocessor()), ("clf", estimator)])
        cv_auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=1)
        pipe.fit(X_train, y_train)
        prob = pipe.predict_proba(X_test)[:, 1]
        pred = (prob >= 0.5).astype(int)
        res = _metrics(y_test, pred, prob)
        res["cv_roc_auc_mean"] = round(float(cv_auc.mean()), 4)
        res["cv_roc_auc_std"] = round(float(cv_auc.std()), 4)
        res["confusion_matrix"] = confusion_matrix(y_test, pred).tolist()
        results[name] = res
        fitted[name] = pipe

    best = max(results, key=lambda n: (results[n]["roc_auc"], results[n]["f1"]))
    comparison = {
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "target": TARGET,
        "features": FEATURES,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "test_churn_rate_pct": round(float(y_test.mean() * 100), 2),
        "selection_rule": "highest ROC-AUC on the hold-out test set",
        "selected_model": best,
        "models": results,
    }
    return comparison, fitted, (X_test, y_test)


def save_model(pipe, comparison):
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model": pipe,
        "model_name": comparison["selected_model"],
        "features": FEATURES,
        "threshold": 0.5,
        "trained_at": comparison["trained_at"],
        "metrics": comparison["models"][comparison["selected_model"]],
    }
    tmp = MODEL_FILE.with_name(f".{MODEL_FILE.name}.{os.getpid()}.tmp")
    joblib.dump(bundle, tmp)
    replace_with_retry(tmp, MODEL_FILE)

    tmp_json = REPORT_DIR / f".model_comparison.{os.getpid()}.tmp"
    tmp_json.write_text(json.dumps(comparison, indent=2))
    replace_with_retry(tmp_json, REPORT_DIR / "model_comparison.json")
    return MODEL_FILE


def _save_fig(fig, name):
    path = FIGURE_DIR / name
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp")
    fig.tight_layout()
    fig.savefig(tmp, dpi=110, format="png")
    plt.close(fig)
    replace_with_retry(tmp, path)
    return path


def plot_model_charts(fitted, comparison, test_data):
    X_test, y_test = test_data
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6.5, 5))
    for name, pipe in fitted.items():
        prob = pipe.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, prob)
        ax.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {comparison['models'][name]['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], ls="--", color="grey", lw=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves on the test set")
    ax.legend(loc="lower right")
    roc_path = _save_fig(fig, "13_model_roc_curves.png")

    best = comparison["selected_model"]
    cm = np.array(comparison["models"][best]["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(5, 4.2))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                xticklabels=["Stay", "Churn"], yticklabels=["Stay", "Churn"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion matrix - {best}")
    cm_path = _save_fig(fig, "14_model_confusion_matrix.png")
    return [roc_path, cm_path]


def load_model(path=MODEL_FILE):
    return joblib.load(path)


def predict_one(bundle, record: dict) -> dict:
    row = pd.DataFrame([{k: record[k] for k in bundle["features"]}])
    prob = float(bundle["model"].predict_proba(row)[:, 1][0])
    if prob >= 0.7:
        risk = "High"
    elif prob >= 0.4:
        risk = "Medium"
    else:
        risk = "Low"
    return {
        "churn_probability": round(prob, 4),
        "will_churn": prob >= bundle["threshold"],
        "risk_level": risk,
        "model_used": bundle["model_name"],
        "model_trained_at": bundle["trained_at"],
    }
