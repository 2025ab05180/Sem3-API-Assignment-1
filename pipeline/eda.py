"""Step 1.4 - Exploratory data analysis.

Correlations, categorical associations, binning, encoding, feature
importance and the charts used in the report.
"""

import os

import matplotlib

matplotlib.use("Agg")  # no display when the scheduler runs this

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import chi2_contingency
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split

from pipeline.fileutils import replace_with_retry
from pipeline.config import FIGURE_DIR, ID_COL, NUMERIC_COLS, RANDOM_STATE, TARGET

sns.set_theme(style="whitegrid", palette="Set2")
CHURN_COLORS = {"No": "#4C9F70", "Yes": "#D1495B"}


def add_target_flag(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["churn_flag"] = (out[TARGET] == "Yes").astype(int)
    return out


def categorical_columns(df: pd.DataFrame):
    cols = [c for c in df.select_dtypes(exclude="number").columns if c not in (ID_COL, TARGET)]
    # SeniorCitizen is stored as 0/1 but it is really a category
    if "SeniorCitizen" in df.columns:
        cols.append("SeniorCitizen")
    return cols


# ---------------------------------------------------------------- correlation
def numeric_correlation(df: pd.DataFrame):
    d = add_target_flag(df)
    cols = NUMERIC_COLS + ["SeniorCitizen", "churn_flag"]
    pearson = d[cols].corr(method="pearson").round(3)
    spearman = d[cols].corr(method="spearman").round(3)
    return pearson, spearman


def cramers_v(x: pd.Series, y: pd.Series) -> float:
    table = pd.crosstab(x, y)
    chi2 = chi2_contingency(table, correction=False)[0]
    n = table.to_numpy().sum()
    r, k = table.shape
    return float(np.sqrt(chi2 / (n * (min(r, k) - 1))))


def categorical_association(df: pd.DataFrame) -> pd.DataFrame:
    """Chi-square test + Cramer's V of every categorical column vs Churn."""
    rows = []
    for col in categorical_columns(df):
        table = pd.crosstab(df[col], df[TARGET])
        chi2, p, dof, _ = chi2_contingency(table)
        rows.append({
            "feature": col,
            "chi2": round(chi2, 2),
            "p_value": float(f"{p:.3g}"),
            "dof": dof,
            "cramers_v": round(cramers_v(df[col], df[TARGET]), 3),
        })
    res = pd.DataFrame(rows).sort_values("cramers_v", ascending=False)
    res["significant_5pct"] = res["p_value"] < 0.05
    return res.reset_index(drop=True)


# -------------------------------------------------------------------- binning
TENURE_BINS = [0, 12, 24, 48, 72]
TENURE_LABELS = ["0-12 m", "13-24 m", "25-48 m", "49-72 m"]


def bin_features(df: pd.DataFrame):
    out = df.copy()
    out["tenure_group"] = pd.cut(out["tenure"], bins=TENURE_BINS,
                                 labels=TENURE_LABELS, include_lowest=True)
    out["monthly_charge_band"] = pd.qcut(out["MonthlyCharges"], q=4,
                                         labels=["Low", "Medium", "High", "Very High"])

    flag = (out[TARGET] == "Yes").astype(int)
    tenure_rate = (flag.groupby(out["tenure_group"], observed=False)
                   .agg(customers="count", churned="sum"))
    tenure_rate["churn_rate_pct"] = (tenure_rate["churned"] / tenure_rate["customers"] * 100).round(2)

    charge_rate = (flag.groupby(out["monthly_charge_band"], observed=False)
                   .agg(customers="count", churned="sum"))
    charge_rate["churn_rate_pct"] = (charge_rate["churned"] / charge_rate["customers"] * 100).round(2)
    return out, tenure_rate, charge_rate


# ------------------------------------------------------------------- encoding
def encode_features(df: pd.DataFrame):
    """Label-encode the two-level columns, one-hot encode the rest."""
    out = df.drop(columns=[ID_COL], errors="ignore").copy()
    out[TARGET] = (out[TARGET] == "Yes").astype(int)

    cat_cols = [c for c in out.select_dtypes(exclude="number").columns if c != TARGET]
    binary_cols = [c for c in cat_cols if out[c].nunique() == 2]
    multi_cols = [c for c in cat_cols if c not in binary_cols]

    label_maps = {}
    for col in binary_cols:
        levels = sorted(out[col].dropna().unique())
        # keep "No" -> 0 / "Yes" -> 1 where it applies, alphabetical otherwise
        if set(levels) == {"No", "Yes"}:
            levels = ["No", "Yes"]
        mapping = {lvl: i for i, lvl in enumerate(levels)}
        out[col] = out[col].map(mapping).astype(int)
        label_maps[col] = mapping

    out = pd.get_dummies(out, columns=multi_cols, dtype=int)
    summary = {
        "label_encoded": binary_cols,
        "one_hot_encoded": multi_cols,
        "label_maps": label_maps,
        "columns_after_encoding": int(out.shape[1]),
    }
    return out, summary


# --------------------------------------------------------- feature importance
def feature_importance(encoded: pd.DataFrame, top_n: int = 15):
    X = encoded.drop(columns=[TARGET])
    y = encoded[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)

    model = RandomForestClassifier(n_estimators=200, max_depth=8, min_samples_leaf=5,
                                   class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]
    metrics = {
        "model": "RandomForestClassifier",
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "accuracy": round(float(accuracy_score(y_test, pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, proba)), 4),
    }

    mi = mutual_info_classif(X, y, random_state=RANDOM_STATE)
    imp = pd.DataFrame({
        "feature": X.columns,
        "rf_importance": model.feature_importances_.round(4),
        "mutual_info": mi.round(4),
    }).sort_values("rf_importance", ascending=False).reset_index(drop=True)
    return imp.head(top_n), imp, metrics


# ------------------------------------------------------------------ charts
def _save(fig, name):
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURE_DIR / name
    # write to a temp file first so a run that is stopped half way (or two runs
    # at the same time) can never leave a broken image behind
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp")
    fig.tight_layout()
    fig.savefig(tmp, dpi=110, format="png")
    plt.close(fig)
    replace_with_retry(tmp, path)
    return path


def plot_numeric_distributions(df):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, col in zip(axes, NUMERIC_COLS):
        sns.histplot(df[col], kde=True, bins=30, ax=ax, color="#3B75AF")
        ax.set_title(f"Distribution of {col}")
    return _save(fig, "01_univariate_numeric_hist.png")


def plot_numeric_boxplots(df):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, col in zip(axes, NUMERIC_COLS):
        sns.boxplot(y=df[col], ax=ax, color="#9DC3E6")
        ax.set_title(f"Box plot of {col}")
    return _save(fig, "02_univariate_numeric_box.png")


def plot_target_distribution(df):
    fig, ax = plt.subplots(figsize=(6, 4))
    counts = df[TARGET].value_counts()
    bars = ax.bar(counts.index, counts.values, color=[CHURN_COLORS[k] for k in counts.index])
    for b, v in zip(bars, counts.values):
        ax.text(b.get_x() + b.get_width() / 2, v + 60, f"{v} ({v / counts.sum():.1%})", ha="center")
    ax.set_title("Churn distribution (target variable)")
    ax.set_ylabel("Customers")
    ax.set_ylim(0, counts.max() * 1.15)
    return _save(fig, "03_univariate_churn_distribution.png")


def plot_categorical_counts(df):
    cols = ["Contract", "InternetService", "PaymentMethod", "gender", "PaperlessBilling", "TechSupport"]
    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    for ax, col in zip(axes.ravel(), cols):
        order = df[col].value_counts().index
        sns.countplot(data=df, x=col, order=order, ax=ax, hue=col, legend=False)
        ax.set_title(f"Count of {col}")
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=20)
    return _save(fig, "04_univariate_categorical_counts.png")


def plot_correlation_heatmap(pearson):
    fig, ax = plt.subplots(figsize=(7, 5.5))
    sns.heatmap(pearson, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, ax=ax)
    ax.set_title("Pearson correlation - numeric features vs churn")
    return _save(fig, "05_bivariate_correlation_heatmap.png")


def plot_churn_by_category(df, col, filename):
    rate = pd.crosstab(df[col], df[TARGET], normalize="index") * 100
    fig, ax = plt.subplots(figsize=(8, 4.5))
    rate.plot(kind="bar", stacked=True, ax=ax, color=[CHURN_COLORS["No"], CHURN_COLORS["Yes"]])
    for i, v in enumerate(rate["Yes"]):
        if v >= 8:
            ax.text(i, 100 - v / 2, f"{v:.1f}%", ha="center", color="white", fontweight="bold")
        else:
            ax.text(i, 101.5, f"{v:.1f}%", ha="center", color="#D1495B", fontweight="bold")
    ax.set_ylim(0, 110)
    ax.set_ylabel("% of customers")
    ax.set_xlabel("")
    ax.set_title(f"Churn split by {col}")
    ax.tick_params(axis="x", rotation=0)
    ax.legend(title="Churn", bbox_to_anchor=(1.01, 1), loc="upper left")
    return _save(fig, filename)


def plot_tenure_group_churn(tenure_rate):
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.barplot(x=tenure_rate.index.astype(str), y=tenure_rate["churn_rate_pct"], ax=ax, color="#D1495B")
    for i, v in enumerate(tenure_rate["churn_rate_pct"]):
        ax.text(i, v + 0.8, f"{v:.1f}%", ha="center")
    ax.set_xlabel("Tenure group (binned)")
    ax.set_ylabel("Churn rate %")
    ax.set_title("Churn rate by tenure group")
    return _save(fig, "08_bivariate_churn_by_tenure_group.png")


def plot_monthly_charges_vs_churn(df):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    sns.boxplot(data=df, x=TARGET, y="MonthlyCharges", hue=TARGET, palette=CHURN_COLORS, ax=axes[0], legend=False)
    axes[0].set_title("Monthly charges by churn")
    sns.kdeplot(data=df, x="tenure", hue=TARGET, palette=CHURN_COLORS, fill=True, common_norm=False, ax=axes[1])
    axes[1].set_title("Tenure density by churn")
    return _save(fig, "09_bivariate_charges_tenure_vs_churn.png")


def plot_tenure_vs_total(df):
    fig, ax = plt.subplots(figsize=(7.5, 5))
    sns.scatterplot(data=df, x="tenure", y="TotalCharges", hue=TARGET, palette=CHURN_COLORS,
                    alpha=0.5, s=14, ax=ax)
    ax.set_title("Tenure vs TotalCharges")
    return _save(fig, "10_bivariate_tenure_vs_totalcharges.png")


def plot_cramers_v(assoc):
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.barplot(data=assoc, y="feature", x="cramers_v", ax=ax, color="#3B75AF")
    ax.set_title("Cramer's V - association of categorical features with churn")
    ax.set_xlabel("Cramer's V")
    ax.set_ylabel("")
    return _save(fig, "11_categorical_association_cramers_v.png")


def plot_feature_importance(top_imp):
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.barplot(data=top_imp, y="feature", x="rf_importance", ax=ax, color="#4C9F70")
    ax.set_title("Top 15 features - Random Forest importance")
    ax.set_xlabel("Importance")
    ax.set_ylabel("")
    return _save(fig, "12_feature_importance.png")


def create_all_charts(df, pearson, tenure_rate, assoc, top_imp):
    return [
        plot_numeric_distributions(df),
        plot_numeric_boxplots(df),
        plot_target_distribution(df),
        plot_categorical_counts(df),
        plot_correlation_heatmap(pearson),
        plot_churn_by_category(df, "Contract", "06_bivariate_churn_by_contract.png"),
        plot_churn_by_category(df, "InternetService", "07_bivariate_churn_by_internet_service.png"),
        plot_tenure_group_churn(tenure_rate),
        plot_monthly_charges_vs_churn(df),
        plot_tenure_vs_total(df),
        plot_cramers_v(assoc),
        plot_feature_importance(top_imp),
    ]
