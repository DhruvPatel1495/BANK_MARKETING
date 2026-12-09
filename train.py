"""Train and evaluate bank marketing term-deposit subscription classifiers.

Workflow:
1. Load the 4,119-row bank-additional.csv subset and run EDA (Task 1).
2. Exclude `duration` (post-call leakage) and split 80/20 stratified (Task 2).
3. Run 5-fold StratifiedKFold cross-validation with leakage-safe Pipelines (Task 3).
4. Evaluate the selected model on the held-out 20% test set + threshold/error analysis (Task 4).
5. Save the fitted Pipeline to model.joblib and metrics/figures to disk (Task 5).
"""

import json
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Binarizer, OneHotEncoder, StandardScaler

RANDOM_STATE = 42
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "bank-additional.csv"
FIGURES_DIR = BASE_DIR / "figures"
MODEL_PATH = BASE_DIR / "model.joblib"
METRICS_PATH = BASE_DIR / "metrics.json"
CV_CSV_PATH = BASE_DIR / "cv_comparison.csv"

ALLOWED_NUMERIC_FEATURES = [
    "age",
    "campaign",
    "pdays",
    "previous",
    "emp.var.rate",
    "cons.price.idx",
    "cons.conf.idx",
    "euribor3m",
    "nr.employed",
]

ALLOWED_CATEGORICAL_FEATURES = [
    "job",
    "marital",
    "education",
    "default",
    "housing",
    "loan",
    "contact",
    "month",
    "day_of_week",
    "poutcome",
]

ALLOWED_FEATURES = ALLOWED_NUMERIC_FEATURES + ALLOWED_CATEGORICAL_FEATURES


def run_eda(df: pd.DataFrame) -> dict:
    """Inspect dataset properties and generate EDA plots."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    target_counts = df["y"].value_counts().to_dict()
    unknown_counts = {
        col: int((df[col] == "unknown").sum())
        for col in df.select_dtypes(include=["object", "str"]).columns
        if col != "y" and (df[col] == "unknown").sum() > 0
    }

    eda_summary = {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "duplicate_rows": int(df.duplicated().sum()),
        "missing_nan_cells": int(df.isna().sum().sum()),
        "target_counts": {str(k): int(v) for k, v in target_counts.items()},
        "positive_rate": round(float((df["y"] == "yes").mean()), 4),
        "unknown_categorical_counts": unknown_counts,
        "pdays_999_count": int((df["pdays"] == 999).sum()),
        "pdays_999_pct": round(float((df["pdays"] == 999).mean() * 100), 2),
        "duration_zero_count": int((df["duration"] == 0).sum()),
        "numeric_features_all": df.select_dtypes(include=[np.number]).columns.tolist(),
        "categorical_features_all": [
            c for c in df.select_dtypes(include=["object", "str"]).columns if c != "y"
        ],
    }

    print("=== Task 1: Exploratory Data Analysis ===")
    print(f"Dataset shape: {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"Target counts: {eda_summary['target_counts']} (yes rate = {eda_summary['positive_rate']:.2%})")
    print(f"Explicit NaN values: {eda_summary['missing_nan_cells']} | Duplicates: {eda_summary['duplicate_rows']}")
    print(f"Categorical 'unknown' counts: {unknown_counts}")
    print(f"pdays == 999 (sentinel for not previously contacted): {eda_summary['pdays_999_count']} ({eda_summary['pdays_999_pct']}%)")
    print(f"duration == 0 count: {eda_summary['duration_zero_count']}")

    # Plot 1: Target class distribution
    fig, ax = plt.subplots(figsize=(6, 4))
    counts = df["y"].value_counts().reindex(["no", "yes"])
    bars = ax.bar(counts.index, counts.values, color=["#4C72B0", "#DD8452"])
    ax.set_title("Class Distribution (Target: y)")
    ax.set_xlabel("Subscribed to Term Deposit")
    ax.set_ylabel("Number of Records")
    for bar in bars:
        height = bar.get_height()
        pct = height / len(df) * 100
        ax.text(bar.get_x() + bar.get_width() / 2, height + 40, f"{int(height)} ({pct:.1f}%)", ha="center")
    ax.set_ylim(0, max(counts.values) * 1.15)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "class_distribution.png", dpi=150)
    plt.close(fig)

    # Plot 2: Subscription rate by previous campaign outcome
    poutcome_rate = (
        df.assign(y_bin=(df["y"] == "yes").astype(int))
        .groupby("poutcome")["y_bin"]
        .agg(["mean", "count"])
        .sort_values("mean", ascending=False)
    )
    fig, ax = plt.subplots(figsize=(6.5, 4))
    bars = ax.bar(poutcome_rate.index, poutcome_rate["mean"] * 100, color="#55A868")
    ax.set_title("Subscription Rate by Previous Campaign Outcome")
    ax.set_xlabel("Previous Outcome (poutcome)")
    ax.set_ylabel("Subscription Rate (%)")
    for bar, (_, row) in zip(bars, poutcome_rate.iterrows()):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%\n(n={int(row['count'])})", ha="center", fontsize=9)
    ax.set_ylim(0, 80)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "subscription_rate_by_poutcome.png", dpi=150)
    plt.close(fig)

    # Plot 3: Subscription rate by contact month
    month_order = ["mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
    present_months = [m for m in month_order if m in df["month"].unique()]
    month_rate = (
        df.assign(y_bin=(df["y"] == "yes").astype(int))
        .groupby("month")["y_bin"]
        .agg(["mean", "count"])
        .reindex(present_months)
    )
    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(month_rate.index, month_rate["mean"] * 100, color="#4C72B0")
    ax.set_title("Subscription Rate by Contact Month")
    ax.set_xlabel("Last Contact Month")
    ax.set_ylabel("Subscription Rate (%)")
    for bar, (_, row) in zip(bars, month_rate.iterrows()):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", fontsize=8)
    ax.set_ylim(0, max(month_rate["mean"] * 100) * 1.2)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "subscription_rate_by_month.png", dpi=150)
    plt.close(fig)

    return eda_summary


def build_preprocessor() -> ColumnTransformer:
    """Create the ColumnTransformer for numeric, pdays sentinel, and categorical features."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    pdays_flag_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("binarizer", Binarizer(threshold=998)),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="unknown")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, ALLOWED_NUMERIC_FEATURES),
            ("pdays_not_contacted", pdays_flag_transformer, ["pdays"]),
            ("cat", categorical_transformer, ALLOWED_CATEGORICAL_FEATURES),
        ]
    )


def build_models() -> dict:
    """Define candidate models wrapped in preprocessing Pipelines."""
    candidates = {
        "Dummy (Most Frequent)": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression (Default)": LogisticRegression(
            C=0.1, max_iter=1000, random_state=RANDOM_STATE
        ),
        "Logistic Regression (Weighted 1:4)": LogisticRegression(
            C=0.1, max_iter=1000, class_weight={0: 1, 1: 4}, random_state=RANDOM_STATE
        ),
        "Random Forest (Default)": RandomForestClassifier(
            n_estimators=300, max_depth=10, min_samples_leaf=5, random_state=RANDOM_STATE
        ),
        "Random Forest (Weighted 1:5)": RandomForestClassifier(
            n_estimators=300,
            max_depth=10,
            min_samples_leaf=5,
            class_weight={0: 1, 1: 5},
            random_state=RANDOM_STATE,
        ),
    }

    return {
        name: Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", clf),
            ]
        )
        for name, clf in candidates.items()
    }


def evaluate_cv(models: dict, X_train: pd.DataFrame, y_train: pd.Series) -> pd.DataFrame:
    """Run 5-fold StratifiedKFold cross-validation on training data."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "accuracy": "accuracy",
        "precision": make_scorer(precision_score, zero_division=0),
        "recall": "recall",
        "f1": "f1",
        "average_precision": "average_precision",
        "roc_auc": "roc_auc",
    }

    rows = []
    for name, pipeline in models.items():
        scores = cross_validate(pipeline, X_train, y_train, cv=cv, scoring=scoring)
        rows.append(
            {
                "model": name,
                "accuracy_mean": round(float(scores["test_accuracy"].mean()), 4),
                "precision_mean": round(float(scores["test_precision"].mean()), 4),
                "recall_mean": round(float(scores["test_recall"].mean()), 4),
                "f1_mean": round(float(scores["test_f1"].mean()), 4),
                "avg_precision_mean": round(float(scores["test_average_precision"].mean()), 4),
                "roc_auc_mean": round(float(scores["test_roc_auc"].mean()), 4),
            }
        )

    cv_df = pd.DataFrame(rows)
    cv_df.to_csv(CV_CSV_PATH, index=False)

    print("\n=== Task 3: 5-Fold Stratified Cross-Validation (Train Split) ===")
    print(cv_df.to_string(index=False))
    return cv_df


def compute_metrics(y_true: pd.Series, y_prob: np.ndarray, threshold: float = 0.5) -> dict:
    """Compute binary classification metrics at a given probability threshold."""
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    return {
        "threshold": threshold,
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision_yes": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall_yes": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_yes": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "average_precision": round(float(average_precision_score(y_true, y_prob)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "confusion_matrix": cm.tolist(),
        "predicted_positive_count": int(y_pred.sum()),
        "predicted_positive_rate": round(float(y_pred.mean()), 4),
    }


def main() -> None:
    df = pd.read_csv(DATA_PATH, sep=";")
    eda_summary = run_eda(df)

    # Task 2: Drop `duration` to prevent post-call data leakage and split 80/20 stratified
    X = df.drop(columns=["y", "duration"])[ALLOWED_FEATURES]
    y = (df["y"] == "yes").astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )
    print("\n=== Task 2: Preprocessing & Stratified Split ===")
    print(f"Excluded post-call feature: 'duration' | Allowed modeling features: {len(ALLOWED_FEATURES)}")
    print(f"Train shape: {X_train.shape} (yes={int(y_train.sum())}) | Test shape: {X_test.shape} (yes={int(y_test.sum())})")

    # Task 3: Cross-validation comparison
    models = build_models()
    cv_df = evaluate_cv(models, X_train, y_train)

    # Select best model by CV F1 for class 'yes' (handles class imbalance at default 0.5 threshold)
    non_dummy = cv_df[cv_df["model"] != "Dummy (Most Frequent)"]
    best_model_name = non_dummy.sort_values("f1_mean", ascending=False).iloc[0]["model"]
    final_pipeline = models[best_model_name]

    # Fit selected pipeline on full training set
    final_pipeline.fit(X_train, y_train)

    # Task 4: Held-out test evaluation
    y_test_prob = final_pipeline.predict_proba(X_test)[:, 1]
    test_metrics = compute_metrics(y_test, y_test_prob, threshold=0.5)

    # Also record Dummy baseline test accuracy for comparison
    dummy_pipeline = models["Dummy (Most Frequent)"]
    dummy_pipeline.fit(X_train, y_train)
    dummy_prob = dummy_pipeline.predict_proba(X_test)[:, 1]
    dummy_test_metrics = compute_metrics(y_test, dummy_prob, threshold=0.5)

    # Threshold sensitivity analysis for outreach workload
    threshold_analysis = [
        compute_metrics(y_test, y_test_prob, threshold=t)
        for t in [0.3, 0.4, 0.5, 0.6, 0.7]
    ]

    # Save test evaluation figures
    y_test_pred = (y_test_prob >= 0.5).astype(int)
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_test, y_test_pred, display_labels=["no", "yes"], cmap="Blues", ax=ax
    )
    ax.set_title(f"Confusion Matrix - {best_model_name}")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    PrecisionRecallDisplay.from_predictions(y_test, y_test_prob, name=best_model_name, ax=ax)
    ax.set_title("Precision-Recall Curve (Held-Out Test Set)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "precision_recall_curve.png", dpi=150)
    plt.close(fig)

    # Capture sample misclassifications for error analysis
    test_eval_df = X_test.copy()
    test_eval_df["actual"] = np.where(y_test.values == 1, "yes", "no")
    test_eval_df["predicted"] = np.where(y_test_pred == 1, "yes", "no")
    test_eval_df["prob_yes"] = np.round(y_test_prob, 4)

    fp_rows = test_eval_df[(test_eval_df["actual"] == "no") & (test_eval_df["predicted"] == "yes")]
    fn_rows = test_eval_df[(test_eval_df["actual"] == "yes") & (test_eval_df["predicted"] == "no")]

    sample_misclassifications = {
        "false_positive": fp_rows.iloc[0].to_dict() if len(fp_rows) > 0 else None,
        "false_negative": fn_rows.iloc[0].to_dict() if len(fn_rows) > 0 else None,
    }

    print(f"\n=== Task 4: Final Held-Out Test Evaluation ({best_model_name}) ===")
    print(f"Accuracy:          {test_metrics['accuracy']:.4f} (Dummy baseline: {dummy_test_metrics['accuracy']:.4f})")
    print(f"Precision (yes):   {test_metrics['precision_yes']:.4f}")
    print(f"Recall (yes):      {test_metrics['recall_yes']:.4f}")
    print(f"F1 (yes):          {test_metrics['f1_yes']:.4f}")
    print(f"Average Precision: {test_metrics['average_precision']:.4f}")
    print(f"ROC-AUC:           {test_metrics['roc_auc']:.4f}")
    print(f"Confusion Matrix:  {test_metrics['confusion_matrix']}")
    print("\nThreshold Sensitivity (Outreach Workload):")
    print(pd.DataFrame(threshold_analysis)[
        ["threshold", "predicted_positive_count", "predicted_positive_rate", "precision_yes", "recall_yes", "f1_yes"]
    ].to_string(index=False))

    # Task 5: Save complete fitted pipeline
    joblib.dump(final_pipeline, MODEL_PATH)

    summary = {
        "eda": eda_summary,
        "split": {
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "train_positive": int(y_train.sum()),
            "test_positive": int(y_test.sum()),
            "allowed_features": ALLOWED_FEATURES,
            "excluded_features": ["duration"],
        },
        "cv_comparison": cv_df.to_dict(orient="records"),
        "selected_model": best_model_name,
        "dummy_test_metrics": dummy_test_metrics,
        "final_test_metrics": test_metrics,
        "threshold_analysis": threshold_analysis,
        "sample_misclassifications": sample_misclassifications,
    }
    METRICS_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved pipeline to {MODEL_PATH}")
    print(f"Saved metrics to {METRICS_PATH}")
    print(f"Saved figures to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
