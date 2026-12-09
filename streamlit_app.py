"""Interactive Streamlit demo for Bank Marketing Subscription Prediction.

Runs alongside app.py (FastAPI) without changing any existing CLI or API behavior.
"""

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from predict import load_model, predict_customer

BASE_DIR = Path(__file__).resolve().parent
FIGURES_DIR = BASE_DIR / "figures"
METRICS_PATH = BASE_DIR / "metrics.json"
CV_CSV_PATH = BASE_DIR / "cv_comparison.csv"
SAMPLE_INPUT_PATH = BASE_DIR / "sample_input.json"

CATEGORY_OPTIONS = {
    "job": [
        "admin.",
        "blue-collar",
        "entrepreneur",
        "housemaid",
        "management",
        "retired",
        "self-employed",
        "services",
        "student",
        "technician",
        "unemployed",
        "unknown",
    ],
    "marital": ["divorced", "married", "single", "unknown"],
    "education": [
        "basic.4y",
        "basic.6y",
        "basic.9y",
        "high.school",
        "illiterate",
        "professional.course",
        "university.degree",
        "unknown",
    ],
    "default": ["no", "unknown", "yes"],
    "housing": ["no", "unknown", "yes"],
    "loan": ["no", "unknown", "yes"],
    "contact": ["cellular", "telephone"],
    "month": ["mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"],
    "day_of_week": ["mon", "tue", "wed", "thu", "fri"],
    "poutcome": ["failure", "nonexistent", "success"],
}


@st.cache_resource
def get_cached_model():
    return load_model()


@st.cache_data
def load_dashboard_data():
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    sample = json.loads(SAMPLE_INPUT_PATH.read_text(encoding="utf-8"))
    cv_df = pd.read_csv(CV_CSV_PATH)
    return metrics, sample, cv_df


def main() -> None:
    st.set_page_config(
        page_title="Bank Marketing Subscription Demo",
        layout="wide",
    )

    metrics, sample, cv_df = load_dashboard_data()
    model = get_cached_model()
    test_m = metrics["final_test_metrics"]

    st.title("Bank Marketing Subscription Prediction")
    st.caption(
        f"Selected Model: **{metrics['selected_model']}** | "
        "Pre-Call Safe (`duration` excluded from training and inference)"
    )

    # Top KPI summary
    cols = st.columns(6)
    cols[0].metric("Test Accuracy", f"{test_m['accuracy']:.4f}")
    cols[1].metric("Precision (yes)", f"{test_m['precision_yes']:.4f}")
    cols[2].metric("Recall (yes)", f"{test_m['recall_yes']:.4f}")
    cols[3].metric("F1 Score (yes)", f"{test_m['f1_yes']:.4f}")
    cols[4].metric("Average Precision", f"{test_m['average_precision']:.4f}")
    cols[5].metric("ROC-AUC", f"{test_m['roc_auc']:.4f}")

    tab_demo, tab_perf, tab_eda = st.tabs(
        ["Live Prediction Demo", "Model Performance & Thresholds", "EDA & Error Analysis"]
    )

    with tab_demo:
        st.subheader("Score a Customer Before Placing the Call")
        st.write("Adjust client, campaign, and macroeconomic inputs below (no `duration` required).")

        with st.form("prediction_form"):
            c1, c2, c3 = st.columns(3)

            with c1:
                age = st.number_input("Age", min_value=18, max_value=100, value=int(sample["age"]))
                job = st.selectbox("Job", CATEGORY_OPTIONS["job"], index=CATEGORY_OPTIONS["job"].index(sample["job"]))
                marital = st.selectbox("Marital Status", CATEGORY_OPTIONS["marital"], index=CATEGORY_OPTIONS["marital"].index(sample["marital"]))
                education = st.selectbox("Education", CATEGORY_OPTIONS["education"], index=CATEGORY_OPTIONS["education"].index(sample["education"]))
                default = st.selectbox("Credit in Default", CATEGORY_OPTIONS["default"], index=CATEGORY_OPTIONS["default"].index(sample["default"]))
                housing = st.selectbox("Housing Loan", CATEGORY_OPTIONS["housing"], index=CATEGORY_OPTIONS["housing"].index(sample["housing"]))
                loan = st.selectbox("Personal Loan", CATEGORY_OPTIONS["loan"], index=CATEGORY_OPTIONS["loan"].index(sample["loan"]))

            with c2:
                contact = st.selectbox("Contact Type", CATEGORY_OPTIONS["contact"], index=CATEGORY_OPTIONS["contact"].index(sample["contact"]))
                month = st.selectbox("Contact Month", CATEGORY_OPTIONS["month"], index=CATEGORY_OPTIONS["month"].index(sample["month"]))
                day_of_week = st.selectbox("Day of Week", CATEGORY_OPTIONS["day_of_week"], index=CATEGORY_OPTIONS["day_of_week"].index(sample["day_of_week"]))
                campaign = st.number_input("Campaign Contacts", min_value=1, max_value=60, value=int(sample["campaign"]))
                pdays = st.number_input("Days Since Previous Contact (999 = never)", min_value=0, max_value=999, value=int(sample["pdays"]))
                previous = st.number_input("Previous Contacts", min_value=0, max_value=20, value=int(sample["previous"]))
                poutcome = st.selectbox("Previous Outcome", CATEGORY_OPTIONS["poutcome"], index=CATEGORY_OPTIONS["poutcome"].index(sample["poutcome"]))

            with c3:
                emp_var_rate = st.number_input("emp.var.rate", value=float(sample["emp.var.rate"]), format="%.3f")
                cons_price_idx = st.number_input("cons.price.idx", value=float(sample["cons.price.idx"]), format="%.3f")
                cons_conf_idx = st.number_input("cons.conf.idx", value=float(sample["cons.conf.idx"]), format="%.3f")
                euribor3m = st.number_input("euribor3m", value=float(sample["euribor3m"]), format="%.3f")
                nr_employed = st.number_input("nr.employed", value=float(sample["nr.employed"]), format="%.1f")
                threshold = st.slider("Decision Threshold", min_value=0.10, max_value=0.90, value=0.50, step=0.05)

            submitted = st.form_submit_button("Predict Subscription", type="primary")

        record = {
            "age": int(age),
            "job": job,
            "marital": marital,
            "education": education,
            "default": default,
            "housing": housing,
            "loan": loan,
            "contact": contact,
            "month": month,
            "day_of_week": day_of_week,
            "campaign": int(campaign),
            "pdays": int(pdays),
            "previous": int(previous),
            "poutcome": poutcome,
            "emp.var.rate": float(emp_var_rate),
            "cons.price.idx": float(cons_price_idx),
            "cons.conf.idx": float(cons_conf_idx),
            "euribor3m": float(euribor3m),
            "nr.employed": float(nr_employed),
        }

        result = predict_customer(record, model=model, threshold=float(threshold))
        r1, r2, r3 = st.columns(3)
        r1.metric("Predicted Subscription", result["prediction"].upper())
        r2.metric("Estimated Probability (yes)", f"{result['probability_yes']:.2%}")
        r3.metric("Call Duration Used", "No" if not result["duration_used"] else "Yes")

        if submitted:
            st.json(result)

    with tab_perf:
        st.subheader("5-Fold Stratified Cross-Validation (Train Split, n=3,295)")
        st.dataframe(cv_df, width="stretch", hide_index=True)

        st.subheader("Threshold Sensitivity & Outreach Workload (Test Split, n=824)")
        thresh_df = pd.DataFrame(metrics["threshold_analysis"])[
            [
                "threshold",
                "predicted_positive_count",
                "predicted_positive_rate",
                "precision_yes",
                "recall_yes",
                "f1_yes",
            ]
        ]
        st.dataframe(thresh_df, width="stretch", hide_index=True)

        c_left, c_right = st.columns(2)
        c_left.image(str(FIGURES_DIR / "confusion_matrix.png"), caption="Held-Out Confusion Matrix")
        c_right.image(str(FIGURES_DIR / "precision_recall_curve.png"), caption="Held-Out Precision-Recall Curve")

    with tab_eda:
        st.subheader("Exploratory Data Analysis")
        e1, e2, e3 = st.columns(3)
        e1.image(str(FIGURES_DIR / "class_distribution.png"), caption="Target Class Imbalance")
        e2.image(str(FIGURES_DIR / "subscription_rate_by_poutcome.png"), caption="Subscription Rate by Previous Outcome")
        e3.image(str(FIGURES_DIR / "subscription_rate_by_month.png"), caption="Subscription Rate by Month")

        st.subheader("Sample Held-Out Misclassifications")
        m_left, m_right = st.columns(2)
        m_left.markdown("**False Positive (Predicted `yes`, Actual `no`)**")
        m_left.json(metrics["sample_misclassifications"]["false_positive"])
        m_right.markdown("**False Negative (Predicted `no`, Actual `yes`)**")
        m_right.json(metrics["sample_misclassifications"]["false_negative"])


if __name__ == "__main__":
    main()
