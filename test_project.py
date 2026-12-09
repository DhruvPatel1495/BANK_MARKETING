"""Verification and validation tests for the Bank Marketing Subscription project."""

import json
import subprocess
import sys
from pathlib import Path

import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from app import app
from predict import REQUIRED_FEATURES, load_model, predict_customer

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "bank-additional.csv"
MODEL_PATH = BASE_DIR / "model.joblib"
METRICS_PATH = BASE_DIR / "metrics.json"
SAMPLE_INPUT_PATH = BASE_DIR / "sample_input.json"


def test_dataset_matches_expected_shape_and_target():
    df = pd.read_csv(DATA_PATH, sep=";")
    assert df.shape == (4119, 21)
    assert set(df["y"].unique()) == {"yes", "no"}
    assert "duration" in df.columns


def test_model_excludes_duration_and_keeps_pipeline():
    pipeline = joblib.load(MODEL_PATH)
    assert hasattr(pipeline, "predict_proba")
    preprocessor = pipeline.named_steps["preprocessor"]
    trained_cols = []
    for _, _, cols in preprocessor.transformers_:
        trained_cols.extend(cols)
    assert "duration" not in trained_cols
    assert set(trained_cols) == set(REQUIRED_FEATURES)


def test_metrics_and_figures_generated():
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    assert metrics["split"]["train_rows"] == 3295
    assert metrics["split"]["test_rows"] == 824
    assert metrics["split"]["excluded_features"] == ["duration"]
    assert "average_precision" in metrics["final_test_metrics"]

    expected_figures = [
        "class_distribution.png",
        "subscription_rate_by_poutcome.png",
        "subscription_rate_by_month.png",
        "confusion_matrix.png",
        "precision_recall_curve.png",
    ]
    for fig_name in expected_figures:
        assert (BASE_DIR / "figures" / fig_name).exists()


def test_predict_without_duration_and_with_unseen_categories():
    record = json.loads(SAMPLE_INPUT_PATH.read_text(encoding="utf-8"))
    assert "duration" not in record

    model = load_model(MODEL_PATH)
    res = predict_customer(record, model=model)
    assert res["prediction"] in {"yes", "no"}
    assert 0.0 <= res["probability_yes"] <= 1.0
    assert res["duration_used"] is False

    # Unseen categories should not crash thanks to OneHotEncoder(handle_unknown="ignore")
    unseen_record = dict(record)
    unseen_record["job"] = "astronaut"
    unseen_record["education"] = "phd_mars"
    unseen_record["month"] = "jan"
    unseen_res = predict_customer(unseen_record, model=model)
    assert unseen_res["prediction"] in {"yes", "no"}
    assert 0.0 <= unseen_res["probability_yes"] <= 1.0


def test_predict_missing_feature_raises():
    record = json.loads(SAMPLE_INPUT_PATH.read_text(encoding="utf-8"))
    record.pop("age")
    with pytest.raises(ValueError, match="Missing required features"):
        predict_customer(record)


def test_predict_cli_runs():
    proc = subprocess.run(
        [sys.executable, str(BASE_DIR / "predict.py"), "--input", str(SAMPLE_INPUT_PATH)],
        capture_output=True,
        text=True,
        check=True,
    )
    output = json.loads(proc.stdout)
    assert output["prediction"] in {"yes", "no"}
    assert output["duration_used"] is False


def test_fastapi_endpoints():
    client = TestClient(app)
    dash_resp = client.get("/")
    assert dash_resp.status_code == 200
    assert "Bank Marketing Subscription Prediction" in dash_resp.text

    fig_resp = client.get("/figures/class_distribution.png")
    assert fig_resp.status_code == 200

    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json() == {"status": "ok"}

    payload = json.loads(SAMPLE_INPUT_PATH.read_text(encoding="utf-8"))
    pred_resp = client.post("/predict", json=payload)
    assert pred_resp.status_code == 200
    data = pred_resp.json()
    assert data["prediction"] in {"yes", "no"}
    assert 0.0 <= data["probability_yes"] <= 1.0
    assert data["duration_used"] is False


def test_streamlit_app_renders_and_predicts():
    at = AppTest.from_file(str(BASE_DIR / "streamlit_app.py"))
    at.run(timeout=30)
    assert not at.exception
    assert len(at.title) > 0
    assert "Bank Marketing Subscription Prediction" in at.title[0].value

