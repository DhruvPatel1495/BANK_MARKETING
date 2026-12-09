"""Inference script for bank marketing term-deposit subscription prediction.

Does NOT require `duration` (post-call feature excluded from modeling).
Handles unseen categorical values safely via OneHotEncoder(handle_unknown="ignore").
"""

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = BASE_DIR / "model.joblib"

REQUIRED_FEATURES = [
    "age",
    "job",
    "marital",
    "education",
    "default",
    "housing",
    "loan",
    "contact",
    "month",
    "day_of_week",
    "campaign",
    "pdays",
    "previous",
    "poutcome",
    "emp.var.rate",
    "cons.price.idx",
    "cons.conf.idx",
    "euribor3m",
    "nr.employed",
]


def load_model(model_path: Path = DEFAULT_MODEL_PATH):
    """Load the serialized scikit-learn preprocessing + classifier Pipeline."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found at {model_path}. Run `python train.py` first."
        )
    return joblib.load(model_path)


def predict_customer(
    record: dict[str, Any],
    model: Any = None,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Predict subscription ('yes'/'no') and probability for one customer record."""
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be between 0.0 and 1.0")

    missing = [feat for feat in REQUIRED_FEATURES if feat not in record]
    if missing:
        raise ValueError(f"Missing required features: {missing}")

    if model is None:
        model = load_model()

    # Keep only the 19 allowed pre-call features; `duration` is never used.
    clean_record = {feat: record[feat] for feat in REQUIRED_FEATURES}
    input_df = pd.DataFrame([clean_record])

    prob_yes = float(model.predict_proba(input_df)[0, 1])
    prediction = "yes" if prob_yes >= threshold else "no"

    return {
        "prediction": prediction,
        "probability_yes": round(prob_yes, 4),
        "threshold": threshold,
        "duration_used": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Predict term-deposit subscription for a customer record (pre-call)."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=BASE_DIR / "sample_input.json",
        help="Path to a JSON file containing one customer record.",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Path to the serialized joblib Pipeline.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Probability cutoff for predicting 'yes' (default: 0.5).",
    )
    args = parser.parse_args()

    record = json.loads(args.input.read_text(encoding="utf-8"))
    model = load_model(args.model)
    result = predict_customer(record, model=model, threshold=args.threshold)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
