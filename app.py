"""FastAPI web dashboard and /predict endpoint for Bank Marketing Prediction."""

import json
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from predict import load_model, predict_customer

BASE_DIR = Path(__file__).resolve().parent
FIGURES_DIR = BASE_DIR / "figures"
METRICS_PATH = BASE_DIR / "metrics.json"
SAMPLE_INPUT_PATH = BASE_DIR / "sample_input.json"

app = FastAPI(
    title="Bank Marketing Subscription Prediction API",
    description="Pre-call propensity prediction without using post-call `duration`.",
    version="1.0.0",
)

if FIGURES_DIR.exists():
    app.mount("/figures", StaticFiles(directory=str(FIGURES_DIR)), name="figures")


class CustomerRecord(BaseModel):
    """Input schema for the 19 allowed pre-call features (no `duration`)."""

    model_config = ConfigDict(populate_by_name=True)

    age: int
    job: str
    marital: str
    education: str
    default: str
    housing: str
    loan: str
    contact: str
    month: str
    day_of_week: str
    campaign: int
    pdays: int
    previous: int
    poutcome: str
    emp_var_rate: float = Field(alias="emp.var.rate")
    cons_price_idx: float = Field(alias="cons.price.idx")
    cons_conf_idx: float = Field(alias="cons.conf.idx")
    euribor3m: float
    nr_employed: float = Field(alias="nr.employed")
    threshold: float = 0.5


_model = None


def get_model():
    global _model
    if _model is None:
        _model = load_model()
    return _model


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(payload: CustomerRecord):
    try:
        record = payload.model_dump(by_alias=True, exclude={"threshold"})
        return predict_customer(record, model=get_model(), threshold=payload.threshold)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/", response_class=HTMLResponse)
def dashboard():
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    sample = json.loads(SAMPLE_INPUT_PATH.read_text(encoding="utf-8"))
    test_m = metrics["final_test_metrics"]

    cv_rows = "".join(
        f"<tr><td>{r['model']}</td><td>{r['accuracy_mean']:.4f}</td>"
        f"<td>{r['precision_mean']:.4f}</td><td>{r['recall_mean']:.4f}</td>"
        f"<td>{r['f1_mean']:.4f}</td><td>{r['avg_precision_mean']:.4f}</td>"
        f"<td>{r['roc_auc_mean']:.4f}</td></tr>"
        for r in metrics["cv_comparison"]
    )

    thresh_rows = "".join(
        f"<tr><td>{r['threshold']:.2f}</td><td>{r['predicted_positive_count']}</td>"
        f"<td>{r['predicted_positive_rate']*100:.1f}%</td><td>{r['precision_yes']:.4f}</td>"
        f"<td>{r['recall_yes']:.4f}</td><td>{r['f1_yes']:.4f}</td></tr>"
        for r in metrics["threshold_analysis"]
    )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Bank Marketing Subscription Dashboard</title>
  <style>
    body {{ font-family: system-ui, -apple-system, sans-serif; margin: 0; background: #f6f8fa; color: #1f2937; }}
    .wrap {{ max-width: 1100px; margin: 0 auto; padding: 24px; }}
    h1 {{ margin: 0 0 6px; font-size: 24px; }}
    .sub {{ color: #4b5563; margin-bottom: 20px; }}
    .badge {{ display: inline-block; background: #dbeafe; color: #1e40af; padding: 3px 8px; border-radius: 999px; font-size: 12px; font-weight: 600; }}
    .cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 12px; margin-bottom: 24px; }}
    .card {{ background: #fff; border: 1px solid #e5e7eb; border-radius: 8px; padding: 14px; }}
    .card .label {{ font-size: 12px; color: #6b7280; }}
    .card .val {{ font-size: 22px; font-weight: 700; margin-top: 4px; }}
    .panel {{ background: #fff; border: 1px solid #e5e7eb; border-radius: 8px; padding: 18px; margin-bottom: 20px; }}
    .panel h2 {{ margin: 0 0 12px; font-size: 18px; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 14px; }}
    th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid #e5e7eb; }}
    th {{ background: #f9fafb; font-weight: 600; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 10px; }}
    label {{ display: block; font-size: 12px; color: #374151; margin-bottom: 3px; font-weight: 600; }}
    input {{ width: 100%; box-sizing: border-box; padding: 7px 9px; border: 1px solid #d1d5db; border-radius: 6px; font-size: 14px; }}
    button {{ margin-top: 14px; background: #2563eb; color: #fff; border: none; padding: 10px 18px; border-radius: 6px; font-size: 14px; font-weight: 600; cursor: pointer; }}
    button:hover {{ background: #1d4ed8; }}
    .result {{ margin-top: 14px; padding: 12px; border-radius: 6px; background: #f3f4f6; font-family: monospace; font-size: 14px; white-space: pre-wrap; }}
    .figs {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 14px; }}
    .figs img {{ width: 100%; border: 1px solid #e5e7eb; border-radius: 6px; background: #fff; }}
  </style>
</head>
<body>
  <div class="wrap">
    <h1>Bank Marketing Subscription Prediction</h1>
    <div class="sub">
      Selected model: <strong>{metrics['selected_model']}</strong> &nbsp;|&nbsp;
      <span class="badge">Pre-Call Safe (duration excluded)</span> &nbsp;|&nbsp;
      <a href="/docs">Swagger API Docs</a>
    </div>

    <div class="cards">
      <div class="card"><div class="label">Test Accuracy</div><div class="val">{test_m['accuracy']:.4f}</div></div>
      <div class="card"><div class="label">Precision (yes)</div><div class="val">{test_m['precision_yes']:.4f}</div></div>
      <div class="card"><div class="label">Recall (yes)</div><div class="val">{test_m['recall_yes']:.4f}</div></div>
      <div class="card"><div class="label">F1 Score (yes)</div><div class="val">{test_m['f1_yes']:.4f}</div></div>
      <div class="card"><div class="label">Average Precision</div><div class="val">{test_m['average_precision']:.4f}</div></div>
      <div class="card"><div class="label">ROC-AUC</div><div class="val">{test_m['roc_auc']:.4f}</div></div>
    </div>

    <div class="panel">
      <h2>Live Pre-Call Prediction</h2>
      <form id="pred-form">
        <div class="grid">
          <div><label>age</label><input name="age" type="number" value="{sample['age']}" required /></div>
          <div><label>job</label><input name="job" value="{sample['job']}" required /></div>
          <div><label>marital</label><input name="marital" value="{sample['marital']}" required /></div>
          <div><label>education</label><input name="education" value="{sample['education']}" required /></div>
          <div><label>default</label><input name="default" value="{sample['default']}" required /></div>
          <div><label>housing</label><input name="housing" value="{sample['housing']}" required /></div>
          <div><label>loan</label><input name="loan" value="{sample['loan']}" required /></div>
          <div><label>contact</label><input name="contact" value="{sample['contact']}" required /></div>
          <div><label>month</label><input name="month" value="{sample['month']}" required /></div>
          <div><label>day_of_week</label><input name="day_of_week" value="{sample['day_of_week']}" required /></div>
          <div><label>campaign</label><input name="campaign" type="number" value="{sample['campaign']}" required /></div>
          <div><label>pdays</label><input name="pdays" type="number" value="{sample['pdays']}" required /></div>
          <div><label>previous</label><input name="previous" type="number" value="{sample['previous']}" required /></div>
          <div><label>poutcome</label><input name="poutcome" value="{sample['poutcome']}" required /></div>
          <div><label>emp.var.rate</label><input name="emp.var.rate" type="number" step="any" value="{sample['emp.var.rate']}" required /></div>
          <div><label>cons.price.idx</label><input name="cons.price.idx" type="number" step="any" value="{sample['cons.price.idx']}" required /></div>
          <div><label>cons.conf.idx</label><input name="cons.conf.idx" type="number" step="any" value="{sample['cons.conf.idx']}" required /></div>
          <div><label>euribor3m</label><input name="euribor3m" type="number" step="any" value="{sample['euribor3m']}" required /></div>
          <div><label>nr.employed</label><input name="nr.employed" type="number" step="any" value="{sample['nr.employed']}" required /></div>
          <div><label>threshold (0-1)</label><input name="threshold" type="number" step="0.05" min="0" max="1" value="0.5" required /></div>
        </div>
        <button type="submit">Predict Subscription</button>
      </form>
      <div id="result" class="result">Click "Predict Subscription" to score this customer record.</div>
    </div>

    <div class="panel">
      <h2>5-Fold Stratified Cross-Validation (Train Split, n={metrics['split']['train_rows']})</h2>
      <table>
        <thead><tr><th>Model</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1</th><th>Avg Precision</th><th>ROC-AUC</th></tr></thead>
        <tbody>{cv_rows}</tbody>
      </table>
    </div>

    <div class="panel">
      <h2>Threshold Sensitivity & Outreach Workload (Test Split, n={metrics['split']['test_rows']})</h2>
      <table>
        <thead><tr><th>Threshold</th><th>Predicted Calls</th><th>% Leads Called</th><th>Precision</th><th>Recall</th><th>F1</th></tr></thead>
        <tbody>{thresh_rows}</tbody>
      </table>
    </div>

    <div class="panel">
      <h2>EDA & Evaluation Figures</h2>
      <div class="figs">
        <img src="/figures/class_distribution.png" alt="Class Distribution" />
        <img src="/figures/subscription_rate_by_poutcome.png" alt="Subscription Rate by Previous Outcome" />
        <img src="/figures/subscription_rate_by_month.png" alt="Subscription Rate by Month" />
        <img src="/figures/confusion_matrix.png" alt="Confusion Matrix" />
        <img src="/figures/precision_recall_curve.png" alt="Precision-Recall Curve" />
      </div>
    </div>
  </div>

  <script>
    const intFields = new Set(["age", "campaign", "pdays", "previous"]);
    const floatFields = new Set(["emp.var.rate", "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed", "threshold"]);
    document.getElementById("pred-form").addEventListener("submit", async (e) => {{
      e.preventDefault();
      const formData = new FormData(e.target);
      const payload = {{}};
      for (const [k, v] of formData.entries()) {{
        if (intFields.has(k)) payload[k] = parseInt(v, 10);
        else if (floatFields.has(k)) payload[k] = parseFloat(v);
        else payload[k] = v;
      }}
      const resBox = document.getElementById("result");
      resBox.textContent = "Predicting...";
      try {{
        const resp = await fetch("/predict", {{
          method: "POST",
          headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify(payload)
        }});
        const data = await resp.json();
        resBox.textContent = JSON.stringify(data, null, 2);
      }} catch (err) {{
        resBox.textContent = "Error: " + err;
      }}
    }});
  </script>
</body>
</html>
"""
    return HTMLResponse(content=html)
