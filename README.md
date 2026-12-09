# Bank Marketing Subscription Prediction

Pre-call propensity classifier estimating whether a bank client will subscribe to a term deposit (`y = yes/no`) when planning a marketing contact, without using post-call information (`duration`).

**Key Results (`Random Forest (Balanced)`):**
- **5-Fold Stratified CV (Train, `n = 3,295`):** F1 (`yes`) = `0.4770` | Recall (`yes`) = `0.5903` | Avg Precision = `0.4470` | ROC-AUC = `0.7789`
- **Held-Out Test (`n = 824`, `threshold = 0.5`):** Accuracy = `0.8629` | Precision (`yes`) = `0.4080` | Recall (`yes`) = `0.5667` | F1 (`yes`) = `0.4744` | Avg Precision = `0.4348` | ROC-AUC = `0.7708`

---

## 1. System Requirements & Setup

- **Python:** 3.10 or later (verified on Python 3.13.14; no GPU required)
- **Dependencies:** `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `joblib`, `fastapi`, `uvicorn`, `pytest`, `httpx`

Install dependencies from inside `BANK_MARKETING`:

```bash
pip install -r requirements.txt
```

---

## 2. Project Structure

```text
BANK_MARKETING/
├── data/
│   └── bank-additional.csv          # UCI 4,119-row subset (semicolon-delimited)
├── figures/
│   ├── class_distribution.png
│   ├── subscription_rate_by_poutcome.png
│   ├── subscription_rate_by_month.png
│   ├── confusion_matrix.png
│   └── precision_recall_curve.png
├── train.py                         # EDA, leakage-safe preprocessing, 5-fold CV, test eval, joblib export
├── predict.py                       # CLI inference script (no `duration` required)
├── app.py                           # Optional FastAPI dashboard (/) & /predict endpoint
├── sample_input.json                # Valid example customer record (19 allowed pre-call features)
├── test_project.py                  # Verification and validation test suite
├── model.joblib                     # Fitted preprocessing + classifier Pipeline
├── cv_comparison.csv                # 5-fold stratified CV comparison table
├── metrics.json                     # Full EDA, CV, held-out test, threshold, and error metrics
├── requirements.txt
└── README.md
```

---

## 3. Exact Commands to Run

### 1. Train, Validate & Export Artifacts
```bash
python train.py
```

### 2. Predict for a Customer Record (CLI)
```bash
python predict.py --input sample_input.json
```
Example output:
```json
{
  "prediction": "yes",
  "probability_yes": 0.965,
  "threshold": 0.5,
  "duration_used": false
}
```
Optional custom probability threshold:
```bash
python predict.py --input sample_input.json --threshold 0.6
```

### 3. Run Verification & Validation Tests
```bash
python -m pytest -v -p no:cacheprovider test_project.py
```

### 4. Optional FastAPI Dashboard & Endpoint
```bash
python -m uvicorn app:app --reload
```
- **`http://127.0.0.1:8000/`** — Interactive web dashboard (metrics, charts, and live pre-call prediction form).
- **`http://127.0.0.1:8000/docs`** — Swagger API docs (`/health` and `POST /predict` accepting `sample_input.json` without `duration`).

---

## 4. Dataset Source & Exploratory Data Analysis (Task 1)

- **Source:** UCI Machine Learning Repository — *Bank Marketing* ([https://archive.ics.uci.edu/dataset/222/bank+marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing)), Moro et al. (2014).
- **Subset used:** `bank-additional.csv` (`4,119` rows, `20` original input fields + target `y`, semicolon-delimited, `0` duplicate rows, `0` explicit NaNs).
- **Target imbalance:** `no = 3,668 (89.05%)`, `yes = 451 (10.95%)`.
- **Missing/unknown categorical values:** Encoded as `"unknown"` in `default` (`803`, plus only `1` `"yes"`), `education` (`167`), `housing` (`105`), `loan` (`105`), `job` (`39`), and `marital` (`11`).
- **Unusual numeric values:**
  - `pdays == 999` appears in `3,959` rows (`96.12%`) as a sentinel meaning the client was never previously contacted.
  - `duration == 0` appears once (and `y` is always `"no"` when `duration == 0`).
  - `campaign` is right-skewed (`1` to `35`, median `2`).
- **Feature split:**
  - **Numeric (9 allowed):** `age`, `campaign`, `pdays`, `previous`, `emp.var.rate`, `cons.price.idx`, `cons.conf.idx`, `euribor3m`, `nr.employed`
  - **Categorical (10 allowed):** `job`, `marital`, `education`, `default`, `housing`, `loan`, `contact`, `month`, `day_of_week`, `poutcome`
  - **Excluded (1 post-event leakage feature):** `duration`
- **EDA figures:** `figures/class_distribution.png`, `figures/subscription_rate_by_poutcome.png` (`success` = 64.8% vs `nonexistent` = 8.3%), and `figures/subscription_rate_by_month.png`.

---

## 5. Preprocessing & Leakage Prevention (Task 2)

- **Why `duration` is excluded:** Call duration is only known *after* the call finishes, and directly reflects whether the customer stayed engaged to subscribe. Including it introduces post-event leakage and makes pre-call scoring invalid.
- **Data split:** `80%` training (`3,295` rows; `361` positive) / `20%` held-out test (`824` rows; `90` positive), stratified on `y` with `random_state=42`. The test split is used only once for final evaluation.
- **Leakage-safe Pipeline:** All learned transforms run inside a scikit-learn `Pipeline` with `ColumnTransformer`:
  - Numeric branch: `SimpleImputer(strategy="median")` + `StandardScaler()`
  - Sentinel branch (`pdays == 999`): `SimpleImputer(strategy="median")` + `Binarizer(threshold=998)` so models cleanly distinguish never-contacted clients from actual days since contact
  - Categorical branch: `SimpleImputer(strategy="constant", fill_value="unknown")` + `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`

---

## 6. Cross-Validation Results & Class Imbalance (Task 3)

Evaluated with 5-fold `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` on the 80% training split (`cv_comparison.csv`):

| Model | Accuracy | Precision (`yes`) | Recall (`yes`) | F1 (`yes`) | Avg Precision | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dummy (Most Frequent) | 0.8904 | 0.0000 | 0.0000 | 0.0000 | 0.1096 | 0.5000 |
| Logistic Regression (Default) | 0.9026 | 0.6605 | 0.2161 | 0.3230 | 0.4356 | 0.7746 |
| Logistic Regression (Balanced) | 0.8170 | 0.3258 | 0.6207 | 0.4266 | 0.4300 | 0.7713 |
| Random Forest (Default) | 0.9014 | 0.6550 | 0.2022 | 0.3062 | 0.4521 | 0.7746 |
| **Random Forest (Balanced)** | **0.8583** | **0.4013** | **0.5903** | **0.4770** | **0.4470** | **0.7789** |

**Effect of class imbalance:** Because ~89% of records are `no`, unweighted classifiers maximize accuracy by predicting `no` on most uncertain cases (~90.1–90.3% accuracy, but only ~0.20–0.22 recall). Setting `class_weight="balanced"` penalizes missed subscribers more heavily, raising recall to `0.5903`–`0.6207` and lifting F1 substantially.

---

## 7. Final Test Evaluation & Error Analysis (Task 4)

**Selected model:** `Random Forest (Balanced)` (`n_estimators=300`, `max_depth=10`, `min_samples_leaf=5`, `class_weight="balanced"`, `random_state=42`), chosen for the highest 5-fold CV F1 (`0.4770`) and ROC-AUC (`0.7789`).

**Held-out test results (`n = 824`, `90` positives, `threshold = 0.5`):**
- **Accuracy:** `0.8629` (vs. Dummy baseline `0.8908`)
- **Precision (`yes`):** `0.4080`
- **Recall (`yes`):** `0.5667` (`51` of `90` subscribers identified)
- **F1 (`yes`):** `0.4744`
- **Average Precision:** `0.4348` (vs. `0.1092` positive-rate baseline)
- **ROC-AUC:** `0.7708`
- **Confusion Matrix (`[[TN, FP], [FN, TP]]`):** `[[660, 74], [39, 51]]`

**Why predicting `no` for every record has high accuracy but low utility:**
Always predicting `no` achieves `89.08%` test accuracy because `89.08%` of clients did not subscribe, yet it gets `0.00%` recall on `yes`—contacting **zero** potential subscribers and generating zero conversions.

**Threshold & Outreach Workload Trade-off:**

| Threshold | Predicted `yes` Calls | % of Leads Called | Precision (`yes`) | Recall (`yes`) | F1 (`yes`) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.30 | 395 | 47.94% | 0.1772 | 0.7778 | 0.2887 |
| 0.40 | 179 | 21.72% | 0.3240 | 0.6444 | 0.4312 |
| **0.50** | **125** | **15.17%** | **0.4080** | **0.5667** | **0.4744** |
| 0.60 | 90 | 10.92% | 0.4778 | 0.4778 | 0.4778 |
| 0.70 | 75 | 9.10% | 0.4933 | 0.4111 | 0.4485 |

Lowering the threshold (e.g., to `0.30`) captures `77.8%` of subscribers but requires calling `47.9%` of all leads (`395` calls) at `17.7%` precision. Raising it to `0.60`–`0.70` shrinks outreach to `75`–`90` calls (`9.1%`–`10.9%` of leads) with `47.8%`–`49.3%` precision when agent capacity is limited.

**Example Misclassifications (from `metrics.json`):**
- **False Positive (`prob_yes = 0.5379`, predicted `yes`, actual `no`):** Age 59, `retired`, contacted in `apr`, favorable macroeconomic environment (`emp.var.rate = -1.8`, `euribor3m = 1.453`), `poutcome = nonexistent`, `campaign = 4`. Age and macroeconomic regime look similar to converting clients, even though four campaign contacts did not convert.
- **False Negative (`prob_yes = 0.2642`, predicted `no`, actual `yes`):** Age 52, `blue-collar`, contacted in `aug`, high interest/employment regime (`emp.var.rate = 1.4`, `euribor3m = 4.966`, `nr.employed = 5228.1`), `poutcome = nonexistent`. Historically, contacts during high-`euribor3m` / `nonexistent` previous outcome periods convert infrequently, so the model scored this lead low despite the client subscribing.

---

## 8. Special Reasoning Question

> **What is the difference between a feature that is correlated with the target and a feature that is unavailable at the time of prediction?**

- A **correlated feature** has a statistical association with the target `y`. Correlation is helpful and valid when the feature is genuinely observable **before** making the prediction (e.g., `poutcome = success` or `euribor3m` when planning outreach).
- A feature **unavailable at the time of prediction** (such as `duration`, which only exists after the call ends) can be highly correlated with `y` **but cannot be observed prior to placing the call**. Including it causes **post-event leakage**: offline evaluation looks artificially optimistic, while real-world pre-call inference cannot supply it.

---

## 9. Known Limitations & Integrity Disclosure

- **Known limitations:**
  - `bank-additional.csv` is a 4,119-row (10%) sample from a Portuguese banking campaign (2008–2010), so macroeconomic indicators (`euribor3m`, `nr.employed`, `emp.var.rate`) reflect historical regimes that can shift over time.
  - Although `Binarizer(threshold=998)` flags `pdays = 999` as a separate binary indicator, the raw `pdays` feature still retains `999` in the scaled numeric branch rather than imputing actual days separately.
  - Features such as `month` and `contact` reflect campaign scheduling choices rather than purely static client attributes.
- **References & AI disclosure:**
  - Dataset citation: Moro, S., Cortez, P., & Rita, P. (2014). *A Data-Driven Approach to Predict the Success of Bank Telemarketing*. Decision Support Systems, 62, 22–31.
  - Built using official `scikit-learn`, `pandas`, `matplotlib`, `joblib`, and `fastapi` documentation.
  - AI assistance was used selectively only where required (such as code structure suggestions, test scaffolding, and documentation formatting); all modeling decisions, implementation details, and test results were verified locally.
