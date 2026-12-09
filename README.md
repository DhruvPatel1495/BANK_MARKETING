# Bank Marketing Subscription Prediction

A pre-call propensity classifier that estimates whether a bank client is likely to subscribe to a term deposit (`y = yes/no`) before a marketing contact is made. The model deliberately excludes post-call information (`duration`) to prevent data leakage and support realistic pre-call predictions.

**Key Results — `Random Forest (Weighted 1:5)`:**
- **5-Fold Stratified CV (Train, `n = 3,295`):** Accuracy = `0.8734` | Precision (`yes`) = `0.4402` | Recall (`yes`) = `0.5543` | F1 (`yes`) = `0.4892` | Avg Precision = `0.4461` | ROC-AUC = `0.7785`
- **Held-Out Test (`n = 824`, `threshold = 0.5`):** Accuracy = `0.8883` | Precision (`yes`) = `0.4891` | Recall (`yes`) = `0.5000` | F1 (`yes`) = `0.4945` | Avg Precision = `0.4379` | ROC-AUC = `0.7746`

---

## 1. System Requirements & Setup

- **Python:** 3.10 or later (verified on Python 3.13.14; no GPU required)
- **Dependencies:** `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `joblib`, `fastapi`, `uvicorn`, `streamlit`, `pytest`, `httpx`

Install the required dependencies from within the `BANK_MARKETING` directory:

```bash
pip install -r requirements.txt
```

---

## 2. Project Structure

```text
BANK_MARKETING/
├── data/
│   └── bank-additional.csv          # UCI subset containing 4,119 rows (semicolon-delimited)
├── figures/
│   ├── class_distribution.png
│   ├── subscription_rate_by_poutcome.png
│   ├── subscription_rate_by_month.png
│   ├── confusion_matrix.png
│   └── precision_recall_curve.png
├── train.py                         # EDA, leakage-safe preprocessing, 5-fold CV, test evaluation, and Joblib export
├── predict.py                       # CLI prediction script (does not require `duration`)
├── app.py                           # Optional FastAPI dashboard (`/`) and `/predict` endpoint
├── streamlit_app.py                 # Optional interactive Streamlit demo UI
├── sample_input.json                # Example customer record with 19 permitted pre-call features
├── test_project.py                  # Verification and validation test suite
├── model.joblib                     # Fitted preprocessing and classifier pipeline
├── cv_comparison.csv                # 5-fold stratified CV comparison table
├── metrics.json                     # Full EDA, CV, held-out test, threshold, and error metrics
├── requirements.txt
└── README.md
```

---

## 3. Exact Commands to Run

### 1. Train, Validate, and Export Artifacts
```bash
python train.py
```

### 2. Generate a Customer Prediction (CLI)
```bash
python predict.py --input sample_input.json
```
Example output:
```json
{
  "prediction": "yes",
  "probability_yes": 0.9568,
  "threshold": 0.5,
  "duration_used": false
}
```
Optional custom probability threshold:
```bash
python predict.py --input sample_input.json --threshold 0.6
```

### 3. Run Verification and Validation Tests
```bash
python -m pytest -v -p no:cacheprovider test_project.py
```

### 4. Launch the Optional FastAPI Dashboard and API
```bash
python -m uvicorn app:app --reload
```
- **`http://127.0.0.1:8000/`** — Interactive dashboard displaying model metrics, visualizations, and a live pre-call prediction form.
- **`http://127.0.0.1:8000/docs`** — Interactive Swagger API documentation for `/health` and `POST /predict`. The prediction endpoint accepts `sample_input.json` without requiring `duration`.

### 5. Launch the Interactive Streamlit Demo UI
```bash
python -m streamlit run streamlit_app.py
```
- Opens a dropdown-driven demo UI with live pre-call scoring, threshold slider, model metrics, EDA charts, and misclassification examples.

---

## 4. Dataset Source and Exploratory Data Analysis (Task 1)

- **Source:** UCI Machine Learning Repository — *Bank Marketing* ([https://archive.ics.uci.edu/dataset/222/bank+marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing)), Moro et al. (2014).
- **Subset used:** `bank-additional.csv` (`4,119` rows, `20` original input fields plus target `y`, semicolon-delimited, with `0` duplicate rows and `0` explicit NaNs).
- **Target imbalance:** `no = 3,668 (89.05%)` and `yes = 451 (10.95%)`.
- **Missing/unknown categorical values:** Represented by `"unknown"` in `default` (`803`, alongside only `1` `"yes"`), `education` (`167`), `housing` (`105`), `loan` (`105`), `job` (`39`), and `marital` (`11`).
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

- **Why `duration` is excluded:** Call duration is only available *after* a call has ended and is directly associated with how long the customer remained engaged. Including it would introduce post-event data leakage and make the model unsuitable for pre-call scoring.
- **Data split:** `80%` training (`3,295` rows; `361` positive) and `20%` held-out testing (`824` rows; `90` positive), stratified by `y` with `random_state=42`. The held-out test set is reserved for the final evaluation and is used only once.
- **Leakage-safe pipeline:** All learned preprocessing steps are fitted within a scikit-learn `Pipeline` using a `ColumnTransformer`:
  - Numeric branch: `SimpleImputer(strategy="median")` + `StandardScaler()`
  - Sentinel branch (`pdays == 999`): `SimpleImputer(strategy="median")` + `Binarizer(threshold=998)` so models cleanly distinguish never-contacted clients from actual days since contact
  - Categorical branch: `SimpleImputer(strategy="constant", fill_value="unknown")` + `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`

---

## 6. Cross-Validation Results & Class Imbalance (Task 3)

The models were evaluated using 5-fold `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` cross-validation on the 80% training split. The comparison results are saved in `cv_comparison.csv`:

| Model | Accuracy | Precision (`yes`) | Recall (`yes`) | F1 (`yes`) | Avg Precision | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dummy (Most Frequent) | 0.8904 | 0.0000 | 0.0000 | 0.0000 | 0.1096 | 0.5000 |
| Logistic Regression (Default) | 0.9026 | 0.6605 | 0.2161 | 0.3230 | 0.4356 | 0.7746 |
| Logistic Regression (Weighted 1:4) | 0.8777 | 0.4529 | 0.5349 | 0.4888 | 0.4321 | 0.7717 |
| Random Forest (Default) | 0.9014 | 0.6550 | 0.2022 | 0.3062 | 0.4521 | 0.7746 |
| **Random Forest (Weighted 1:5)** | **0.8734** | **0.4402** | **0.5543** | **0.4892** | **0.4461** | **0.7785** |

**Effect of class imbalance:** Since approximately 89% of the records belong to the `no` class, unweighted classifiers can achieve high accuracy by favoring `no` predictions (~90.1–90.3% accuracy, but only ~0.20–0.22 recall). Tuning positive class weights (`1:4` for Logistic Regression and `1:5` for Random Forest) gives greater weight to the minority class, lifting recall to `0.5349`–`0.5543` and F1 to `0.4888`–`0.4892` while keeping accuracy around `87.3%`–`87.8%`.

---

## 7. Final Test Evaluation & Error Analysis (Task 4)

**Selected model:** `Random Forest (Weighted 1:5)` (`n_estimators=300`, `max_depth=10`, `min_samples_leaf=5`, `class_weight={0: 1, 1: 5}`, `random_state=42`). It was selected because it achieved the highest 5-fold cross-validation F1 (`0.4892`) and ROC-AUC (`0.7785`) among the evaluated models.

**Held-out test results (`n = 824`, `90` positives, `threshold = 0.5`):**
- **Accuracy:** `0.8883` (vs. Dummy baseline `0.8908`)
- **Precision (`yes`):** `0.4891`
- **Recall (`yes`):** `0.5000` (`45` of `90` subscribers identified)
- **F1 (`yes`):** `0.4945`
- **Average Precision:** `0.4379` (vs. `0.1092` positive-rate baseline)
- **ROC-AUC:** `0.7746`
- **Confusion Matrix (`[[TN, FP], [FN, TP]]`):** `[[687, 47], [45, 45]]`

**Why predicting `no` for every record produces high accuracy but has limited practical value:**
Always predicting `no` achieves `89.08%` test accuracy because `89.08%` of clients did not subscribe. However, it produces `0.00%` recall for the `yes` class, meaning it identifies **zero** potential subscribers and misses every possible conversion.

**Threshold & Outreach Workload Trade-off:**

| Threshold | Predicted `yes` Calls | % of Leads Called | Precision (`yes`) | Recall (`yes`) | F1 (`yes`) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.30 | 185 | 22.45% | 0.3189 | 0.6556 | 0.4291 |
| 0.40 | 124 | 15.05% | 0.4113 | 0.5667 | 0.4766 |
| **0.50** | **92** | **11.17%** | **0.4891** | **0.5000** | **0.4945** |
| 0.60 | 78 | 9.47% | 0.4872 | 0.4222 | 0.4524 |
| 0.70 | 49 | 5.95% | 0.4898 | 0.2667 | 0.3453 |

A lower threshold (for example, `0.30`) captures `65.6%` of subscribers by contacting `22.5%` of all leads (`185` calls), with `31.9%` precision. Higher thresholds (`0.60`–`0.70`) reduce the outreach workload to `49`–`78` calls (`5.9%`–`9.5%` of leads) at ~`48.7%`–`49.0%` precision, which may be preferable when agent capacity is limited.

**Example Misclassifications (from `metrics.json`):**
- **False Positive (`prob_yes = 0.7581`, predicted `yes`, actual `no`):** Age 28, `self-employed`, `university.degree`, contacted in `jun` via `cellular`, favorable macroeconomic environment (`emp.var.rate = -2.9`, `euribor3m = 1.266`, `nr.employed = 5076.2`), `poutcome = nonexistent`, `campaign = 2`. Low interest rates and cellular contact during `jun` strongly resemble subscribing profiles, even though this client did not subscribe.
- **False Negative (`prob_yes = 0.1752`, predicted `no`, actual `yes`):** Age 52, `blue-collar`, contacted in `aug`, high interest/employment regime (`emp.var.rate = 1.4`, `euribor3m = 4.966`, `nr.employed = 5228.1`), `poutcome = nonexistent`. Historically, contacts during high-`euribor3m` / `nonexistent` previous outcome periods convert infrequently, so the model scored this lead low despite the client subscribing.

---

## 8. Special Reasoning Question

> **What is the difference between a feature that is correlated with the target and one that is unavailable at prediction time?**

- A **correlated feature** has a statistical relationship with the target `y`. This relationship can be useful and valid when the feature is genuinely available **before** the prediction is made (for example, `poutcome = success` or `euribor3m` when planning outreach).
- A feature **unavailable at prediction time** (such as `duration`, which is only known after the call ends) may be highly correlated with `y`, **but it cannot be observed before placing the call**. Including it causes **post-event leakage**: offline evaluation may appear artificially strong, while real-world pre-call predictions cannot use that information.

---

## 9. Known Limitations and Integrity Disclosure

- **Known limitations:**
  - `bank-additional.csv` contains 4,119 rows (a 10% sample) from a Portuguese banking campaign conducted between 2008 and 2010. Its macroeconomic indicators (`euribor3m`, `nr.employed`, `emp.var.rate`) therefore reflect historical conditions that may change over time.
  - Although `Binarizer(threshold=998)` identifies `pdays = 999` through a separate binary indicator, the raw `pdays` feature still retains the value `999` in the scaled numeric branch rather than replacing it with a separately imputed number of days.
  - Features such as `month` and `contact` describe campaign scheduling decisions rather than purely static client characteristics.
  - Because post-call `duration` is excluded to avoid leakage, pre-call accuracy naturally plateaus around `89%`–`90%` across linear, random forest, and gradient-boosted models; customers with identical pre-call attributes can still respond differently once the call takes place.
- **References and AI disclosure:**
  - Dataset citation: Moro, S., Cortez, P., & Rita, P. (2014). *A Data-Driven Approach to Predict the Success of Bank Telemarketing*. Decision Support Systems, 62, 22–31.
  - Implementation was informed by the official documentation for `scikit-learn`, `pandas`, `matplotlib`, `joblib`, and `fastapi`.
  - AI assistance was used selectively for tasks such as code-structure suggestions, test scaffolding, and documentation formatting. All modeling decisions, implementation details, and test results were independently verified locally.
