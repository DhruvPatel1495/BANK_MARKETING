# Bank Marketing Subscription Prediction

A pre-call propensity classifier that estimates whether a bank client is likely to subscribe to a term deposit (`y = yes/no`) before a marketing contact is made. The model deliberately excludes post-call information (`duration`) to prevent data leakage and support realistic pre-call predictions.

**Key Results — `Random Forest (Balanced)`:**
- **5-Fold Stratified CV (Train, `n = 3,295`):** F1 (`yes`) = `0.4770` | Recall (`yes`) = `0.5903` | Avg Precision = `0.4470` | ROC-AUC = `0.7789`
- **Held-Out Test (`n = 824`, `threshold = 0.5`):** Accuracy = `0.8629` | Precision (`yes`) = `0.4080` | Recall (`yes`) = `0.5667` | F1 (`yes`) = `0.4744` | Avg Precision = `0.4348` | ROC-AUC = `0.7708`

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
  "probability_yes": 0.965,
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
| Logistic Regression (Balanced) | 0.8170 | 0.3258 | 0.6207 | 0.4266 | 0.4300 | 0.7713 |
| Random Forest (Default) | 0.9014 | 0.6550 | 0.2022 | 0.3062 | 0.4521 | 0.7746 |
| **Random Forest (Balanced)** | **0.8583** | **0.4013** | **0.5903** | **0.4770** | **0.4470** | **0.7789** |

**Effect of class imbalance:** Since approximately 89% of the records belong to the `no` class, unweighted classifiers can achieve high accuracy by favoring `no` predictions. However, this comes at the cost of low subscriber recall (~90.1–90.3% accuracy but only ~0.20–0.22 recall). Using `class_weight="balanced"` gives greater weight to the minority class, improving recall to `0.5903`–`0.6207` and substantially increasing F1.

---

## 7. Final Test Evaluation & Error Analysis (Task 4)

**Selected model:** `Random Forest (Balanced)` (`n_estimators=300`, `max_depth=10`, `min_samples_leaf=5`, `class_weight="balanced"`, `random_state=42`). It was selected because it achieved the highest 5-fold cross-validation F1 (`0.4770`) and ROC-AUC (`0.7789`) among the evaluated models.

**Held-out test results (`n = 824`, `90` positives, `threshold = 0.5`):**
- **Accuracy:** `0.8629` (vs. Dummy baseline `0.8908`)
- **Precision (`yes`):** `0.4080`
- **Recall (`yes`):** `0.5667` (`51` of `90` subscribers identified)
- **F1 (`yes`):** `0.4744`
- **Average Precision:** `0.4348` (vs. `0.1092` positive-rate baseline)
- **ROC-AUC:** `0.7708`
- **Confusion Matrix (`[[TN, FP], [FN, TP]]`):** `[[660, 74], [39, 51]]`

**Why predicting `no` for every record produces high accuracy but has limited practical value:**
Always predicting `no` achieves `89.08%` test accuracy because `89.08%` of clients did not subscribe. However, it produces `0.00%` recall for the `yes` class, meaning it identifies **zero** potential subscribers and misses every possible conversion.

**Threshold & Outreach Workload Trade-off:**

| Threshold | Predicted `yes` Calls | % of Leads Called | Precision (`yes`) | Recall (`yes`) | F1 (`yes`) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.30 | 395 | 47.94% | 0.1772 | 0.7778 | 0.2887 |
| 0.40 | 179 | 21.72% | 0.3240 | 0.6444 | 0.4312 |
| **0.50** | **125** | **15.17%** | **0.4080** | **0.5667** | **0.4744** |
| 0.60 | 90 | 10.92% | 0.4778 | 0.4778 | 0.4778 |
| 0.70 | 75 | 9.10% | 0.4933 | 0.4111 | 0.4485 |

A lower threshold (for example, `0.30`) captures `77.8%` of subscribers but requires contacting `47.9%` of all leads (`395` calls), with `17.7%` precision. Higher thresholds (`0.60`–`0.70`) reduce the outreach workload to `75`–`90` calls (`9.1%`–`10.9%` of leads) and improve precision to `47.8%`–`49.3%`, which may be preferable when agent capacity is limited.

**Example Misclassifications (from `metrics.json`):**
- **False Positive (`prob_yes = 0.5379`, predicted `yes`, actual `no`):** Age 59, `retired`, contacted in `apr`, favorable macroeconomic environment (`emp.var.rate = -1.8`, `euribor3m = 1.453`), `poutcome = nonexistent`, `campaign = 4`. Age and macroeconomic regime look similar to converting clients, even though four campaign contacts did not convert.
- **False Negative (`prob_yes = 0.2642`, predicted `no`, actual `yes`):** Age 52, `blue-collar`, contacted in `aug`, high interest/employment regime (`emp.var.rate = 1.4`, `euribor3m = 4.966`, `nr.employed = 5228.1`), `poutcome = nonexistent`. Historically, contacts during high-`euribor3m` / `nonexistent` previous outcome periods convert infrequently, so the model scored this lead low despite the client subscribing.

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
- **References and AI disclosure:**
  - Dataset citation: Moro, S., Cortez, P., & Rita, P. (2014). *A Data-Driven Approach to Predict the Success of Bank Telemarketing*. Decision Support Systems, 62, 22–31.
  - Implementation was informed by the official documentation for `scikit-learn`, `pandas`, `matplotlib`, `joblib`, and `fastapi`.
  - AI assistance was used selectively for tasks such as code-structure suggestions, test scaffolding, and documentation formatting. All modeling decisions, implementation details, and test results were independently verified locally.
