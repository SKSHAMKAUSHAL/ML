# Telecom Customer Churn Prediction — Capstone Presentation

---

## Slide 1: Title & Problem Statement
- **Title:** End-to-End Telecom Customer Churn Prediction & Deployment
- **Problem:** Telecom customer acquisition is expensive; proactively identifying customers likely to churn (`Churn = Yes`) enables targeted retention campaigns.
- **Dataset:** IBM Telco Customer Churn (`7,043` customers, `21` columns, `26.54%` churn rate).

---

## Slide 2: System Architecture (End-to-End Pipeline)
```text
Raw CSV (7,043 rows)
   └─► Deterministic Cleaning (TotalCharges, SeniorCitizen)
          └─► Leak-Free Scikit-learn Pipeline
                 ├─ ColumnTransformer (StandardScaler + OneHotEncoder)
                 └─ Tuned RandomForestClassifier (n_estimators=300, balanced)
                        └─► Joblib Serialization (models/churn_model.joblib)
                               └─► FastAPI + Uvicorn (/predict, /predict/batch, /health)
```

---

## Slide 3: Data Preprocessing & Feature Engineering
- **Missing Values:** `11` whitespace blanks in `TotalCharges` (all `tenure == 0`) set deterministically to `0.0`.
- **Leak-Free Design:** `SimpleImputer`, `StandardScaler` (`3` numeric features), and `OneHotEncoder` (`16` categorical features) wrapped inside a single Scikit-learn `Pipeline` fitted only on `X_train` (`80%` stratified split).
- **Serialization Benefit:** Saving the entire `Pipeline` with `joblib.dump()` guarantees identical preprocessing in training and live API inference.

---

## Slide 4: Model Selection & Evaluation (Reserved Test Set, `n = 1,409`)
| Model | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: |
| Initial Logistic Regression | 0.5043 | 0.7834 | 0.6136 | 0.8415 |
| Tuned Logistic Regression | 0.5078 | **0.7861** | 0.6170 | 0.8410 |
| Initial Random Forest | **0.6277** | 0.4733 | 0.5396 | 0.8208 |
| **Tuned Random Forest (Deployed)** | 0.5370 | 0.7754 | **0.6346** | **0.8437** |

- **Why Tuned Random Forest?** Best overall **F1-Score (`0.6346`)** and **ROC-AUC (`0.8437`)**, catching `77.54%` of actual churners (`290` TP, `84` FN).

---

## Slide 5: FastAPI Deployment & Endpoints
- **`GET /health`:** Reports model readiness, version, and test metrics.
- **`POST /predict`:** Validates single customer JSON via Pydantic (`CustomerFeatures`) and returns:
  - `churn_prediction` (`Yes` / `No`)
  - `churn_probability` (`0.0` – `1.0`)
  - `risk_level` (`Low`, `Medium`, `High`)
- **`POST /predict/batch`:** Batch scoring for up to `500` customers per request.
- **Interactive Docs:** Auto-generated Swagger UI at `/docs`.

---

## Slide 6: Testing & Verification
- **Automated `pytest` Suite (`tests/test_api.py`):**
  - Verifies `/health` readiness.
  - Verifies high-risk vs. low-risk predictions and probability ordering.
  - Verifies `/predict/batch` and `422` validation errors on invalid inputs.

---

## Slide 7: Conclusion & Future Improvements
- **Delivered:** Reproducible training script (`src/train.py`), serialized Joblib pipeline (`models/churn_model.joblib`), FastAPI service (`app/main.py`), automated tests, and documentation.
- **Next Steps:** Probability threshold tuning for campaign ROI, Docker containerization, and drift monitoring on live customer cohorts.
