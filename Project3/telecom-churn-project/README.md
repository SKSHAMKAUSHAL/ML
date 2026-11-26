# Telecom Customer Segmentation & Churn Prediction

## Project Description
This educational machine learning project solves two separate problems for a fictional telecommunications company using the IBM Telco Customer Churn dataset:
1. **Customer Segmentation (Unsupervised Learning):** Discovering customer segments using K-Means, Agglomerative Hierarchical Clustering, and PCA without using `Churn` labels.
2. **Customer Churn Prediction (Supervised Learning):** Predicting customer churn (`Churn` = Yes/No) using leak-free Scikit-learn `Pipeline`s, 5-fold `StratifiedKFold` cross-validation, Logistic Regression, Random Forest, and `GridSearchCV`.

## Dataset Source
- **Dataset:** IBM Telco Customer Churn Sample Dataset (`7,043` rows, `21` columns)
- **Download URL:** https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv
- **Local File:** `data/raw/Telco-Customer-Churn.csv` (kept unmodified)

## Technology Stack
- Python 3.14
- Pandas, NumPy
- Matplotlib, Seaborn
- Scikit-learn, SciPy, Joblib
- FastAPI, Uvicorn, Pydantic, Pytest
- Jupyter Notebook, `python-docx`

## Folder Structure
```text
telecom-churn-project/
├── app/
│   ├── main.py
│   └── schemas.py
├── data/
│   └── raw/
│       └── Telco-Customer-Churn.csv
├── models/
│   ├── churn_model.joblib
│   └── model_metadata.json
├── notebooks/
│   └── week3_telco_churn.ipynb
├── outputs/
│   └── figures/
│       ├── 01_churn_distribution.png ... 18_model_comparison_metrics.png
├── reports/
│   ├── model_evaluation_report.md
│   ├── presentation_slides.md
│   └── Telecom_Customer_Segmentation_and_Churn_Prediction_Report.docx
├── src/
│   └── train.py
├── tests/
│   └── test_api.py
├── requirements.txt
└── README.md
```

## Installation Instructions
```bash
cd telecom-churn-project
pip install -r requirements.txt
```

## End-to-End Training & FastAPI Deployment

### 1. Train and Serialize the Model (`Joblib`)
```bash
python src/train.py
```
This saves the trained preprocessing + Tuned Random Forest pipeline to `models/churn_model.joblib` and evaluation metadata to `models/model_metadata.json`.

### 2. Start the FastAPI Prediction Server
```bash
uvicorn app.main:app --reload
```
- Interactive Swagger UI: `http://127.0.0.1:8000/docs`
- Health Check: `GET http://127.0.0.1:8000/health`
- Single Prediction: `POST http://127.0.0.1:8000/predict`
- Batch Prediction: `POST http://127.0.0.1:8000/predict/batch`

### 3. Run Automated API Tests
```bash
pip install -r requirements-dev.txt
python -m pytest -v
```

### 4. Deploy on Render
Use the included `render.yaml` (or configure a Render Web Service manually):
- **Build Command:** `pip install -r requirements.txt && python src/train.py`
- **Start Command:** `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
- **Health Check Path:** `/health`

## How to Run the Notebook
Launch Jupyter and execute `notebooks/week3_telco_churn.ipynb` from top to bottom:
```bash
jupyter notebook notebooks/week3_telco_churn.ipynb
```

## Key Findings (Observed Experimental Results)
- **Data Quality:** `0` duplicate rows or IDs; `TotalCharges` contained `11` whitespace blanks, all belonging to `tenure == 0` customers. `Churn` is imbalanced (`73.46%` No, `26.54%` Yes).
- **Customer Segmentation ($K=3$):**
  - **Cluster 0 (`21.67%`):** Phone-only / No internet, `$21.08` avg monthly charges, **`7.40%`** post-hoc churn.
  - **Cluster 1 (`33.08%`):** Long-tenure (`56.92` mo), high-spend (`$89.16`/mo), long-term contracts, **`15.15%`** post-hoc churn.
  - **Cluster 2 (`45.25%`):** Short-tenure (`15.29` mo), `87.01%` month-to-month contracts, `49.29%` electronic check, **`44.02%`** post-hoc churn.
  - K-Means (`Silhouette = 0.2498`) and Ward Agglomerative Clustering (`Silhouette = 0.2227`) showed strong agreement (`ARI = 0.7016` full; `0.8018` on `n=2,000` sample).
- **PCA Visualization:** `PC1` (`28.57%`) + `PC2` (`18.92%`) retain `47.49%` of the 46D variance.
- **Churn Prediction (Reserved Test Set, `n=1,409`):**
  - **Tuned Random Forest** (`n_estimators=300`, `min_samples_leaf=10`, `class_weight='balanced'`) achieved the best **F1-score (`0.6346`)** and **ROC-AUC (`0.8437`)**, with **`77.54%` Recall** (`290` TP, `84` FN).
  - **Tuned Logistic Regression** (`C=0.1`, `solver='liblinear'`, `class_weight='balanced'`) achieved **`78.61%` Recall**, **`0.6170` F1-score**, and **`0.8410` ROC-AUC**.
