# Breast Cancer Classification Using Supervised Machine Learning

[![Python Version](https://img.shields.io/badge/python-3.14%2B-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.8.0-orange.svg)](https://scikit-learn.org/)
[![Tests](https://img.shields.io/badge/pytest-57%20passed-brightgreen.svg)](tests/)
[![Security](https://img.shields.io/badge/security-SHA--256%20verified-success.svg)](results/security_audit.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An end-to-end, reproducible, production-grade Machine Learning classification system designed to classify fine-needle aspirate (FNA) breast biopsy samples as either **Malignant** (cancerous) or **Benign** (non-cancerous) using the Wisconsin Diagnostic Breast Cancer (WDBC) dataset and Scikit-Learn.

> ⚠️ **Educational & Clinical Disclaimer:**  
> This project is designed strictly for educational and instructional demonstration. It is **not** a certified medical diagnostic device or clinical decision support system. Predictions or arbitrary user-supplied numbers must never replace professional pathological examination by qualified physicians and oncologists.

---

## Table of Contents
1. [Project Overview](#1-project-overview)
2. [Problem Statement & Clinical Objectives](#2-problem-statement--clinical-objectives)
3. [Dataset Description & Target Mapping](#3-dataset-description--target-mapping)
4. [Technology Stack](#4-technology-stack)
5. [Project Architecture & Directory Structure](#5-project-architecture--directory-structure)
6. [Supervised Learning Algorithms](#6-supervised-learning-algorithms)
7. [Data Preprocessing Methodology](#7-data-preprocessing-methodology)
8. [Training & Testing Workflow](#8-training--testing-workflow)
9. [Evaluation Metrics & Clinical Priority](#9-evaluation-metrics--clinical-priority)
10. [Actual Model Comparison Results](#10-actual-model-comparison-results)
11. [Confusion Matrix Analysis](#11-confusion-matrix-analysis)
12. [Selected Model & Selection Reasoning](#12-selected-model--selection-reasoning)
13. [Installation & Setup](#13-installation--setup)
14. [Execution Guide](#14-execution-guide)
15. [Automated QA & Test Execution](#15-automated-qa--test-execution)
16. [Security & Vulnerability Assessment](#16-security--vulnerability-assessment)
17. [Limitations](#17-limitations)
18. [Future Improvements](#18-future-improvements)

---

## 1. Project Overview
Breast cancer is among the most prevalent cancers worldwide. Early, accurate detection significantly improves patient survival rates. This project implements a modular, leak-free machine learning pipeline that ingests digitized fine needle aspirate (FNA) nuclear morphometry data, preprocesses it defensively, trains four distinct supervised classification algorithms, benchmarks their clinical efficacy with strict prioritization of Malignant Recall, and provides secure model serialization and inference capabilities.

---

## 2. Problem Statement & Clinical Objectives

### The Problem
Given 30 numerical measurements describing characteristics of cell nuclei extracted from a breast mass fine-needle aspirate, map the feature vector:
$$\mathbf{x} \in \mathbb{R}^{30} \to y \in \{\text{Malignant (0)}, \text{Benign (1)}\}$$

### The Clinical Asymmetry of Errors
Standard machine learning projects often optimize purely for overall accuracy. In an oncological setting, diagnostic errors have radically different costs:
1. **False Negative (FN — Type II Error):** Diagnosing a patient with malignant cancer as "Benign". The patient is sent home without urgent intervention, allowing the cancer to metastasize unchecked. **This is a catastrophic clinical failure.**
2. **False Positive (FP — Type I Error):** Diagnosing a benign cyst or fibroadenoma as "Malignant". The patient experiences acute anxiety and undergoes secondary confirmatory biopsy, but life is not immediately endangered.

### Core Objectives
- Maximize **Malignant Recall (Sensitivity)**: $\frac{\text{TP}}{\text{TP} + \text{FN}}$ where $\text{pos\_label}=0$.
- Prevent **Data Leakage**: Ensure scalers and imputers are strictly fit on in-fold training data.
- Benchmark across **4 distinct paradigms**: Linear, Tree-based, Ensemble, and Distance-based instance learning.
- Enforce **Application Security**: SHA-256 model checksums, path traversal boundaries, and defensive input sanitization.

---

## 3. Dataset Description & Target Mapping

The system utilizes the built-in **Wisconsin Diagnostic Breast Cancer (WDBC)** dataset via `sklearn.datasets.load_breast_cancer(as_frame=True)`.

- **Total Observations:** $569$ samples
- **Features:** $30$ continuous numerical measurements (`float64`)
- **Missing Values:** $0$ in the raw benchmark
- **Target Encoding & Mapping:**
  - `0` $\rightarrow$ **Malignant** ($212$ samples, $37.26\%$)
  - `1` $\rightarrow$ **Benign** ($357$ samples, $62.74\%$)

### Feature Space Definition
Features are derived from 10 underlying morphological characteristics of cell nuclei:
1. `radius` (mean of distances from center to perimeter)
2. `texture` (standard deviation of gray-scale values)
3. `perimeter`
4. `area`
5. `smoothness` (local variation in radius lengths)
6. `compactness` ($\frac{\text{perimeter}^2}{\text{area}} - 1.0$)
7. `concavity` (severity of concave portions of contour)
8. `concave points` (number of concave portions)
9. `symmetry`
10. `fractal dimension` ("coastline approximation" $- 1$)

Each characteristic is represented by 3 statistical metrics across the biopsy sample:
- **Mean** (features 0–9)
- **Standard Error (SE)** (features 10–19)
- **"Worst" / Largest** (mean of the three largest values, features 20–29)
$$10 \times 3 = 30 \text{ numerical features}$$

---

## 4. Technology Stack
- **Language:** Python 3.14.2 (compatible with Python 3.10+)
- **Core ML Framework:** Scikit-Learn 1.8.0
- **Data Manipulation:** NumPy 2.4.4, Pandas 3.0.2
- **Data Visualization:** Matplotlib 3.11.1, Seaborn 0.13.2
- **Artifact Serialization:** Joblib 1.5.3 (reinforced with SHA-256 integrity verification)
- **Testing Framework:** Pytest 9.1.1 (57 automated tests)
- **Security & Quality:** AST-based SAST Scanner, PyPA Dependency Auditing

---

## 5. Project Architecture & Directory Structure

```text
breast-cancer-classification/
│
├── src/
│   └── breast_cancer_classifier/
│       ├── __init__.py           # Package versioning & exports
│       ├── config.py             # Global constants, paths, random seeds, label maps
│       ├── data_loader.py        # Ingestion, schema validation & data summaries
│       ├── preprocessing.py      # Stratified 80/20 split, leak-free pipeline constructors
│       ├── models.py             # 4 algorithm pipeline factories (LR, DT, RF, KNN)
│       ├── training.py           # 5-fold stratified CV on train set, execution timing
│       ├── evaluation.py         # pos_label=0 metrics, clinical confusion matrices
│       ├── reporting.py          # Tabular CSV export, ROC curves, multi-panel matrix charts
│       ├── artifacts.py          # Secure joblib serialization, SHA-256 tamper verification
│       ├── inference.py          # Defensive input validation (NaN, Inf, shape), probability predictions
│       └── eda.py                # Exploratory data visualization generators
│
├── tests/                        # 57-test automated QA regression suite
│   ├── test_smoke.py             # Environment & configuration sanity
│   ├── test_data_loader.py       # Data integrity, schema, type validation
│   ├── test_preprocessing.py     # Leakage assertions, stratification, defensive imputation
│   ├── test_models.py            # Pipeline hyperparameters & interface validation
│   ├── test_training.py          # 5-fold CV scoring, failure isolation without fake results
│   ├── test_evaluation.py        # Strict pos_label=0 validation, model selection logic
│   ├── test_artifacts.py         # Serialization round-trip, SHA-256 tamper detection
│   ├── test_inference.py         # Single & batch inference, probability calibration
│   ├── test_input_validation.py  # Rejection of NaN, Inf, dimension mismatch, oversized batch
│   ├── test_eda.py               # Image generation validation
│   └── test_integration.py      # Full lifecycle integration test in tmp_path
│
├── models/                       # Saved model artifacts & verification metadata
│   ├── .gitkeep
│   ├── logistic_regression.joblib
│   └── logistic_regression_metadata.json
│
├── results/                      # Generated evaluation artifacts & visual charts
│   ├── .gitkeep
│   ├── model_comparison.csv
│   ├── confusion_matrices.png
│   ├── accuracy_comparison.png
│   ├── precision_recall_f1_comparison.png
│   ├── roc_curves.png
│   ├── class_distribution.png
│   ├── feature_distributions.png
│   ├── correlation_heatmap.png
│   └── security_audit.md
│
├── notebooks/                    # Interactive EDA notebook
│   └── exploration.ipynb
│
├── scripts/                      # Developer utility scripts
│   ├── lint_check.py             # Syntax & AST compilation verifier
│   └── security_scanner.py       # AST-based SAST security scanner
│
├── main.py                       # CLI execution entry point
├── requirements.txt              # Pinned dependencies
├── pytest.ini                    # Pytest test runner configuration
├── .gitignore                    # Exclusion rules
└── README.md                     # Comprehensive documentation
```

---

## 6. Supervised Learning Algorithms

All four models are wrapped in Scikit-Learn `Pipeline` instances to maintain a uniform API (`.fit()`, `.predict()`, `.predict_proba()`):

### 1. Logistic Regression
- **Mechanism:** Models the log-odds of malignancy as a linear hyper-plane:
  $$P(Y=1 \mid \mathbf{x}) = \frac{1}{1 + e^{-(\mathbf{w}^T \mathbf{x} + b)}}$$
- **Regularization:** $L_2$ ridge penalty with `C=1.0`, `solver='lbfgs'`, `max_iter=5000`.
- **Scaling:** **Requires `StandardScaler`**. The $L_2$ weight penalty assumes equal feature variances; unscaled features distort coefficient optimization.

### 2. Decision Tree Classifier
- **Mechanism:** Hierarchically splits features to minimize Gini Impurity:
  $$I_G(t) = 1 - \sum_{k=0}^1 p(k \mid t)^2$$
- **Regularization:** Constrained with `max_depth=5`, `min_samples_split=5`, `min_samples_leaf=2` to curb variance and prevent overfitting.
- **Scaling:** **Passthrough (No scaling)**. Tree splits depend purely on monotonic value ordering ($x_j \le \theta$). Scaling does not affect split positions.

### 3. Random Forest Classifier
- **Mechanism:** Bagging ensemble of $B=300$ de-correlated decision trees with random feature sub-selection at each node ($m = \lfloor\sqrt{30}\rfloor = 5$). Aggregates predictions via soft probability voting:
  $$\hat{P}(Y=c \mid \mathbf{x}) = \frac{1}{B} \sum_{b=1}^B P_b(Y=c \mid \mathbf{x})$$
- **Configuration:** `n_estimators=300`, `max_depth=8`, `random_state=42`, `n_jobs=-1`.
- **Scaling:** **Passthrough (No scaling)**.

### 4. K-Nearest Neighbors (KNN)
- **Mechanism:** Non-parametric instance-based learner. Finds the $k=5$ closest training exemplars using Euclidean distance:
  $$d(\mathbf{x}, \mathbf{z}) = \sqrt{\sum_{j=1}^{30} (x_j - z_j)^2}$$
  Applies distance-weighted voting ($w_i = 1 / d(\mathbf{x}, \mathbf{x}_i)$).
- **Scaling:** **Strictly requires `StandardScaler`**. Without scaling, `mean area` (up to 2500) completely dominates `mean smoothness` (around 0.1), blinding distance calculations to smaller features.

---

## 7. Data Preprocessing Methodology

1. **Stratified Split (80/20):**
   - Natural class proportions ($37.26\%$ Malignant, $62.74\%$ Benign) are preserved across both partitions ($37.36\%$ train vs $36.84\%$ test), eliminating sampling bias.
2. **Defensive Imputation:**
   - Although the benchmark contains 0 missing entries, real-world deployment can encounter corrupted inputs. A `SimpleImputer(strategy='median')` is placed as Step 1 in every pipeline.
3. **Selective Standardization:**
   - Applied via `StandardScaler()` only to Logistic Regression and KNN. Trees receive passthrough treatment.
4. **Data Leakage Immunity:**
   - Preprocessing transformers are fit exclusively on training data during `pipeline.fit(X_train, y_train)`. Test and inference data are transformed using the frozen training parameters $\mu_{\text{train}}, \sigma_{\text{train}}$.
5. **No Synthetic Oversampling (SMOTE):**
   - The $63:37$ class ratio is mild and well-supported. Interpolating synthetic cell morphology risks fabricating non-physiological biological profiles.

---

## 8. Training & Testing Workflow

```mermaid
flowchart TD
    RAW[Breast Cancer Dataset: 569 Samples] --> SPLIT[Stratified 80/20 Partitioning]
    
    subgraph Development Partition
        SPLIT -->|80% / 455 Samples| TRAIN[Training Set]
        TRAIN --> CV[5-Fold Stratified Cross-Validation]
        CV --> FIT[Fit Pipelines on Full Train Partition]
    end

    subgraph Independent Evaluation
        SPLIT -->|20% / 114 Samples| TEST[Holdout Test Set]
        FIT --> PREDICT[Generate Test Set Predictions]
        TEST --> EVAL[Evaluate Metrics pos_label=0]
        PREDICT --> EVAL
    end

    EVAL --> RANK[Rank on Malignant Recall -> F1 -> Precision]
    RANK --> PERSIST[Serialize Winning Model + SHA-256 Checksum]
    PERSIST --> INFER[Runtime Verification Inference]
```

---

## 9. Evaluation Metrics & Clinical Priority

Metrics are evaluated on the holdout test set with **Malignant** defined as the positive class (`pos_label=0`):

- **Malignant Recall (Primary Metric):**
  $$\text{Recall} = \frac{\text{True Malignant}}{\text{True Malignant} + \text{False Benign (FN)}}$$
- **Malignant Precision:**
  $$\text{Precision} = \frac{\text{True Malignant}}{\text{True Malignant} + \text{False Malignant (FP)}}$$
- **Malignant $F_1$-Score:**
  $$F_1 = 2 \cdot \frac{\text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$$
- **ROC-AUC (Malignant Discrimination):**
  Constructed by mapping ground truth to $\mathbb{I}(y = 0)$ and scoring model probability column $P(Y=0)$.

---

## 10. Actual Model Comparison Results

Measured results on the **Holdout Test Set ($N=114$ samples)**:

| Rank | Model Pipeline | Malignant Recall (`pos_label=0`) | Malignant $F_1$ | Malignant Precision | Test Accuracy | ROC-AUC | False Negatives (FN) | False Positives (FP) | Fit Time (s) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 🥇 **1** | **Logistic Regression** | **0.9762** | **0.9762** | **0.9762** | **0.9825** | **0.9954** | **1** | **1** | **0.0144 s** |
| 2 | **Decision Tree** | 0.9524 | 0.8791 | 0.8163 | 0.9035 | 0.9377 | 2 | 9 | 0.0129 s |
| 3 | **K-Nearest Neighbors** | 0.9286 | 0.9398 | 0.9512 | 0.9561 | 0.9795 | 3 | 2 | 0.0309 s |
| 4 | **Random Forest** | 0.9286 | 0.9286 | 0.9286 | 0.9474 | 0.9931 | 3 | 3 | 0.7463 s |

*(Recorded in [`results/model_comparison.csv`](file:///c:/Users/sksha/OneDrive/Desktop/Yuva/Project2/results/model_comparison.csv))*

---

## 11. Confusion Matrix Analysis

A $2 \times 2$ confusion matrix with labels `[0, 1]` is formatted as:
```text
                  Predicted Malignant (0)    Predicted Benign (1)
True Malignant (0)       TP (True Malignant)        FN (False Benign / Missed Cancer)
True Benign (1)          FP (False Alarm)           TN (True Benign)
```

### Breakdown on 114 Test Samples (42 Malignant, 72 Benign):
1. **Logistic Regression:**
   - $\text{TP} = 41$, $\mathbf{\text{FN} = 1}$, $\text{FP} = 1$, $\text{TN} = 71$
   - Only 1 cancerous biopsy was missed out of 42.
2. **Decision Tree:**
   - $\text{TP} = 40$, $\text{FN} = 2$, $\text{FP} = 9$, $\text{TN} = 63$
   - High False Positive rate (9 benign samples called malignant).
3. **Random Forest:**
   - $\text{TP} = 39$, $\mathbf{\text{FN} = 3}$, $\text{FP} = 3$, $\text{TN} = 69$
   - Missed 3 cancerous biopsies.
4. **K-Nearest Neighbors:**
   - $\text{TP} = 39$, $\mathbf{\text{FN} = 3}$, $\text{FP} = 2$, $\text{TN} = 70$
   - Missed 3 cancerous biopsies.

*(The 4-panel visual confusion matrix is rendered in [`results/confusion_matrices.png`](file:///c:/Users/sksha/OneDrive/Desktop/Yuva/Project2/results/confusion_matrices.png))*

---

## 12. Selected Model & Selection Reasoning

### Winning Candidate: **Logistic Regression** (`StandardScaler` + $L_2$ Regularization)

**Selection Justification:**
1. **Clinical Safety:** Achieved the highest sensitivity ($\text{Recall} = 0.9762$), missing only $1$ patient case ($\text{FN}=1$), whereas Random Forest missed $3$ cases.
2. **Balanced Performance:** Tied for the highest precision ($0.9762$) and highest $F_1$-score ($0.9762$).
3. **Resistance to Overfitting:** The high correlation between `radius`, `perimeter`, and `area` ($r > 0.98$) is managed effectively by $L_2$ shrinkage, whereas unconstrained non-linear trees are more prone to variance on a 569-sample dataset.
4. **Computational Efficiency:** Trains in $\approx 0.014$ seconds, 50x faster than Random Forest.

---

## 13. Installation & Setup

### Prerequisites
- Python 3.10+ (Tested on Python 3.14.2)
- Operating System: Windows, macOS, or Linux

### Setup Instructions
```bash
# 1. Create a dedicated virtual environment
python -m venv .venv

# 2. Activate virtual environment
# Windows (PowerShell):
.\.venv\Scripts\activate
# Linux / macOS:
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## 14. Execution Guide

### Run Complete End-to-End Pipeline
```bash
python main.py
```
This single command executes data loading, validation, stratified splitting, cross-validation, model training, test set evaluation, report export to `results/`, artifact persistence to `models/`, and single-sample verification inference.

### Run Exploratory Data Analysis (EDA) Plots
```bash
python src/breast_cancer_classifier/eda.py
```

### Run Static Code Quality & Syntax Check
```bash
python scripts/lint_check.py
```

### Run SAST Security Vulnerability Scanner
```bash
python scripts/security_scanner.py
```

### Interactive Prediction via Python API
```python
from breast_cancer_classifier.inference import predict_single

# Pass a 30-element list or numpy array
sample = [17.99, 10.38, 122.8, 1001.0, 0.1184, 0.2776, 0.3001, 0.1471, 0.2419, 0.07871,
          1.095, 0.9053, 8.589, 153.4, 0.006399, 0.04904, 0.05373, 0.01587, 0.03003, 0.006193,
          25.38, 17.33, 184.6, 2019.0, 0.1622, 0.6656, 0.7119, 0.2654, 0.4601, 0.1189]

result = predict_single("models/logistic_regression.joblib", sample)
print(f"Predicted Diagnosis: {result['predicted_label']}")
print(f"Probabilities      : {result['probabilities']}")
print(f"Confidence         : {result['confidence'] * 100:.2f}%")
```

---

## 15. Automated QA & Test Execution

Run the complete 57-test automated test suite:
```bash
python -m pytest -v
```

### Test Suite Distribution (100% Pass Rate):
- `tests/test_smoke.py`: Environment sanity, constants, package imports (3 tests).
- `tests/test_data_loader.py`: Dataset loading, schema validation, dimensions, labels (12 tests).
- `tests/test_preprocessing.py`: Splitting, stratification, scaler isolation, leak prevention (9 tests).
- `tests/test_models.py`: Pipeline configurations, hyperparameters, interfaces (6 tests).
- `tests/test_training.py`: 5-fold CV, timing, failure isolation without fake data (4 tests).
- `tests/test_evaluation.py`: pos_label=0 metrics, ROC-AUC, edge-case zero divisions (6 tests).
- `tests/test_artifacts.py`: Serialization round-trip, SHA-256 tamper-detection, path traversal (4 tests).
- `tests/test_inference.py`: Single and batch predictions, confidence calibration (2 tests).
- `tests/test_input_validation.py`: Rejection of NaN, Inf, non-numeric, wrong shape, oversized batch (9 tests).
- `tests/test_eda.py`: Plot generation integrity (1 test).
- `tests/test_integration.py`: End-to-end pipeline execution in temporary directory (1 test).

---

## 16. Security & Vulnerability Assessment

A full security review was completed ([`results/security_audit.md`](file:///c:/Users/sksha/OneDrive/Desktop/Yuva/Project2/results/security_audit.md)):
1. **Tamper-Evident Models:** Every `.joblib` model is accompanied by a JSON file containing an **SHA-256 digest**. Modifying even 1 byte triggers an `Integrity Error` on deserialization.
2. **Path Traversal Protection:** All filesystem operations are locked to designated project directories using canonical resolution (`Path.resolve()`).
3. **Defensive Input Validation:** Inputs are checked for dimension ($\equiv 30$), finiteness, and batch bounds ($N \le 10,000$) to prevent crashes and DoS memory exhaustion.
4. **Privacy:** The WDBC dataset contains zero PII/PHI. Real patient data is never collected or persisted.

---

## 17. Limitations
1. **Historical Dataset:** The Wisconsin dataset dates from the 1990s and represents a single clinical center. It does not encompass contemporary imaging technologies or demographic diversity.
2. **Sample Size:** 569 samples is modest for modern machine learning, which limits complex feature interaction modeling.
3. **Pickle Boundary:** Standard Joblib serialization is safe only in trusted environments. Zero-trust production systems should transition to non-executable ONNX models.
4. **Non-Diagnostic:** Not approved by medical regulatory authorities (FDA, EMA).

---

## 18. Future Improvements
1. **Format Portability:** Export the winning pipeline to **ONNX** (`skl2onnx`) for cross-platform, non-pickle inference.
2. **Threshold Tuning:** Calibrate decision thresholds using cost-sensitive learning to push Malignant Recall to $100\%$.
3. **Feature Selection:** Implement Recursive Feature Elimination (RFE) to eliminate redundant collinear variables (e.g., dropping perimeter and area in favor of radius).
4. **Web UI:** Build a local Streamlit dashboard with interactive sliders for real-time risk assessment visualization.
