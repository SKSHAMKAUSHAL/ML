# Titanic Survival Prediction — Data Cleaning & ML Preprocessing
> **Week 1 Mini-Project** | Machine Learning & AI Course

## 1. Project Overview & Deliverables
This project implements the complete data preprocessing, cleaning, exploratory visualization, feature encoding, and baseline machine learning workflow on the Titanic dataset (`titanic.csv` / `train.csv`).

- **Raw Dataset**: `891` rows × `12` columns
- **Cleaned Dataset Output**: `cleaned_dataset.csv` (`891` rows × `9` columns, `0` null values)
- **Visualization**: `age_distribution.png` (Histogram & KDE curve after median imputation)
- **Model**: `DecisionTreeClassifier(max_depth=4, random_state=42)` (`titanic_model.joblib`)
- **Evaluation Accuracy**: **78.21%** on stratified test split

---

## 2. Preprocessing & Cleaning Steps

| Feature / Column | Method | Rationale & Result |
| :--- | :--- | :--- |
| `Age` | **Median Imputation** | Imputed `177` missing values with median (`28.00` years) to resist outlier skewness |
| `Embarked` | **Mode Imputation** | Imputed `2` missing values with most frequent port (`'S'`) |
| `Cabin` | **Column Dropped** | Dropped due to extreme sparsity (`687 / 891` nulls, >77% missing) |
| `PassengerId`, `Name`, `Ticket` | **Columns Dropped** | Dropped non-predictive high-cardinality identifiers |
| `Sex` | **Label Encoding** | Binary encoded (`female` = `0`, `male` = `1`) |
| `Embarked` | **One-Hot Encoding** | Encoded with `drop="first"` to prevent multicollinearity (`Embarked_Q`, `Embarked_S`) |

---

## 3. Directory Structure

```text
PRoject1/
│
├── titanic.csv               # Raw Titanic dataset (891 rows)
├── train.csv                 # Dual-compatibility copy of dataset
├── cleaned_dataset.csv       # Final cleaned and encoded dataset (891 x 9)
├── titanic_cleaned.csv       # Mirrored clean dataset
├── age_distribution.png      # Visualization plot (histogram + KDE)
├── titanic_model.joblib      # Serialized Decision Tree classifier
├── titanic_solution.py       # Standalone end-to-end Python script
├── solution_notebook.ipynb   # Executed Jupyter notebook with all outputs
├── project1.ipynb            # Notebook alias with all outputs
└── README.md                 # Project documentation
```

---

## 4. Execution Verification
To run the end-to-end Python script:
```bash
python titanic_solution.py
```
Zero errors, all 6 pipeline steps verified.
