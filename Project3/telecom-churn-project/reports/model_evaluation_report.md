# Telecom Customer Segmentation & Churn Prediction Using Unsupervised and Supervised Machine Learning

**Project Evaluation Report**

---

## 1. Abstract
This project investigates two distinct machine learning problems on the public IBM Telco Customer Churn dataset (`7,043` customers, `21` original columns): (1) **Customer Segmentation** via unsupervised learning (K-Means, Agglomerative Hierarchical Clustering, and PCA visualization) without using target labels, and (2) **Customer Churn Prediction** via leak-free supervised learning pipelines (Logistic Regression and Random Forest) evaluated with 5-fold `StratifiedKFold` cross-validation and `GridSearchCV`.

Unsupervised clustering identified three distinct customer segments ($K=3$, K-Means Silhouette Score `0.2498`, Adjusted Rand Index `0.7016` vs. Ward Agglomerative Clustering), whose post-hoc churn rates ranged from `7.40%` (phone-only loyalists) to `44.02%` (short-tenure month-to-month internet customers). In supervised classification on the 20% stratified test set (`1,409` customers), **Tuned Random Forest** (`n_estimators=300`, `min_samples_leaf=10`, `class_weight='balanced'`) achieved the highest overall **F1-score (`0.6346`)** and **ROC-AUC (`0.8437`)** with **`77.54%` Recall**, outperforming untuned Random Forest (`F1 = 0.5396`, `Recall = 47.33%`) and Tuned Logistic Regression (`F1 = 0.6170`, `ROC-AUC = 0.8410`, `Recall = 78.61%`).

---

## 2. Problem Statement
A fictional telecommunications company wants to better understand its customer base and proactively identify customers likely to leave its services:
- **Problem A — Customer Segmentation (Unsupervised):** Group customers by demographics, subscriptions, account tenure, and billing behaviour without using `Churn`.
- **Problem B — Customer Churn Prediction (Supervised):** Predict whether a customer has churned (`Churn` = `Yes`/`No`) using available customer attributes.

---

## 3. Dataset Description and Source
- **Dataset:** IBM Telco Customer Churn Sample Dataset
- **Source URL:** `https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv`
- **Local File:** `data/raw/Telco-Customer-Churn.csv` (kept unmodified)
- **Dimensions:** `7,043` customer records and `21` columns (`0` duplicate rows, `0` duplicate `customerID`s).
- **Target Variable:** `Churn` (`No`: `5,174` / `73.46%`; `Yes`: `1,869` / `26.54%`).
- **Key Features:** `customerID` (excluded from modeling), `gender`, `SeniorCitizen`, `Partner`, `Dependents`, `tenure`, `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`, `Contract`, `PaperlessBilling`, `PaymentMethod`, `MonthlyCharges`, and `TotalCharges`.

---

## 4. Objectives
- Perform thorough Exploratory Data Analysis (EDA) and data quality verification.
- Build reproducible, leak-free preprocessing pipelines separating numeric (`StandardScaler`) and categorical (`OneHotEncoder`) features.
- Implement K-Means and Agglomerative Hierarchical Clustering, evaluate with the Elbow method, Dendrogram, and Silhouette Score, and profile segments.
- Apply PCA to project the 46-dimensional feature space into 2D for cluster visualization while documenting information loss.
- Train and evaluate Logistic Regression and Random Forest classifiers using an 80:20 stratified split, 5-fold `StratifiedKFold` CV, Confusion Matrices, Precision, Recall, F1-score, ROC curves, ROC-AUC, and `GridSearchCV`.

---

## 5. Tools and Technologies
- **Language:** Python 3.14
- **Data & Numerics:** Pandas, NumPy
- **Visualization:** Matplotlib, Seaborn
- **Machine Learning:** Scikit-learn (`ColumnTransformer`, `Pipeline`, `SimpleImputer`, `StandardScaler`, `OneHotEncoder`, `KMeans`, `AgglomerativeClustering`, `PCA`, `LogisticRegression`, `RandomForestClassifier`, `StratifiedKFold`, `GridSearchCV`)
- **Hierarchical Dendrogram:** SciPy (`scipy.cluster.hierarchy.linkage`, `dendrogram`)
- **Environment:** Jupyter Notebook (`notebooks/week3_telco_churn.ipynb`)

---

## 6. Data Preprocessing
1. **`TotalCharges` Investigation & Cleaning:** `TotalCharges` was stored as `object` (text) because `11` rows contained whitespace strings (`' '`). Inspection showed all `11` rows had `tenure == 0`. `TotalCharges` was converted to numeric and `tenure == 0` blanks were set to `0.0` (a deterministic rule using no test-set statistics).
2. **Feature Separation:**
   - **Excluded from modeling:** `customerID` (identifier); `Churn` (strictly excluded from clustering, used as binary `1/0` target only in classification).
   - **Numeric features (`3`):** `tenure`, `MonthlyCharges`, `TotalCharges` -> `SimpleImputer(strategy='median')` + `StandardScaler()`.
   - **Categorical features (`16`, including `SeniorCitizen` mapped to `No`/`Yes`):** -> `SimpleImputer(strategy='most_frequent')` + `OneHotEncoder(handle_unknown='ignore', sparse_output=False)`.
3. **Transformed Feature Space:** `46` features (`7,043 x 46` for clustering; fitted strictly inside `Pipeline`s on `X_train` for classification).

---

## 7. Exploratory Data Analysis (EDA)
Key observed patterns from Part 1 visualizations:
- **Class Imbalance:** `73.46%` `No` vs. `26.54%` `Yes` ([01_churn_distribution.png](../outputs/figures/01_churn_distribution.png)).
- **Tenure & Monthly Charges:** Tenure spans `0` to `72` months (median `29`, mean `32.37`); MonthlyCharges spans `$18.25` to `$118.75` (mean `$64.76`) ([02_tenure_distribution.png](../outputs/figures/02_tenure_distribution.png), [03_monthly_charges_distribution.png](../outputs/figures/03_monthly_charges_distribution.png)).
- **Contracts & Payments:** Month-to-month contracts and Electronic check payments are the most common categories ([04_contract_distribution.png](../outputs/figures/04_contract_distribution.png), [05_payment_method_distribution.png](../outputs/figures/05_payment_method_distribution.png)).
- **Churn Relationships:** Churn is visibly concentrated among Month-to-month contracts and shorter-tenure customers ([06_churn_by_contract.png](../outputs/figures/06_churn_by_contract.png), [07_churn_by_tenure.png](../outputs/figures/07_churn_by_tenure.png)).

---

## 8. K-Means Implementation
K-Means (`init='k-means++'`, `n_init=10`, `random_state=42`) was evaluated for $K = 2$ through $10$ on the scaled/encoded `(7043, 46)` matrix:

| $K$ | Inertia | Inertia Drop | Silhouette Score |
| :---: | :---: | :---: | :---: |
| 2 | 63,690.30 | — | 0.2510 |
| **3** | **50,628.89** | **13,061.41** | **0.2498** |
| 4 | 46,883.72 | 3,745.17 | 0.2049 |
| 5 | 44,531.19 | 2,352.53 | 0.1870 |
| 6 | 42,756.20 | 1,774.99 | 0.1496 |

- **Selected $K = 3$:** Inertia drops sharply from $K=2$ to $K=3$ (`-13,061.41`) and flattens afterward, while Silhouette Score remains virtually tied with $K=2$ (`0.2498` vs `0.2510`) before falling at $K=4$ (`0.2049`) ([08_kmeans_elbow_and_silhouette.png](../outputs/figures/08_kmeans_elbow_and_silhouette.png)).

---

## 9. Hierarchical Clustering
To account for $O(n^2)$ memory/compute cost, a reproducible sample (`n=2,000`, `random_state=42`) was used for linkage comparison and the dendrogram ([09_hierarchical_dendrogram.png](../outputs/figures/09_hierarchical_dendrogram.png)):
- **Linkage Comparison ($K=3$, Euclidean distance, `n=2,000` sample):**
  - `ward`: Silhouette = **`0.2400`**, sizes `[924, 429, 647]`
  - `average`: Silhouette = `0.2307`, sizes `[708, 429, 863]`
  - `complete`: Silhouette = `0.1492`, sizes `[841, 450, 709]`
- Cutting the Ward dendrogram across its tallest vertical gap (~distance `115`) yields **3 clusters**, agreeing with the K-Means elbow choice.

---

## 10. PCA and Dimensionality Reduction
PCA was applied to the `(7043, 46)` matrix solely for 2D visualization:
- **`PC1` (`28.57%` variance):** Reflects monthly/total spending and internet/streaming service richness.
- **`PC2` (`18.92%` variance):** Reflects tenure and long-term contract/support commitment.
- **Total 2D Variance Retained:** **`47.49%`** (`11` components required for `80%` variance, `15` for `90%`) ([13_pca_explained_variance.png](../outputs/figures/13_pca_explained_variance.png)).
- **Visualization & Limitations:** In 2D PCA space ([14_pca_clusters_comparison.png](../outputs/figures/14_pca_clusters_comparison.png)), the phone-only segment forms a completely isolated band on the left, while the two internet segments meet/overlap on the right. Because `52.51%` of variance lies in `PC3`–`PC46`, 2D visual separation neither creates nor proves better clusters.

---

## 11. Clustering Evaluation & Segment Profiles
- **Method Agreement:** K-Means vs. Ward Agglomerative Clustering achieved **Adjusted Rand Index (ARI) = `0.8018`** on the `n=2,000` sample (`Silhouette = 0.2501` vs `0.2400`) and **ARI = `0.7016`** on the full dataset (`Silhouette = 0.2498` vs `0.2227`) ([10_clustering_comparison.png](../outputs/figures/10_clustering_comparison.png)).
- **K-Means Segment Profiles (Post-Hoc Churn Inspected *After* Clustering)** ([11_cluster_profiles.png](../outputs/figures/11_cluster_profiles.png), [12_cluster_churn_and_services.png](../outputs/figures/12_cluster_churn_and_services.png)):

| Cluster | Customers (Share) | Avg Tenure | Avg Monthly | Avg Total | Key Characteristics | Post-Hoc Churn Rate |
| :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| **0** | 1,526 (21.67%) | 30.55 mo | $21.08 | $662.60 | 100% No Internet; 41.81% Two-year; 48.56% Mailed check | **7.40%** |
| **1** | 2,330 (33.08%) | 56.92 mo | $89.16 | $5,066.05 | 61.33% Fiber / 38.67% DSL; 75.19% 1–2 yr contracts; auto-pay | **15.15%** |
| **2** | 3,187 (45.25%) | 15.29 mo | $67.84 | $1,016.99 | 52.31% Fiber / 47.69% DSL; 87.01% Month-to-month; 49.29% Elec. check | **44.02%** |

---

## 12. Classification Models & Cross-Validation
- **Train/Test Split:** Stratified 80:20 (`X_train`: `5,634` rows; `X_test`: `1,409` rows; `26.54%` churn in both).
- **5-Fold `StratifiedKFold` CV (Training Set Only):**
  - `Logistic Regression (Balanced)`: Accuracy `0.7485 ± 0.0151`, Precision `0.5169 ± 0.0187`, Recall `0.8013 ± 0.0379`, F1 `0.6282 ± 0.0231`, ROC-AUC `0.8460 ± 0.0124`.
  - `Random Forest (Balanced, untuned)`: Accuracy `0.7868 ± 0.0110`, Precision `0.6339 ± 0.0303`, Recall `0.4669 ± 0.0233`, F1 `0.5375 ± 0.0237`, ROC-AUC `0.8215 ± 0.0127`.

---

## 13. Confusion Matrix, Metrics & Telecom Error Analysis
In telecom retention, a **False Negative (FN)** (failing to flag a churning customer) is more costly than a **False Positive (FP)** (sending an outreach offer to a staying customer). Accuracy alone is misleading here because the untuned Random Forest achieved `78.57%` accuracy while missing `197` of `374` churners (`Recall = 47.33%`) ([15_confusion_matrices.png](../outputs/figures/15_confusion_matrices.png), [16_roc_curves.png](../outputs/figures/16_roc_curves.png)).

---

## 14. Hyperparameter Tuning (`GridSearchCV`, Refit on `f1`)
- **Tuned Logistic Regression:** `C=0.1`, `solver='liblinear'`, `class_weight='balanced'` (5-fold CV `F1 = 0.6295`, `ROC-AUC = 0.8455`).
- **Tuned Random Forest:** `n_estimators=300`, `max_depth=None`, `min_samples_leaf=10`, `class_weight='balanced'` (5-fold CV `F1 = 0.6363`, `ROC-AUC = 0.8474`).

---

## 15. Comparison of Results (Reserved Test Set, `n = 1,409`)

| Model | TN | FP | FN | TP | Precision | Recall | F1-Score | ROC-AUC | Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Initial Logistic Regression | 747 | 288 | 81 | 293 | 0.5043 | 0.7834 | 0.6136 | 0.8415 | 0.7381 |
| Tuned Logistic Regression | 750 | 285 | 80 | 294 | 0.5078 | **0.7861** | 0.6170 | 0.8410 | 0.7410 |
| Initial Random Forest | 930 | 105 | 197 | 177 | **0.6277** | 0.4733 | 0.5396 | 0.8208 | **0.7857** |
| **Tuned Random Forest** | 785 | 250 | 84 | 290 | 0.5370 | 0.7754 | **0.6346** | **0.8437** | 0.7630 |

See [17_tuned_roc_curves.png](../outputs/figures/17_tuned_roc_curves.png) and [18_model_comparison_metrics.png](../outputs/figures/18_model_comparison_metrics.png).

---

## 16. Conclusion
- **Observed Results:**
  1. Unsupervised clustering uncovered three stable customer segments, with Cluster 2 (short-tenure, month-to-month internet subscribers) exhibiting a `44.02%` post-hoc churn rate compared to `7.40%` in Cluster 0 and `15.15%` in Cluster 1.
  2. **Tuned Random Forest** is the most suitable overall churn classifier, achieving the highest **F1-score (`0.6346`)** and **ROC-AUC (`0.8437`)** on the reserved test set while catching `77.54%` of actual churners (`290` TP, `84` FN). **Tuned Logistic Regression** is a strong, interpretable runner-up (`F1 = 0.6170`, `Recall = 78.61%`).
- **Proposed Business Recommendations (Hypotheses Requiring Validation):**
  1. Prioritize retention outreach and contract-upgrade incentives toward Cluster 2 customers (short-tenure, month-to-month, electronic check users) flagged by the Tuned Random Forest model.
  2. Test whether migrating electronic check users to automatic payments or offering 1-year contract discounts reduces churn via controlled A/B experiments before full rollout.

---

## 17. Limitations and Future Improvements
- **Cross-Sectional Snapshot:** The IBM Telco dataset is a **cross-sectional sample** (`7,043` customers at one point in time). It **does not establish future-month forecasting performance** over time or **causal effects** of retention campaigns.
- **Threshold Optimization:** All test metrics above use the default `0.50` probability threshold; tuning the decision threshold on training CV predictions could further trade off Precision vs. Recall based on exact campaign costs.
- **Additional Models & Temporal Data:** Future work could evaluate gradient-boosted trees (e.g., `HistGradientBoostingClassifier`) and validate on longitudinal multi-month billing cohorts.
