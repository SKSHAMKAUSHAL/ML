"""Model Factory Module.

Instantiates and configures Scikit-Learn Pipelines for the four supervised learning algorithms:
1. Logistic Regression (Imputation + Standardization + LogisticRegression)
2. Decision Tree Classifier (Imputation + DecisionTreeClassifier with regularized depth)
3. Random Forest Classifier (Imputation + RandomForestClassifier with 300 estimators)
4. K-Nearest Neighbors (Imputation + Standardization + KNeighborsClassifier with k=5)

All models are returned via a unified dictionary conforming to the standard Scikit-Learn
Pipeline API (fit, predict, predict_proba).
"""

import os
import sys
from pathlib import Path
from typing import Dict

# Prevent joblib loky warning on modern Windows where wmic is deprecated
if "LOKY_MAX_CPU_COUNT" not in os.environ:
    os.environ["LOKY_MAX_CPU_COUNT"] = str(os.cpu_count() or 4)

# Ensure package root is in sys.path when executed directly
_PACKAGE_PARENT = Path(__file__).resolve().parent.parent
if str(_PACKAGE_PARENT) not in sys.path:
    sys.path.insert(0, str(_PACKAGE_PARENT))

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from breast_cancer_classifier.config import (
    MODEL_DECISION_TREE,
    MODEL_KNN,
    MODEL_LOGISTIC_REGRESSION,
    MODEL_RANDOM_FOREST,
    RANDOM_STATE,
)
from breast_cancer_classifier.preprocessing import build_pipeline


def get_logistic_regression_pipeline(
    max_iter: int = 5000,
    random_state: int = RANDOM_STATE,
    C: float = 1.0,
) -> Pipeline:
    """Build Logistic Regression Pipeline with StandardScaler.

    Algorithm Mechanism:
        Models log-odds of diagnostic class as a linear combination of features:
        P(Y=1|X) = 1 / (1 + exp(-(w^T X + b)))
        Optimizes binary cross-entropy loss with L2 regularization.

    Preprocessing Rationale:
        Requires StandardScaler because L2 weight penalty lambda * ||w||^2 assumes
        all features have comparable variance. Without scaling, larger scale features
        (e.g., area ~2000) dominate the loss gradient over smaller ones (e.g., smoothness ~0.1).

    Args:
        max_iter: Maximum solver iterations to guarantee convergence.
        random_state: Reproducibility seed for solver shuffling.
        C: Inverse regularization strength.

    Returns:
        Pipeline: Preprocessing (imputer + scaler) and Logistic Regression classifier.
    """
    classifier = LogisticRegression(
        max_iter=max_iter,
        random_state=random_state,
        C=C,
        solver="lbfgs",
    )
    return build_pipeline(classifier, scale_features=True)


def get_decision_tree_pipeline(
    max_depth: int = 5,
    min_samples_split: int = 5,
    min_samples_leaf: int = 2,
    random_state: int = RANDOM_STATE,
) -> Pipeline:
    """Build Decision Tree Pipeline without feature scaling.

    Algorithm Mechanism:
        Partitions feature space hierarchically into axis-aligned rectangular regions
        using Gini impurity or Shannon entropy. Captures non-linear decision boundaries
        and multi-way feature interactions.

    Preprocessing Rationale:
        Scale-invariant: splits are based on rank order comparisons (X_j <= threshold).
        Monotonic transformations do not affect split points, so scaling is omitted.
        Imputation is retained for runtime safety. Max depth is constrained to prevent overfitting.

    Args:
        max_depth: Maximum tree depth to constrain model complexity.
        min_samples_split: Minimum samples required to split an internal node.
        min_samples_leaf: Minimum samples required at a leaf node.
        random_state: Reproducibility seed for tie-breaking.

    Returns:
        Pipeline: Preprocessing (imputer only) and Decision Tree classifier.
    """
    classifier = DecisionTreeClassifier(
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        random_state=random_state,
    )
    return build_pipeline(classifier, scale_features=False)


def get_random_forest_pipeline(
    n_estimators: int = 300,
    max_depth: int = 8,
    min_samples_split: int = 4,
    random_state: int = RANDOM_STATE,
    n_jobs: int = -1,
) -> Pipeline:
    """Build Random Forest Pipeline without feature scaling.

    Algorithm Mechanism:
        Ensemble bagging method training 300 de-correlated decision trees on bootstrap
        samples with random feature sub-selection at each split. Aggregates predictions
        via majority voting, drastically reducing individual tree variance.

    Preprocessing Rationale:
        Like single decision trees, tree ensembles are scale-invariant. Scaling adds
        computational overhead without improving performance. Imputation is retained.

    Args:
        n_estimators: Number of ensemble trees (default 300).
        max_depth: Maximum tree depth.
        min_samples_split: Minimum samples to split a node.
        random_state: Reproducibility seed.
        n_jobs: CPU cores utilized for parallel training (-1 uses all available).

    Returns:
        Pipeline: Preprocessing (imputer only) and Random Forest classifier.
    """
    classifier = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        random_state=random_state,
        n_jobs=n_jobs,
    )
    return build_pipeline(classifier, scale_features=False)


def get_knn_pipeline(
    n_neighbors: int = 5,
    weights: str = "distance",
    metric: str = "euclidean",
) -> Pipeline:
    """Build K-Nearest Neighbors Pipeline with StandardScaler.

    Algorithm Mechanism:
        Instance-based non-parametric learner. Memorizes training samples and classifies
        new queries based on majority or inverse-distance-weighted vote among the
        k closest samples in 30-dimensional Euclidean feature space.

    Preprocessing Rationale:
        Strictly requires StandardScaler. Euclidean distance d(x, z) = sqrt(sum (x_i - z_i)^2)
        is completely distorted if one axis spans [0, 2500] (area) while another spans [0.05, 0.2]
        (smoothness). Standardization ensures equal geometric weighting across all 30 dimensions.

    Args:
        n_neighbors: Number of nearest neighbors (k=5).
        weights: Neighbor weighting scheme ('uniform' or 'distance').
        metric: Distance metric ('euclidean').

    Returns:
        Pipeline: Preprocessing (imputer + scaler) and KNN classifier.
    """
    classifier = KNeighborsClassifier(
        n_neighbors=n_neighbors,
        weights=weights,
        metric=metric,
    )
    return build_pipeline(classifier, scale_features=True)


def get_all_models() -> Dict[str, Pipeline]:
    """Return a unified dictionary of all four machine learning model pipelines.

    Returns:
        Dict[str, Pipeline]: Model name mapped to un-fitted Scikit-Learn Pipeline.
    """
    return {
        MODEL_LOGISTIC_REGRESSION: get_logistic_regression_pipeline(),
        MODEL_DECISION_TREE: get_decision_tree_pipeline(),
        MODEL_RANDOM_FOREST: get_random_forest_pipeline(),
        MODEL_KNN: get_knn_pipeline(),
    }
