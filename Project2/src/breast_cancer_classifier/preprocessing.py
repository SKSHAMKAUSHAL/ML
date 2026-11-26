"""Data Preprocessing Module.

Responsible for:
1. Stratified partitioning of feature matrix X and target vector y.
2. Defensive imputation of missing values.
3. Feature standardization (StandardScaler) for distance/linear models.
4. Construction of leak-free Scikit-Learn Preprocessing Pipelines.

Why each preprocessing step is necessary:
- Stratified Split (80/20): Preserves the natural class ratio (~37.3% Malignant,
  ~62.7% Benign) in both train and test partitions, preventing sampling bias.
- Defensive Imputation: While the benchmark dataset currently has zero missing
  values, production inference or corrupted inputs can introduce NaNs. A median
  imputer guarantees runtime robustness.
- Feature Scaling (StandardScaler): Crucial for Logistic Regression (ensures
  fair L2 regularization across differently scaled features like area vs smoothness)
  and K-Nearest Neighbors (Euclidean distance is otherwise dominated by large-scale
  features like area [~2500] over smoothness [~0.1]).
- Passthrough for Trees: Decision Trees and Random Forests make orthogonal,
  monotonic partition splits and are scale-invariant. Scaling them adds zero
  information and harms rule interpretability.
- No Synthetic Oversampling (SMOTE): With a 63:37 distribution, the class
  balance is moderate and well-supported; synthetic interpolation risks
  generating unrealistic physiological cell profiles in medical contexts.
"""

import sys
from pathlib import Path
from typing import Tuple

# Ensure package root is in sys.path when executed directly
_PACKAGE_PARENT = Path(__file__).resolve().parent.parent
if str(_PACKAGE_PARENT) not in sys.path:
    sys.path.insert(0, str(_PACKAGE_PARENT))

import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from breast_cancer_classifier.config import (
    EXPECTED_FEATURE_COUNT,
    EXPECTED_SAMPLE_COUNT,
    RANDOM_STATE,
    STRATIFY,
    TEST_SIZE,
)


def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
    stratify: bool = STRATIFY,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split features and targets into stratified training and testing sets.

    Args:
        X: Feature DataFrame of shape (569, 30).
        y: Target Series of length 569.
        test_size: Fraction of samples reserved for testing (default 0.20 = 20%).
        random_state: Seed for reproducible shuffling.
        stratify: Whether to preserve class proportions in splits.

    Returns:
        Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
            - X_train: Training features (~80%, 455 samples).
            - X_test: Testing features (~20%, 114 samples).
            - y_train: Training targets.
            - y_test: Testing targets.

    Raises:
        ValueError: If input dimensions or split ratios are invalid.
    """
    if not (0.0 < test_size < 1.0):
        raise ValueError(f"test_size must be between 0.0 and 1.0, got {test_size}")

    if len(X) != len(y):
        raise ValueError(
            f"Row mismatch: X has {len(X)} samples, y has {len(y)} samples."
        )

    stratify_target = y if stratify else None

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_target,
    )

    # Validate output dimensions
    expected_train_count = round(len(X) * (1.0 - test_size))
    expected_test_count = len(X) - expected_train_count

    if len(X_train) != expected_train_count or len(X_test) != expected_test_count:
        raise ValueError(
            f"Split dimension mismatch: Expected ({expected_train_count}, {expected_test_count}), "
            f"got ({len(X_train)}, {len(X_test)})."
        )

    if X_train.shape[1] != EXPECTED_FEATURE_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_FEATURE_COUNT} columns, got {X_train.shape[1]}."
        )

    return X_train, X_test, y_train, y_test


def create_preprocessor(scale_features: bool = True) -> Pipeline:
    """Build a Scikit-Learn preprocessing pipeline.

    Defensively imputes missing values and conditionally applies Z-score standardization.

    Args:
        scale_features: If True, applies StandardScaler (for Logistic Regression, KNN).
                        If False, passes features through without scaling (for Trees).

    Returns:
        Pipeline: Preprocessing pipeline containing Imputer and optional Scaler.
    """
    steps = [
        ("imputer", SimpleImputer(strategy="median")),
    ]

    if scale_features:
        steps.append(("scaler", StandardScaler()))

    return Pipeline(steps=steps)


def build_pipeline(
    classifier: BaseEstimator,
    scale_features: bool = True,
) -> Pipeline:
    """Construct an end-to-end Scikit-Learn Pipeline combining preprocessing and estimator.

    Ensures zero data leakage: transformations are fitted strictly on training data
    during pipeline.fit().

    Args:
        classifier: Scikit-learn estimator instance.
        scale_features: Whether to scale features prior to estimation.

    Returns:
        Pipeline: Complete end-to-end pipeline.
    """
    preprocessor = create_preprocessor(scale_features=scale_features)
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )
