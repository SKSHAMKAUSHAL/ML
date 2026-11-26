"""Data Loader Module.

Responsible for loading, validating, and summarizing the Breast Cancer Wisconsin
(Diagnostic) dataset from Scikit-Learn.

Target Encoding:
    0 = Malignant (cancerous - primary class of clinical concern)
    1 = Benign (non-cancerous)
"""

import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

# Ensure package root is in sys.path when executed directly
_PACKAGE_PARENT = Path(__file__).resolve().parent.parent
if str(_PACKAGE_PARENT) not in sys.path:
    sys.path.insert(0, str(_PACKAGE_PARENT))

import pandas as pd
from sklearn.datasets import load_breast_cancer

from breast_cancer_classifier.config import (
    EXPECTED_FEATURE_COUNT,
    EXPECTED_SAMPLE_COUNT,
    LABEL_BENIGN,
    LABEL_MALIGNANT,
    TARGET_MAP,
)


def load_data() -> Tuple[pd.DataFrame, pd.Series]:
    """Load the Breast Cancer Wisconsin dataset from Scikit-learn.

    Returns:
        Tuple[pd.DataFrame, pd.Series]:
            - X: DataFrame of 30 numerical cell morphological features.
            - y: Series of target diagnostic classifications (0=Malignant, 1=Benign).

    Raises:
        ValueError: If dataset validation fails.
    """
    raw_data = load_breast_cancer(as_frame=True)
    X: pd.DataFrame = raw_data.data
    y: pd.Series = raw_data.target

    # Validate integrity and structure
    validate_dataset(X, y)

    return X, y


def validate_dataset(X: pd.DataFrame, y: pd.Series) -> None:
    """Validate structural integrity and data quality of the dataset.

    Args:
        X: Feature DataFrame.
        y: Target label Series.

    Raises:
        ValueError: If dimensions, classes, or missing values violate constraints.
    """
    if not isinstance(X, pd.DataFrame):
        raise TypeError(f"Expected X to be a pandas DataFrame, got {type(X).__name__}")
    if not isinstance(y, pd.Series):
        raise TypeError(f"Expected y to be a pandas Series, got {type(y).__name__}")

    # Verify sample count alignment
    if len(X) != len(y):
        raise ValueError(
            f"Row count mismatch: X has {len(X)} samples, while y has {len(y)} labels."
        )

    # Verify expected dimensions
    if X.shape[0] != EXPECTED_SAMPLE_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_SAMPLE_COUNT} samples, found {X.shape[0]}."
        )
    if X.shape[1] != EXPECTED_FEATURE_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_FEATURE_COUNT} features, found {X.shape[1]}."
        )

    # Verify zero missing values
    null_features = int(X.isnull().sum().sum())
    if null_features > 0:
        raise ValueError(f"Feature dataset contains {null_features} null/missing values.")

    null_targets = int(y.isnull().sum())
    if null_targets > 0:
        raise ValueError(f"Target series contains {null_targets} null/missing values.")

    # Verify valid binary classes {0, 1}
    unique_classes = set(y.unique())
    expected_classes = {LABEL_MALIGNANT, LABEL_BENIGN}
    if unique_classes != expected_classes:
        raise ValueError(
            f"Expected target classes {expected_classes}, but encountered {unique_classes}."
        )


def get_dataset_summary(X: pd.DataFrame, y: pd.Series) -> Dict[str, Any]:
    """Generate structured summary metrics for the dataset.

    Args:
        X: Feature DataFrame.
        y: Target Series.

    Returns:
        Dict[str, Any]: Summary metadata, class distribution, and column profiles.
    """
    class_counts = y.value_counts().to_dict()
    class_distribution = {
        TARGET_MAP[cls_id]: {
            "count": int(count),
            "percentage": float((count / len(y)) * 100),
        }
        for cls_id, count in class_counts.items()
    }

    return {
        "num_samples": int(X.shape[0]),
        "num_features": int(X.shape[1]),
        "feature_names": list(X.columns),
        "missing_values_count": int(X.isnull().sum().sum()),
        "class_distribution": class_distribution,
        "dtypes": {col: str(dtype) for col, dtype in X.dtypes.items()},
    }


def print_dataset_overview(X: pd.DataFrame, y: pd.Series) -> None:
    """Print a clean, informative console overview of the dataset."""
    summary = get_dataset_summary(X, y)

    print("\n" + "=" * 70)
    print("BREAST CANCER WISCONSIN DATASET OVERVIEW")
    print("=" * 70)
    print(f"Total Samples  : {summary['num_samples']}")
    print(f"Total Features : {summary['num_features']}")
    print(f"Missing Values : {summary['missing_values_count']}")
    print("\nTarget Class Distribution:")
    for label_name, stats in summary["class_distribution"].items():
        print(f"  - {label_name:<10}: {stats['count']} samples ({stats['percentage']:.2f}%)")

    print("\nFirst 5 Rows of Feature Matrix (subset of first 5 features):")
    print(X.iloc[:5, :5].to_string())

    print("\nFeature Names & Data Types:")
    for col in list(X.columns)[:10]:
        print(f"  - {col:<28}: {X[col].dtype}")
    print(f"  ... and {len(X.columns) - 10} more features (all float64).")

    print("\nKey Feature Summary Statistics (Mean Metrics):")
    mean_cols = [c for c in X.columns if "mean" in c]
    print(X[mean_cols[:5]].describe().round(3).to_string())
    print("=" * 70 + "\n")


if __name__ == "__main__":
    features, labels = load_data()
    print_dataset_overview(features, labels)
