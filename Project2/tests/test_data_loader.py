"""Unit Tests for Data Loader Module."""

import numpy as np
import pandas as pd
import pytest

from breast_cancer_classifier.config import (
    EXPECTED_FEATURE_COUNT,
    EXPECTED_SAMPLE_COUNT,
    LABEL_BENIGN,
    LABEL_MALIGNANT,
)
from breast_cancer_classifier.data_loader import (
    get_dataset_summary,
    load_data,
    validate_dataset,
)


def test_load_data_returns_dataframe_and_series():
    """Verify that load_data returns a Pandas DataFrame and Series."""
    X, y = load_data()
    assert isinstance(X, pd.DataFrame)
    assert isinstance(y, pd.Series)


def test_dataset_dimensions():
    """Verify exact sample and feature dimensions."""
    X, y = load_data()
    assert X.shape == (EXPECTED_SAMPLE_COUNT, EXPECTED_FEATURE_COUNT)
    assert len(y) == EXPECTED_SAMPLE_COUNT


def test_target_values_and_counts():
    """Verify target classes {0, 1} and expected clinical class counts."""
    _, y = load_data()
    unique_classes = set(y.unique())
    assert unique_classes == {LABEL_MALIGNANT, LABEL_BENIGN}

    # 212 Malignant (0), 357 Benign (1)
    counts = y.value_counts().to_dict()
    assert counts[LABEL_MALIGNANT] == 212
    assert counts[LABEL_BENIGN] == 357


def test_feature_names_preserved():
    """Verify feature names are preserved, non-empty, and unique."""
    X, _ = load_data()
    assert len(X.columns) == EXPECTED_FEATURE_COUNT
    assert len(set(X.columns)) == EXPECTED_FEATURE_COUNT
    assert "mean radius" in X.columns
    assert "mean texture" in X.columns
    assert "worst concavity" in X.columns


def test_no_missing_values():
    """Verify zero NaN, null, or missing values in raw dataset."""
    X, y = load_data()
    assert X.isnull().sum().sum() == 0
    assert y.isnull().sum() == 0


def test_summary_dictionary_generation():
    """Verify that get_dataset_summary outputs correct structure."""
    X, y = load_data()
    summary = get_dataset_summary(X, y)

    assert summary["num_samples"] == EXPECTED_SAMPLE_COUNT
    assert summary["num_features"] == EXPECTED_FEATURE_COUNT
    assert summary["missing_values_count"] == 0
    assert "Malignant" in summary["class_distribution"]
    assert "Benign" in summary["class_distribution"]
    assert len(summary["feature_names"]) == EXPECTED_FEATURE_COUNT


def test_validation_rejects_row_mismatch():
    """Verify validate_dataset catches mismatched sample counts."""
    X, y = load_data()
    with pytest.raises(ValueError, match="Row count mismatch"):
        validate_dataset(X, y.iloc[:-1])


def test_validation_rejects_incorrect_sample_count():
    """Verify validate_dataset catches datasets with unexpected row counts."""
    X, y = load_data()
    with pytest.raises(ValueError, match="Expected 569 samples"):
        validate_dataset(X.iloc[:-5], y.iloc[:-5])


def test_validation_rejects_incorrect_feature_count():
    """Verify validate_dataset catches datasets with missing or extra columns."""
    X, y = load_data()
    with pytest.raises(ValueError, match="Expected 30 features"):
        validate_dataset(X.iloc[:, :-1], y)


def test_validation_rejects_null_values():
    """Verify validate_dataset catches introduced NaN values."""
    X, y = load_data()
    X_corrupt = X.copy()
    X_corrupt.iloc[0, 0] = np.nan
    with pytest.raises(ValueError, match="null/missing values"):
        validate_dataset(X_corrupt, y)


def test_validation_rejects_invalid_classes():
    """Verify validate_dataset catches unrecognized class labels."""
    X, y = load_data()
    y_corrupt = y.copy()
    y_corrupt.iloc[0] = 99
    with pytest.raises(ValueError, match="Expected target classes"):
        validate_dataset(X, y_corrupt)


def test_validation_rejects_invalid_types():
    """Verify validate_dataset enforces type requirements."""
    X, y = load_data()
    with pytest.raises(TypeError, match="DataFrame"):
        validate_dataset(X.values, y)  # type: ignore

    with pytest.raises(TypeError, match="Series"):
        validate_dataset(X, y.values)  # type: ignore
