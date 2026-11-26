"""Unit Tests for Preprocessing Module."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from breast_cancer_classifier.config import (
    EXPECTED_FEATURE_COUNT,
    EXPECTED_SAMPLE_COUNT,
    LABEL_MALIGNANT,
    RANDOM_STATE,
    TEST_SIZE,
)
from breast_cancer_classifier.data_loader import load_data
from breast_cancer_classifier.preprocessing import (
    build_pipeline,
    create_preprocessor,
    split_data,
)


@pytest.fixture
def dataset():
    """Load clean dataset for tests."""
    return load_data()


def test_split_data_dimensions(dataset):
    """Verify split produces exact 80/20 sample counts and feature widths."""
    X, y = dataset
    X_train, X_test, y_train, y_test = split_data(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)

    expected_train_rows = 455  # 80% of 569
    expected_test_rows = 114   # 20% of 569

    assert X_train.shape == (expected_train_rows, EXPECTED_FEATURE_COUNT)
    assert X_test.shape == (expected_test_rows, EXPECTED_FEATURE_COUNT)
    assert len(y_train) == expected_train_rows
    assert len(y_test) == expected_test_rows


def test_stratification_preserves_class_proportions(dataset):
    """Verify stratified split preserves the ~37.3% Malignant ratio in both partitions."""
    X, y = dataset
    _, _, y_train, y_test = split_data(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=True)

    full_malignant_ratio = (y == LABEL_MALIGNANT).mean()
    train_malignant_ratio = (y_train == LABEL_MALIGNANT).mean()
    test_malignant_ratio = (y_test == LABEL_MALIGNANT).mean()

    # Verify both partitions match within 1.5% tolerance
    assert abs(train_malignant_ratio - full_malignant_ratio) < 0.015
    assert abs(test_malignant_ratio - full_malignant_ratio) < 0.015


def test_split_data_reproducibility(dataset):
    """Verify identical random state produces identical row splits."""
    X, y = dataset
    X_train_1, X_test_1, _, _ = split_data(X, y, random_state=RANDOM_STATE)
    X_train_2, X_test_2, _, _ = split_data(X, y, random_state=RANDOM_STATE)

    pd.testing.assert_frame_equal(X_train_1, X_train_2)
    pd.testing.assert_frame_equal(X_test_1, X_test_2)


def test_split_data_invalid_parameters(dataset):
    """Verify split_data raises ValueError on invalid test_size."""
    X, y = dataset
    with pytest.raises(ValueError, match="test_size must be between 0.0 and 1.0"):
        split_data(X, y, test_size=1.5)

    with pytest.raises(ValueError, match="test_size must be between 0.0 and 1.0"):
        split_data(X, y, test_size=-0.2)


def test_create_preprocessor_structure():
    """Verify preprocessor steps for scaled and unscaled configurations."""
    scaled_preprocessor = create_preprocessor(scale_features=True)
    step_names_scaled = [name for name, _ in scaled_preprocessor.steps]
    assert step_names_scaled == ["imputer", "scaler"]

    unscaled_preprocessor = create_preprocessor(scale_features=False)
    step_names_unscaled = [name for name, _ in unscaled_preprocessor.steps]
    assert step_names_unscaled == ["imputer"]


def test_transformation_maintains_expected_feature_count(dataset):
    """Verify preprocessing transformation retains exactly 30 features."""
    X, y = dataset
    X_train, _, _, _ = split_data(X, y, random_state=RANDOM_STATE)

    preprocessor = create_preprocessor(scale_features=True)
    transformed_train = preprocessor.fit_transform(X_train)

    assert transformed_train.shape == (len(X_train), EXPECTED_FEATURE_COUNT)


def test_transformed_data_contains_no_nan_or_infinity(dataset):
    """Verify preprocessor outputs strictly finite numbers with zero NaNs or infinities."""
    X, y = dataset
    X_train, _, _, _ = split_data(X, y, random_state=RANDOM_STATE)

    preprocessor = create_preprocessor(scale_features=True)
    transformed_train = preprocessor.fit_transform(X_train)

    assert not np.isnan(transformed_train).any()
    assert not np.isinf(transformed_train).any()


def test_data_leakage_prevention(dataset):
    """Ensure scaler parameters are fitted strictly on X_train, never leaking X_test info."""
    X, y = dataset
    X_train, X_test, y_train, _ = split_data(X, y, random_state=RANDOM_STATE)

    pipeline = build_pipeline(LogisticRegression(), scale_features=True)
    pipeline.fit(X_train, y_train)

    scaler = pipeline.named_steps["preprocessor"].named_steps["scaler"]

    # The fitted scaler's mean_ must match X_train mean, and MUST NOT equal full X mean
    np.testing.assert_allclose(scaler.mean_, X_train.mean().values, rtol=1e-5)
    assert not np.allclose(scaler.mean_, X.mean().values)


def test_defensive_imputation_handles_missing_values(dataset):
    """Verify preprocessor imputes missing values defensively without crashing."""
    X, y = dataset
    X_train, X_test, y_train, _ = split_data(X, y, random_state=RANDOM_STATE)

    # Introduce synthetic missing values into test set
    X_test_with_nans = X_test.copy()
    X_test_with_nans.iloc[0, 2] = np.nan
    X_test_with_nans.iloc[1, 5] = np.nan

    pipeline = build_pipeline(DecisionTreeClassifier(random_state=RANDOM_STATE), scale_features=False)
    pipeline.fit(X_train, y_train)

    # Should predict cleanly without raising ValueError: Input contains NaN
    preds = pipeline.predict(X_test_with_nans)
    assert len(preds) == len(X_test)
