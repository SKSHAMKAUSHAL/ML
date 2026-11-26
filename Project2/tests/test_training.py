"""Unit Tests for Training Module."""

import numpy as np
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin

from breast_cancer_classifier.config import ALL_MODELS
from breast_cancer_classifier.data_loader import load_data
from breast_cancer_classifier.models import get_all_models, get_logistic_regression_pipeline
from breast_cancer_classifier.preprocessing import split_data
from breast_cancer_classifier.training import (
    perform_cross_validation,
    train_all_models,
    train_single_model,
)


@pytest.fixture
def split_dataset():
    """Load and partition dataset into train and test splits."""
    X, y = load_data()
    return split_data(X, y)


def test_perform_cross_validation_metrics(split_dataset):
    """Verify that cross-validation returns expected metrics with valid bounds."""
    X_train, _, y_train, _ = split_dataset
    pipeline = get_logistic_regression_pipeline()

    cv_metrics = perform_cross_validation(pipeline, X_train, y_train, n_splits=5)

    expected_keys = [
        "malignant_recall",
        "malignant_precision",
        "malignant_f1",
        "accuracy",
        "roc_auc",
    ]
    for key in expected_keys:
        assert key in cv_metrics
        mean_score = cv_metrics[key]["mean"]
        std_score = cv_metrics[key]["std"]
        assert 0.0 <= mean_score <= 1.0
        assert 0.0 <= std_score <= 1.0


def test_train_single_model_success(split_dataset):
    """Verify that train_single_model fits, records time, and returns valid predictions."""
    X_train, X_test, y_train, _ = split_dataset
    pipeline = get_logistic_regression_pipeline()

    result = train_single_model(
        model_name="Test LR",
        pipeline=pipeline,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
    )

    assert result.success is True
    assert result.error_message is None
    assert result.fit_time_seconds > 0.0
    assert result.y_test_pred is not None
    assert len(result.y_test_pred) == len(X_test)
    assert set(np.unique(result.y_test_pred)).issubset({0, 1})

    # Verify probability distribution
    assert result.y_test_proba is not None
    assert result.y_test_proba.shape == (len(X_test), 2)
    np.testing.assert_allclose(result.y_test_proba.sum(axis=1), 1.0, rtol=1e-5)


def test_train_all_models(split_dataset):
    """Verify train_all_models executes and succeeds for all four algorithms."""
    X_train, X_test, y_train, _ = split_dataset
    models_dict = get_all_models()

    results = train_all_models(X_train, y_train, X_test, models_dict=models_dict)

    assert len(results) == len(ALL_MODELS)
    for model_name in ALL_MODELS:
        assert model_name in results
        res = results[model_name]
        assert res.success is True
        assert res.pipeline is not None
        assert res.y_test_pred is not None
        assert len(res.y_test_pred) == len(X_test)


class BrokenClassifier(BaseEstimator, ClassifierMixin):
    """Mock classifier that raises an exception during fit."""

    def fit(self, X, y):
        raise RuntimeError("Intentional training simulation failure")

    def predict(self, X):
        return np.zeros(len(X))


def test_error_handling_no_fake_results(split_dataset):
    """Verify that an estimator failure sets success=False without fabricating fake predictions."""
    X_train, X_test, y_train, _ = split_dataset
    broken_pipeline = get_logistic_regression_pipeline()
    broken_pipeline.steps[-1] = ("classifier", BrokenClassifier())

    result = train_single_model(
        model_name="Broken Model",
        pipeline=broken_pipeline,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
    )

    assert result.success is False
    assert result.error_message is not None
    assert "Intentional training simulation failure" in result.error_message
    assert result.y_test_pred is None
    assert result.y_test_proba is None
