"""Unit Tests for Inference Module."""

import numpy as np
import pytest

from breast_cancer_classifier import config
from breast_cancer_classifier.data_loader import load_data
from breast_cancer_classifier.inference import predict_sample, predict_single
from breast_cancer_classifier.models import get_logistic_regression_pipeline
from breast_cancer_classifier.preprocessing import split_data


@pytest.fixture
def trained_pipeline_and_test_data():
    """Train pipeline and provide holdout test samples."""
    X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)
    pipeline = get_logistic_regression_pipeline()
    pipeline.fit(X_train, y_train)
    return pipeline, X_test, y_test, list(X.columns)


def test_predict_single_sample(trained_pipeline_and_test_data):
    """Verify inference on a single 30-feature vector from holdout test set."""
    pipeline, X_test, _, feature_names = trained_pipeline_and_test_data

    # Single test sample (30 features)
    sample_vector = X_test.iloc[0].tolist()
    assert len(sample_vector) == 30

    result = predict_single(pipeline, sample_vector, feature_names=feature_names)

    assert result["predicted_class_id"] in [0, 1]
    assert result["predicted_label"] in ["Malignant", "Benign"]
    assert "probabilities" in result
    assert "confidence" in result
    assert result["confidence"] >= 0.50
    assert result["probabilities"]["Malignant"] + result["probabilities"]["Benign"] == pytest.approx(1.0)
    assert "EDUCATIONAL NOTICE" in result["disclaimer"]


def test_predict_batch_samples(trained_pipeline_and_test_data):
    """Verify batch inference on multiple test set samples."""
    pipeline, X_test, _, feature_names = trained_pipeline_and_test_data

    batch = X_test.iloc[:5]
    results = predict_sample(pipeline, batch, feature_names=feature_names)

    assert len(results) == 5
    for idx, res in enumerate(results):
        assert res["sample_index"] == idx
        assert res["predicted_class_id"] in [0, 1]
        assert res["predicted_label"] == config.TARGET_MAP[res["predicted_class_id"]]
