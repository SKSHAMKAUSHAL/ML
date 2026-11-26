"""Unit Tests for Artifacts Module."""

from pathlib import Path
import pytest
from sklearn.linear_model import LogisticRegression

from breast_cancer_classifier import config
from breast_cancer_classifier.artifacts import (
    load_model_artifact,
    save_model_artifact,
)
from breast_cancer_classifier.data_loader import load_data
from breast_cancer_classifier.models import get_logistic_regression_pipeline
from breast_cancer_classifier.preprocessing import split_data


@pytest.fixture
def trained_pipeline():
    """Create and train a small pipeline for artifact testing."""
    X, y = load_data()
    X_train, _, y_train, _ = split_data(X, y)
    pipeline = get_logistic_regression_pipeline()
    pipeline.fit(X_train, y_train)
    return pipeline, list(X.columns)


def test_save_and_load_artifact_roundtrip(trained_pipeline, tmp_path):
    """Verify model and metadata serialize, compute valid hash, and reload cleanly."""
    pipeline, feature_names = trained_pipeline

    # Save artifact
    model_path, meta_path = save_model_artifact(
        pipeline=pipeline,
        model_name="Test Model",
        feature_names=feature_names,
        metrics_summary={"accuracy": 0.98},
        filename="test_roundtrip",
    )

    assert model_path.exists()
    assert meta_path.exists()

    # Load artifact
    reloaded_pipeline, metadata = load_model_artifact("test_roundtrip.joblib")

    assert reloaded_pipeline is not None
    assert metadata["model_name"] == "Test Model"
    assert metadata["expected_feature_count"] == 30
    assert "sha256_checksum" in metadata
    assert len(metadata["feature_names"]) == 30

    # Clean up test artifacts
    model_path.unlink(missing_ok=True)
    meta_path.unlink(missing_ok=True)


def test_tamper_detection_checksum_mismatch(trained_pipeline):
    """Verify that tampering with model bytes triggers an integrity error upon loading."""
    pipeline, feature_names = trained_pipeline

    model_path, meta_path = save_model_artifact(
        pipeline=pipeline,
        model_name="Tamper Test",
        feature_names=feature_names,
        filename="tamper_test",
    )

    # Tamper with file by appending bytes
    with open(model_path, "ab") as f:
        f.write(b"CORRUPTED_BYTES")

    # Assert checksum mismatch error
    with pytest.raises(ValueError, match="Integrity Error: SHA-256 checksum mismatch"):
        load_model_artifact("tamper_test.joblib")

    # Clean up
    model_path.unlink(missing_ok=True)
    meta_path.unlink(missing_ok=True)


def test_path_traversal_rejection():
    """Verify that path traversal attempts outside models directory are blocked."""
    with pytest.raises(PermissionError, match="Path traversal attempt detected"):
        load_model_artifact("../../etc/passwd.joblib")


def test_nonexistent_model_file():
    """Verify FileNotFoundError is raised for missing artifact."""
    with pytest.raises(FileNotFoundError, match="Model artifact not found"):
        load_model_artifact("non_existent_model_12345.joblib")
