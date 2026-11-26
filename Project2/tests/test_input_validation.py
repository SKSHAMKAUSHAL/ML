"""Unit Tests for Defensive Input Validation."""

import numpy as np
import pytest

from breast_cancer_classifier.inference import validate_input_sample


def test_validation_accepts_valid_30_features():
    """Verify validation accepts legitimate 30-feature inputs."""
    valid_vector = [1.0] * 30
    arr = validate_input_sample(valid_vector)
    assert arr.shape == (1, 30)
    assert arr.dtype == np.float64


def test_validation_rejects_incorrect_feature_counts():
    """Verify ValueError is raised when feature count != 30."""
    with pytest.raises(ValueError, match="Feature dimension mismatch: Expected exactly 30"):
        validate_input_sample([1.0] * 29)

    with pytest.raises(ValueError, match="Feature dimension mismatch: Expected exactly 30"):
        validate_input_sample([1.0] * 31)


def test_validation_rejects_empty_input():
    """Verify ValueError is raised when empty list/array is passed."""
    with pytest.raises(ValueError):
        validate_input_sample([])


def test_validation_rejects_nan_values():
    """Verify ValueError is raised if any NaN is present."""
    vector_with_nan = [1.0] * 30
    vector_with_nan[10] = np.nan
    with pytest.raises(ValueError, match="Input validation failed: Sample contains 1 NaN"):
        validate_input_sample(vector_with_nan)


def test_validation_rejects_infinite_values():
    """Verify ValueError is raised if +/- infinity is present."""
    vector_with_inf = [1.0] * 30
    vector_with_inf[5] = np.inf
    with pytest.raises(ValueError, match="Input validation failed: Sample contains 1 infinite"):
        validate_input_sample(vector_with_inf)

    vector_with_neginf = [1.0] * 30
    vector_with_neginf[5] = -np.inf
    with pytest.raises(ValueError, match="Input validation failed: Sample contains 1 infinite"):
        validate_input_sample(vector_with_neginf)


def test_validation_rejects_non_numeric_data():
    """Verify TypeError is raised if strings or objects are passed."""
    vector_with_str = ["abc"] * 30
    with pytest.raises(TypeError, match="Input features must be numeric"):
        validate_input_sample(vector_with_str)


def test_validation_rejects_none_input():
    """Verify ValueError is raised if sample is None."""
    with pytest.raises(ValueError, match="Input sample cannot be None"):
        validate_input_sample(None)


def test_validation_rejects_high_dimensional_tensors():
    """Verify ValueError is raised if a 3D tensor is passed."""
    tensor_3d = np.ones((2, 30, 2))
    with pytest.raises(ValueError, match="Invalid input shape: Expected 1D or 2D array"):
        validate_input_sample(tensor_3d)


def test_validation_rejects_oversized_batches():
    """Verify ValueError is raised if batch size exceeds maximum limit (DoS protection)."""
    oversized = np.ones((10001, 30))
    with pytest.raises(ValueError, match="exceeds maximum permitted limit"):
        validate_input_sample(oversized)
