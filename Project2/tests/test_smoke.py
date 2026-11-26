"""Smoke Test Suite for Phase 1 Setup.

Verifies basic environment sanity, imports, configuration values, and directory structure.
"""

from pathlib import Path
import pytest
from breast_cancer_classifier import config


def test_config_constants():
    """Verify core configuration constants."""
    assert config.RANDOM_STATE == 42
    assert config.TEST_SIZE == 0.20
    assert config.EXPECTED_SAMPLE_COUNT == 569
    assert config.EXPECTED_FEATURE_COUNT == 30
    assert config.POSITIVE_CLASS == 0
    assert config.TARGET_MAP[0] == "Malignant"
    assert config.TARGET_MAP[1] == "Benign"


def test_directories_exist():
    """Verify that expected output and project directories exist."""
    assert config.MODELS_DIR.exists()
    assert config.RESULTS_DIR.exists()
    assert config.BASE_DIR.exists()


def test_standard_library_and_core_dependencies():
    """Verify that critical third-party libraries can be imported."""
    import numpy as np
    import pandas as pd
    import sklearn
    import matplotlib
    import seaborn as sns
    import joblib

    assert np.__version__ is not None
    assert pd.__version__ is not None
    assert sklearn.__version__ is not None
    assert matplotlib.__version__ is not None
    assert sns.__version__ is not None
    assert joblib.__version__ is not None
