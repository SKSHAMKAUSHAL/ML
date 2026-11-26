"""Unit Tests for Models Factory Module."""

import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from breast_cancer_classifier.config import (
    ALL_MODELS,
    MODEL_DECISION_TREE,
    MODEL_KNN,
    MODEL_LOGISTIC_REGRESSION,
    MODEL_RANDOM_FOREST,
    RANDOM_STATE,
)
from breast_cancer_classifier.models import (
    get_all_models,
    get_decision_tree_pipeline,
    get_knn_pipeline,
    get_logistic_regression_pipeline,
    get_random_forest_pipeline,
)


def test_get_all_models_contains_expected_keys():
    """Verify get_all_models returns exactly the four configured models."""
    models_dict = get_all_models()
    assert set(models_dict.keys()) == set(ALL_MODELS)
    assert len(models_dict) == 4


def test_models_are_scikit_learn_pipelines():
    """Verify that every model is a Scikit-Learn Pipeline."""
    models_dict = get_all_models()
    for name, pipeline in models_dict.items():
        assert isinstance(pipeline, Pipeline), f"{name} is not an instance of Pipeline"
        assert hasattr(pipeline, "fit")
        assert hasattr(pipeline, "predict")
        assert hasattr(pipeline, "predict_proba")


def test_logistic_regression_pipeline_configuration():
    """Verify Logistic Regression scaling and hyperparameters."""
    pipeline = get_logistic_regression_pipeline()
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]

    # Verify scaling is included
    assert "scaler" in preprocessor.named_steps
    assert isinstance(preprocessor.named_steps["scaler"], StandardScaler)

    # Verify classifier hyperparameters
    assert isinstance(classifier, LogisticRegression)
    assert classifier.max_iter >= 5000
    assert classifier.random_state == RANDOM_STATE


def test_decision_tree_pipeline_configuration():
    """Verify Decision Tree has NO scaling and has controlled depth."""
    pipeline = get_decision_tree_pipeline()
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]

    # Verify scaling is NOT included
    assert "scaler" not in preprocessor.named_steps

    # Verify classifier hyperparameters
    assert isinstance(classifier, DecisionTreeClassifier)
    assert classifier.random_state == RANDOM_STATE
    assert classifier.max_depth == 5


def test_random_forest_pipeline_configuration():
    """Verify Random Forest has NO scaling and 300 estimators."""
    pipeline = get_random_forest_pipeline()
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]

    # Verify scaling is NOT included
    assert "scaler" not in preprocessor.named_steps

    # Verify classifier hyperparameters
    assert isinstance(classifier, RandomForestClassifier)
    assert classifier.n_estimators == 300
    assert classifier.random_state == RANDOM_STATE


def test_knn_pipeline_configuration():
    """Verify KNN has scaling and k=5 neighbors."""
    pipeline = get_knn_pipeline()
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]

    # Verify scaling is included
    assert "scaler" in preprocessor.named_steps
    assert isinstance(preprocessor.named_steps["scaler"], StandardScaler)

    # Verify classifier hyperparameters
    assert isinstance(classifier, KNeighborsClassifier)
    assert classifier.n_neighbors == 5
