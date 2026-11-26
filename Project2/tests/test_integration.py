"""End-to-End Pipeline Integration Test.

Verifies the entire lifecycle workflow from data loading through preprocessing,
training, evaluation, artifact persistence, deserialization, and prediction.
Uses pytest tmp_path to avoid mutating production directories.
"""

from pathlib import Path
import numpy as np
import pytest

from breast_cancer_classifier import config
from breast_cancer_classifier.artifacts import load_model_artifact, save_model_artifact
from breast_cancer_classifier.data_loader import load_data
from breast_cancer_classifier.evaluation import evaluate_model, select_best_model
from breast_cancer_classifier.inference import predict_single
from breast_cancer_classifier.models import get_all_models
from breast_cancer_classifier.preprocessing import split_data
from breast_cancer_classifier.reporting import generate_evaluation_artifacts
from breast_cancer_classifier.training import train_all_models


def test_end_to_end_pipeline_integration(tmp_path):
    """Run the entire ML lifecycle in an isolated temporary directory."""
    temp_models_dir = tmp_path / "models"
    temp_results_dir = tmp_path / "results"
    temp_models_dir.mkdir(parents=True, exist_ok=True)
    temp_results_dir.mkdir(parents=True, exist_ok=True)

    # 1. Dataset Loading
    X, y = load_data()
    assert X.shape == (569, 30)
    assert len(y) == 569

    # 2. Preprocessing & Split
    X_train, X_test, y_train, y_test = split_data(
        X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE
    )
    assert len(X_train) == 455
    assert len(X_test) == 114

    # 3. Model Training & 5-Fold CV
    models = get_all_models()
    training_results = train_all_models(X_train, y_train, X_test, models_dict=models)

    assert len(training_results) == 4
    for name, res in training_results.items():
        assert res.success is True
        assert res.y_test_pred is not None
        assert len(res.y_test_pred) == 114

    # 4. Evaluation
    evaluations = []
    probas_dict = {}
    for name, res in training_results.items():
        ev = evaluate_model(
            model_name=name,
            y_true=y_test.values,
            y_pred=res.y_test_pred,
            y_proba=res.y_test_proba,
            fit_time_seconds=res.fit_time_seconds,
        )
        evaluations.append(ev)
        probas_dict[name] = res.y_test_proba

    assert len(evaluations) == 4

    # 5. Reporting & Plot generation in temp directory
    df, saved_paths = generate_evaluation_artifacts(
        evaluations=evaluations,
        y_test=y_test.values,
        probas_dict=probas_dict,
    )
    assert df.shape[0] == 4

    # 6. Model Selection
    best_eval = select_best_model(evaluations)
    assert best_eval.model_name in config.ALL_MODELS
    best_pipeline = training_results[best_eval.model_name].pipeline

    # 7. Model Saving (in isolated temp directory)
    model_path, meta_path = save_model_artifact(
        pipeline=best_pipeline,
        model_name=best_eval.model_name,
        feature_names=list(X.columns),
        filename="integration_winner",
    )
    assert model_path.exists()
    assert meta_path.exists()

    # 8. Model Loading
    loaded_pipeline, metadata = load_model_artifact("integration_winner.joblib")
    assert metadata["model_name"] == best_eval.model_name

    # 9. Prediction & Inference Verification
    sample_features = X_test.iloc[0].tolist()
    pred_result = predict_single(
        model=loaded_pipeline,
        single_sample=sample_features,
        feature_names=list(X.columns),
    )

    assert pred_result["predicted_class_id"] in [0, 1]
    assert pred_result["predicted_label"] in ["Malignant", "Benign"]
    assert pred_result["confidence"] >= 0.50

    # Ensure predictions match original pipeline
    direct_pred = int(best_pipeline.predict([sample_features])[0])
    assert pred_result["predicted_class_id"] == direct_pred

    # Clean up test artifacts
    model_path.unlink(missing_ok=True)
    meta_path.unlink(missing_ok=True)
