"""Unit Tests for Evaluation Module."""

import numpy as np
import pytest

from breast_cancer_classifier import config
from breast_cancer_classifier.evaluation import (
    ModelEvaluation,
    calculate_metrics,
    evaluate_model,
    select_best_model,
)


def test_calculate_metrics_strictly_uses_pos_label_zero():
    """Verify that malignant recall and precision strictly use pos_label=0 (Malignant).

    Asymmetric test case:
    y_true: 3 Malignant (0), 2 Benign (1) -> [0, 0, 0, 1, 1]
    y_pred: [0, 0, 1, 1, 1]
    Malignant metrics:
      - 2 TP (diagnosed 0), 1 FN (missed cancer, diagnosed 1) -> Recall = 2/3 ≈ 0.6667
      - 2 TP, 0 FP (no benign called 0)                       -> Precision = 2/2 = 1.0
    Benign metrics:
      - 2 TN, 0 FP -> Recall = 2/2 = 1.0 (Benign recall is 1.0, Malignant recall is 0.667)
    """
    y_true = np.array([0, 0, 0, 1, 1])
    y_pred = np.array([0, 0, 1, 1, 1])

    metrics = calculate_metrics(y_true, y_pred)

    assert metrics["malignant_recall"] == pytest.approx(2.0 / 3.0)
    assert metrics["malignant_precision"] == pytest.approx(1.0)
    assert metrics["tp"] == 2
    assert metrics["fn"] == 1
    assert metrics["fp"] == 0
    assert metrics["tn"] == 2
    assert metrics["accuracy"] == pytest.approx(4.0 / 5.0)


def test_metrics_bounded_between_zero_and_one():
    """Verify that all metrics are mathematically bounded in [0, 1]."""
    y_true = np.array([0, 1, 0, 1, 0, 1])
    y_pred = np.array([0, 1, 1, 1, 0, 0])
    y_proba = np.array([[0.8, 0.2], [0.1, 0.9], [0.4, 0.6], [0.3, 0.7], [0.9, 0.1], [0.6, 0.4]])

    metrics = calculate_metrics(y_true, y_pred, y_proba)
    for key in ["accuracy", "malignant_precision", "malignant_recall", "malignant_f1", "roc_auc"]:
        val = metrics[key]
        assert 0.0 <= val <= 1.0, f"Metric {key} out of bounds: {val}"


def test_roc_auc_calculation():
    """Verify ROC-AUC calculation for class 0 with probabilities."""
    y_true = np.array([0, 0, 1, 1])
    # Probabilities for [class 0, class 1]
    y_proba = np.array(
        [
            [0.9, 0.1],  # True 0, high p0
            [0.8, 0.2],  # True 0, high p0
            [0.2, 0.8],  # True 1, low p0
            [0.1, 0.9],  # True 1, low p0
        ]
    )
    y_pred = np.array([0, 0, 1, 1])

    metrics = calculate_metrics(y_true, y_pred, y_proba)
    assert metrics["roc_auc"] == pytest.approx(1.0)


def test_confusion_matrix_structure():
    """Verify confusion matrix orientation: [[TP, FN], [FP, TN]]."""
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 1, 0, 1])

    metrics = calculate_metrics(y_true, y_pred)
    cm = metrics["confusion_matrix"]

    assert cm.shape == (2, 2)
    assert cm[0, 0] == 1  # TP
    assert cm[0, 1] == 1  # FN
    assert cm[1, 0] == 1  # FP
    assert cm[1, 1] == 1  # TN


def test_evaluation_handles_edge_cases_zero_division():
    """Verify evaluation handles zero true positives without division-by-zero crashes."""
    # Case: Model predicts all Benign (1), 0 malignant predictions
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([1, 1, 1, 1])

    metrics = calculate_metrics(y_true, y_pred)
    assert metrics["malignant_recall"] == 0.0
    assert metrics["malignant_precision"] == 0.0
    assert metrics["malignant_f1"] == 0.0
    assert metrics["tp"] == 0
    assert metrics["fn"] == 2
    assert metrics["accuracy"] == 0.5


def test_select_best_model_prioritizes_malignant_recall():
    """Verify that select_best_model chooses the model with highest Malignant Recall."""
    # Model A: High accuracy, lower malignant recall
    eval_a = ModelEvaluation(
        model_name="Model A",
        accuracy=0.98,
        malignant_precision=0.99,
        malignant_recall=0.90,
        malignant_f1=0.94,
        roc_auc=0.98,
        confusion_matrix=np.array([[38, 4], [0, 72]]),
        tp=38,
        fn=4,
        fp=0,
        tn=72,
        fit_time_seconds=0.1,
        classification_report_text="",
    )

    # Model B: Slightly lower accuracy, but HIGHER malignant recall (0 missed cancer)
    eval_b = ModelEvaluation(
        model_name="Model B",
        accuracy=0.96,
        malignant_precision=0.93,
        malignant_recall=0.98,
        malignant_f1=0.95,
        roc_auc=0.99,
        confusion_matrix=np.array([[41, 1], [3, 69]]),
        tp=41,
        fn=1,
        fp=3,
        tn=69,
        fit_time_seconds=0.1,
        classification_report_text="",
    )

    best = select_best_model([eval_a, eval_b])
    assert best.model_name == "Model B"
