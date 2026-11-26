"""Model Evaluation Module.

Computes comprehensive clinical performance metrics with strict prioritization
of Malignant class (pos_label=0).

Key Oncology Considerations:
- Target 0 = Malignant (cancerous), Target 1 = Benign.
- A False Negative (FN, cm[0, 1]) means a patient with malignant cancer is misdiagnosed
  as benign. This is the most dangerous diagnostic error.
- A False Positive (FP, cm[1, 0]) causes patient anxiety and unnecessary biopsies,
  but does not risk delayed life-saving intervention.
- Therefore, Malignant Recall is the primary evaluation metric.
"""

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

# Ensure package root is in sys.path when executed directly
_PACKAGE_PARENT = Path(__file__).resolve().parent.parent
if str(_PACKAGE_PARENT) not in sys.path:
    sys.path.insert(0, str(_PACKAGE_PARENT))

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from breast_cancer_classifier import config


@dataclass
class ModelEvaluation:
    """Structured container holding all evaluation metrics for a single model."""

    model_name: str
    accuracy: float
    malignant_precision: float
    malignant_recall: float
    malignant_f1: float
    roc_auc: float
    confusion_matrix: np.ndarray  # Shape (2, 2): [[TP, FN], [FP, TN]] relative to Malignant
    tp: int  # True Malignant (correctly diagnosed cancer)
    fn: int  # False Benign (missed cancer - critical danger)
    fp: int  # False Malignant (benign misclassified as cancer)
    tn: int  # True Benign (correctly diagnosed non-cancer)
    fit_time_seconds: float
    classification_report_text: str


def calculate_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Calculate all classification metrics ensuring pos_label=0 for Malignant metrics.

    Args:
        y_true: Ground truth target labels (0=Malignant, 1=Benign).
        y_pred: Model predicted labels.
        y_proba: Model predicted class probabilities (shape: [N, 2]).

    Returns:
        Dict[str, Any]: Dictionary of scalar metrics, confusion matrix, and counts.
    """
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)

    acc = float(accuracy_score(y_true_arr, y_pred_arr))

    # Calculate Malignant-specific metrics using pos_label=0
    prec = float(
        precision_score(
            y_true_arr,
            y_pred_arr,
            pos_label=config.POSITIVE_CLASS,
            zero_division=0,
        )
    )
    rec = float(
        recall_score(
            y_true_arr,
            y_pred_arr,
            pos_label=config.POSITIVE_CLASS,
            zero_division=0,
        )
    )
    f1 = float(
        f1_score(
            y_true_arr,
            y_pred_arr,
            pos_label=config.POSITIVE_CLASS,
            zero_division=0,
        )
    )

    # Calculate ROC-AUC specifically for Malignant discrimination
    # Binary ground truth: Malignant = 1, Benign = 0
    # Predicted score: Model probability for class 0 (Malignant)
    roc_auc = float("nan")
    if y_proba is not None and y_proba.ndim == 2 and y_proba.shape[1] >= 2:
        y_binary_malignant = (y_true_arr == config.POSITIVE_CLASS).astype(int)
        p_malignant = y_proba[:, config.POSITIVE_CLASS]
        roc_auc = float(roc_auc_score(y_binary_malignant, p_malignant))

    # Explicit 2x2 confusion matrix with labels [0, 1]
    # cm[0, 0] = True 0, Pred 0  -> True Malignant (TP)
    # cm[0, 1] = True 0, Pred 1  -> False Benign (FN, missed cancer)
    # cm[1, 0] = True 1, Pred 0  -> False Malignant (FP)
    # cm[1, 1] = True 1, Pred 1  -> True Benign (TN)
    cm = confusion_matrix(
        y_true_arr,
        y_pred_arr,
        labels=[config.LABEL_MALIGNANT, config.LABEL_BENIGN],
    )
    tp = int(cm[0, 0])
    fn = int(cm[0, 1])
    fp = int(cm[1, 0])
    tn = int(cm[1, 1])

    report_text = classification_report(
        y_true_arr,
        y_pred_arr,
        labels=[config.LABEL_MALIGNANT, config.LABEL_BENIGN],
        target_names=["Malignant (0)", "Benign (1)"],
        digits=4,
    )

    return {
        "accuracy": acc,
        "malignant_precision": prec,
        "malignant_recall": rec,
        "malignant_f1": f1,
        "roc_auc": roc_auc,
        "confusion_matrix": cm,
        "tp": tp,
        "fn": fn,
        "fp": fp,
        "tn": tn,
        "classification_report_text": report_text,
    }


def evaluate_model(
    model_name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray] = None,
    fit_time_seconds: float = 0.0,
) -> ModelEvaluation:
    """Evaluate a single trained model and wrap results into a ModelEvaluation dataclass."""
    metrics = calculate_metrics(y_true, y_pred, y_proba)
    return ModelEvaluation(
        model_name=model_name,
        accuracy=metrics["accuracy"],
        malignant_precision=metrics["malignant_precision"],
        malignant_recall=metrics["malignant_recall"],
        malignant_f1=metrics["malignant_f1"],
        roc_auc=metrics["roc_auc"],
        confusion_matrix=metrics["confusion_matrix"],
        tp=metrics["tp"],
        fn=metrics["fn"],
        fp=metrics["fp"],
        tn=metrics["tn"],
        fit_time_seconds=fit_time_seconds,
        classification_report_text=metrics["classification_report_text"],
    )


def select_best_model(evaluations: List[ModelEvaluation]) -> ModelEvaluation:
    """Select the best candidate model based strictly on measured clinical metrics.

    Decision Hierarchy:
    1. Primary: Malignant Recall (minimizing False Negatives).
    2. Secondary: Malignant F1-Score (balance between recall and precision).
    3. Tertiary: Malignant Precision (minimizing False Alarms).
    4. Quaternary: Overall Accuracy.

    Args:
        evaluations: List of ModelEvaluation objects for all compared models.

    Returns:
        ModelEvaluation: The empirically selected best model.
    """
    if not evaluations:
        raise ValueError("Cannot select best model from empty evaluation list.")

    # Sort descending by priority criteria
    ranked = sorted(
        evaluations,
        key=lambda m: (
            m.malignant_recall,
            m.malignant_f1,
            m.malignant_precision,
            m.accuracy,
        ),
        reverse=True,
    )
    return ranked[0]
