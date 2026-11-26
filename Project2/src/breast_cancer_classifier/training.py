"""Model Training & Cross-Validation Module.

Handles:
1. 5-fold Stratified Cross-Validation strictly on the training partition.
2. Model fitting on training data (X_train, y_train).
3. Test set prediction generation (y_pred, y_proba).
4. Training wall-clock execution timing.
5. Robust error handling ensuring failures never produce fabricated results.
"""

import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

# Prevent joblib loky warning on modern Windows where wmic is deprecated
if "LOKY_MAX_CPU_COUNT" not in os.environ:
    os.environ["LOKY_MAX_CPU_COUNT"] = str(os.cpu_count() or 4)

# Ensure package root is in sys.path when executed directly
_PACKAGE_PARENT = Path(__file__).resolve().parent.parent
if str(_PACKAGE_PARENT) not in sys.path:
    sys.path.insert(0, str(_PACKAGE_PARENT))

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, make_scorer, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from breast_cancer_classifier import config
from breast_cancer_classifier.data_loader import load_data
from breast_cancer_classifier.models import get_all_models
from breast_cancer_classifier.preprocessing import split_data


@dataclass
class TrainingResult:
    """Container holding model training outputs, timing, and predictions."""

    model_name: str
    pipeline: Optional[Pipeline]
    fit_time_seconds: float
    y_test_pred: Optional[np.ndarray]
    y_test_proba: Optional[np.ndarray]
    cv_metrics: Dict[str, Dict[str, float]]
    success: bool
    error_message: Optional[str] = None


def perform_cross_validation(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_splits: int = 5,
    random_state: int = config.RANDOM_STATE,
) -> Dict[str, Dict[str, float]]:
    """Perform 5-fold Stratified Cross-Validation on the training partition.

    Note: Cross-validation operates strictly on (X_train, y_train). The test set
    (X_test, y_test) is NEVER exposed during this process.

    Args:
        pipeline: Scikit-learn Pipeline (unfitted or cloned).
        X_train: Training features.
        y_train: Training target labels.
        n_splits: Number of cross-validation folds (default 5).
        random_state: Seed for fold shuffling.

    Returns:
        Dict[str, Dict[str, float]]: Dictionary mapping metric names to {'mean': float, 'std': float}.
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    # Define custom scorers honoring Malignant (0) as the positive class
    scoring = {
        "malignant_recall": make_scorer(
            recall_score, pos_label=config.POSITIVE_CLASS
        ),
        "malignant_precision": make_scorer(
            precision_score, pos_label=config.POSITIVE_CLASS, zero_division=0
        ),
        "malignant_f1": make_scorer(
            f1_score, pos_label=config.POSITIVE_CLASS, zero_division=0
        ),
        "accuracy": "accuracy",
        "roc_auc": "roc_auc",
    }

    cv_results = cross_validate(
        estimator=pipeline,
        X=X_train,
        y=y_train,
        cv=skf,
        scoring=scoring,
        n_jobs=-1,
        return_train_score=False,
    )

    aggregated_metrics: Dict[str, Dict[str, float]] = {}
    for metric_key in scoring.keys():
        test_scores = cv_results[f"test_{metric_key}"]
        aggregated_metrics[metric_key] = {
            "mean": float(np.mean(test_scores)),
            "std": float(np.std(test_scores)),
        }

    return aggregated_metrics


def train_single_model(
    model_name: str,
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    n_splits: int = 5,
) -> TrainingResult:
    """Train a single model pipeline, evaluate CV performance, and generate test predictions.

    Args:
        model_name: Identifier for the model.
        pipeline: Scikit-learn Pipeline.
        X_train: Training features.
        y_train: Training targets.
        X_test: Testing features (used ONLY for generating predictions after fitting).
        n_splits: Folds for cross-validation on training data.

    Returns:
        TrainingResult: Comprehensive training outcome container.
    """
    print(f"--> Training {model_name}...")
    try:
        # Step 1: 5-Fold Stratified CV on training set
        cv_metrics = perform_cross_validation(
            pipeline=pipeline,
            X_train=X_train,
            y_train=y_train,
            n_splits=n_splits,
        )

        # Step 2: Fit on entire training partition and measure wall-clock duration
        start_time = time.perf_counter()
        pipeline.fit(X_train, y_train)
        fit_duration = time.perf_counter() - start_time

        # Step 3: Generate predictions on holdout test set
        y_test_pred = pipeline.predict(X_test)

        # Collect class probabilities if supported
        y_test_proba = None
        if hasattr(pipeline, "predict_proba"):
            y_test_proba = pipeline.predict_proba(X_test)

        print(
            f"    [Done] {model_name} fitted in {fit_duration:.4f}s | "
            f"CV Malignant Recall: {cv_metrics['malignant_recall']['mean']:.4f} "
            f"(+/- {cv_metrics['malignant_recall']['std']:.4f})"
        )

        return TrainingResult(
            model_name=model_name,
            pipeline=pipeline,
            fit_time_seconds=fit_duration,
            y_test_pred=y_test_pred,
            y_test_proba=y_test_proba,
            cv_metrics=cv_metrics,
            success=True,
        )

    except Exception as exc:
        print(f"    [ERROR] Training failed for {model_name}: {exc}")
        return TrainingResult(
            model_name=model_name,
            pipeline=None,
            fit_time_seconds=0.0,
            y_test_pred=None,
            y_test_proba=None,
            cv_metrics={},
            success=False,
            error_message=str(exc),
        )


def train_all_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    models_dict: Optional[Dict[str, Pipeline]] = None,
) -> Dict[str, TrainingResult]:
    """Train all configured models sequentially.

    Args:
        X_train: Training features.
        y_train: Training targets.
        X_test: Testing features.
        models_dict: Optional dictionary of models (defaults to models.get_all_models()).

    Returns:
        Dict[str, TrainingResult]: Mapping from model names to their TrainingResult containers.
    """
    if models_dict is None:
        models_dict = get_all_models()

    results: Dict[str, TrainingResult] = {}
    print("\n" + "=" * 70)
    print("STARTING MODEL TRAINING & 5-FOLD STRATIFIED CROSS-VALIDATION")
    print("=" * 70)

    for name, pipeline in models_dict.items():
        result = train_single_model(
            model_name=name,
            pipeline=pipeline,
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
        )
        results[name] = result

    print("=" * 70 + "\n")
    return results


if __name__ == "__main__":
    features, labels = load_data()
    X_tr, X_te, y_tr, y_te = split_data(features, labels)
    all_results = train_all_models(X_tr, y_tr, X_te)
