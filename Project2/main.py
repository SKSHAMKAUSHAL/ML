"""Main Execution Entry Point.

Runs the end-to-end Breast Cancer Supervised Classification Pipeline:
1. Loads and validates the Wisconsin Diagnostic dataset.
2. Performs stratified 80:20 train/test splitting.
3. Conducts 5-fold Stratified Cross-Validation strictly on training data.
4. Fits all four algorithms (Logistic Regression, Decision Tree, Random Forest, KNN).
5. Evaluates out-of-sample performance on the holdout test set (pos_label=0).
6. Generates formatted comparison tables and visual diagnostic plots in results/.
7. Empirically selects the best candidate model based on clinical priority.
8. Persists the winning model artifact and metadata with SHA-256 verification in models/.
9. Demonstrates real-time sample inference on a holdout test sample.
"""

import sys
from pathlib import Path

# Ensure package root is in sys.path
_PACKAGE_PARENT = Path(__file__).resolve().parent / "src"
if str(_PACKAGE_PARENT) not in sys.path:
    sys.path.insert(0, str(_PACKAGE_PARENT))

import numpy as np

from breast_cancer_classifier import config
from breast_cancer_classifier.artifacts import load_model_artifact, save_model_artifact
from breast_cancer_classifier.data_loader import load_data, print_dataset_overview
from breast_cancer_classifier.evaluation import evaluate_model, select_best_model
from breast_cancer_classifier.inference import predict_single
from breast_cancer_classifier.models import get_all_models
from breast_cancer_classifier.preprocessing import split_data
from breast_cancer_classifier.reporting import generate_evaluation_artifacts
from breast_cancer_classifier.training import train_all_models


def run_pipeline() -> None:
    """Execute the complete machine learning lifecycle."""
    print("\n" + "=" * 80)
    print("BREAST CANCER CLASSIFICATION PIPELINE: SUPERVISED LEARNING BENCHMARK")
    print("=" * 80)

    # -------------------------------------------------------------------------
    # 1. Data Loading & Validation
    # -------------------------------------------------------------------------
    print("\n[Step 1/7] Loading and validating Wisconsin Diagnostic Breast Cancer dataset...")
    X, y = load_data()
    print_dataset_overview(X, y)

    # -------------------------------------------------------------------------
    # 2. Stratified Partitioning (80% Train, 20% Test)
    # -------------------------------------------------------------------------
    print("[Step 2/7] Partitioning dataset into stratified train and test sets...")
    X_train, X_test, y_train, y_test = split_data(
        X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE, stratify=True
    )
    print(f"  - Training samples: {len(X_train)} (80%)")
    print(f"  - Testing samples : {len(X_test)} (20%)")
    print(
        f"  - Train Malignant Ratio: {(y_train == config.LABEL_MALIGNANT).mean() * 100:.2f}%"
    )
    print(
        f"  - Test Malignant Ratio : {(y_test == config.LABEL_MALIGNANT).mean() * 100:.2f}%"
    )

    # -------------------------------------------------------------------------
    # 3. Model Training & 5-Fold Stratified Cross-Validation
    # -------------------------------------------------------------------------
    print("\n[Step 3/7] Training 4 model pipelines with 5-fold CV on training partition...")
    training_results = train_all_models(X_train, y_train, X_test)

    # -------------------------------------------------------------------------
    # 4. Out-of-Sample Test Set Evaluation
    # -------------------------------------------------------------------------
    print("[Step 4/7] Evaluating test set predictions (Prioritizing Malignant Recall, pos_label=0)...")
    evaluations = []
    probas_dict = {}

    for model_name, res in training_results.items():
        if not res.success or res.y_test_pred is None:
            print(f"  [SKIPPED] {model_name} due to training failure: {res.error_message}")
            continue

        evaluation = evaluate_model(
            model_name=model_name,
            y_true=y_test.values,
            y_pred=res.y_test_pred,
            y_proba=res.y_test_proba,
            fit_time_seconds=res.fit_time_seconds,
        )
        evaluations.append(evaluation)
        probas_dict[model_name] = res.y_test_proba

    # -------------------------------------------------------------------------
    # 5. Reporting & Artifact Generation
    # -------------------------------------------------------------------------
    print("\n[Step 5/7] Generating comparative reports and visualization charts...")
    comparison_df, saved_paths = generate_evaluation_artifacts(
        evaluations, y_test.values, probas_dict
    )

    print("\n" + "=" * 95)
    print("HOLDOUT TEST SET PERFORMANCE COMPARISON (Sorted by Clinical Priority)")
    print("=" * 95)
    print(
        comparison_df[
            [
                "Model",
                "Malignant Recall",
                "Malignant F1",
                "Malignant Precision",
                "Accuracy",
                "ROC-AUC",
                "False Negatives (FN)",
                "False Positives (FP)",
            ]
        ].to_string(index=False)
    )
    print("=" * 95)
    print(f"\nArtifacts saved in {config.RESULTS_DIR}:")
    for key, path in saved_paths.items():
        print(f"  - {key:<18}: {path.name}")

    # -------------------------------------------------------------------------
    # 6. Empirical Model Selection
    # -------------------------------------------------------------------------
    print("\n[Step 6/7] Empirically selecting best model based on clinical decision rules...")
    best_eval = select_best_model(evaluations)
    best_pipeline = training_results[best_eval.model_name].pipeline

    print(f"\n>>> Selected Winning Model: {best_eval.model_name} <<<")
    print(f"    - Malignant Recall    : {best_eval.malignant_recall:.4f}")
    print(f"    - Malignant F1-Score  : {best_eval.malignant_f1:.4f}")
    print(f"    - Malignant Precision : {best_eval.malignant_precision:.4f}")
    print(f"    - Overall Accuracy    : {best_eval.accuracy:.4f}")
    print(f"    - False Negatives (FN): {best_eval.fn} (missed cancer diagnoses)")
    print(f"    - False Positives (FP): {best_eval.fp} (false alarms)")

    # Save best model artifact and metadata
    saved_model_path, saved_meta_path = save_model_artifact(
        pipeline=best_pipeline,
        model_name=best_eval.model_name,
        feature_names=list(X.columns),
        metrics_summary={
            "test_malignant_recall": best_eval.malignant_recall,
            "test_malignant_f1": best_eval.malignant_f1,
            "test_malignant_precision": best_eval.malignant_precision,
            "test_accuracy": best_eval.accuracy,
            "test_roc_auc": best_eval.roc_auc,
            "test_false_negatives": best_eval.fn,
            "test_false_positives": best_eval.fp,
        },
    )

    # -------------------------------------------------------------------------
    # 7. Verification Inference on Real Held-Out Test Sample
    # -------------------------------------------------------------------------
    print("\n[Step 7/7] Running runtime inference verification on held-out test sample...")
    test_idx = 0
    test_sample = X_test.iloc[test_idx].tolist()
    true_class = y_test.iloc[test_idx]
    true_label = config.TARGET_MAP[true_class]

    # Predict using the saved model file path
    prediction_result = predict_single(
        model=saved_model_path,
        single_sample=test_sample,
        feature_names=list(X.columns),
    )

    print(f"\nTest Sample #{test_idx} Clinical Context:")
    print(f"  - Ground Truth Diagnosis : {true_label} ({true_class})")
    print(f"  - Model Predicted Class  : {prediction_result['predicted_label']} ({prediction_result['predicted_class_id']})")
    print(f"  - Predicted Probabilities: {prediction_result['probabilities']}")
    print(f"  - Model Confidence       : {prediction_result['confidence'] * 100:.2f}%")
    print(f"\nMedical Disclaimer Attached to Prediction:")
    print(f"  \"{prediction_result['disclaimer']}\"")

    print("\n" + "=" * 80)
    print("PIPELINE EXECUTION COMPLETED SUCCESSFULLY!")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    run_pipeline()
