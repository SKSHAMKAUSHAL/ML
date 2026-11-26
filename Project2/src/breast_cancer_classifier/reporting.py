"""Reporting Module.

Responsible for:
1. Building formatted tabular comparisons across all models.
2. Exporting results to CSV (results/model_comparison.csv).
3. Visualizing individual and multi-panel Confusion Matrices.
4. Plotting comparative bar charts for Accuracy, Precision, Recall, and F1.
5. Rendering Malignant ROC Curves.
"""

import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Ensure package root is in sys.path when executed directly
_PACKAGE_PARENT = Path(__file__).resolve().parent.parent
if str(_PACKAGE_PARENT) not in sys.path:
    sys.path.insert(0, str(_PACKAGE_PARENT))

import matplotlib
# Headless rendering
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import roc_curve

from breast_cancer_classifier import config
from breast_cancer_classifier.evaluation import ModelEvaluation


def create_comparison_table(evaluations: List[ModelEvaluation]) -> pd.DataFrame:
    """Construct a clean, sorted comparison DataFrame from a list of model evaluations.

    Args:
        evaluations: List of ModelEvaluation instances.

    Returns:
        pd.DataFrame: Formatted comparison table sorted by Malignant Recall then F1.
    """
    rows = []
    for ev in evaluations:
        rows.append(
            {
                "Model": ev.model_name,
                "Malignant Recall": ev.malignant_recall,
                "Malignant F1": ev.malignant_f1,
                "Malignant Precision": ev.malignant_precision,
                "Accuracy": ev.accuracy,
                "ROC-AUC": ev.roc_auc,
                "False Negatives (FN)": ev.fn,
                "False Positives (FP)": ev.fp,
                "True Malignant (TP)": ev.tp,
                "True Benign (TN)": ev.tn,
                "Fit Time (s)": round(ev.fit_time_seconds, 4),
            }
        )

    df = pd.DataFrame(rows)
    # Sort strictly by clinical priority
    df = df.sort_values(
        by=["Malignant Recall", "Malignant F1", "Malignant Precision", "Accuracy"],
        ascending=False,
    ).reset_index(drop=True)

    return df


def save_comparison_table_csv(
    df: pd.DataFrame,
    output_path: Optional[Path] = None,
) -> Path:
    """Save the model comparison DataFrame to CSV.

    Args:
        df: Comparison DataFrame.
        output_path: Optional destination path (defaults to results/model_comparison.csv).

    Returns:
        Path: Path to the saved CSV file.
    """
    save_path = output_path or (config.RESULTS_DIR / "model_comparison.csv")
    df.to_csv(save_path, index=False)
    return save_path


def plot_confusion_matrices(
    evaluations: List[ModelEvaluation],
    output_path: Optional[Path] = None,
) -> Path:
    """Plot 2x2 confusion matrices for all evaluated models in a 2x2 subplot grid.

    Args:
        evaluations: List of ModelEvaluation instances.
        output_path: Destination figure path.

    Returns:
        Path: Path to saved figure.
    """
    save_path = output_path or (config.RESULTS_DIR / "confusion_matrices.png")

    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    axes = axes.flatten()

    class_names = ["Malignant (0)", "Benign (1)"]

    for idx, ev in enumerate(evaluations):
        ax = axes[idx]
        cm = ev.confusion_matrix

        # Annotations showing exact numbers and percentages
        annot = np.array(
            [
                [
                    f"TP = {cm[0, 0]}\n({cm[0, 0] / cm.sum() * 100:.1f}%)",
                    f"FN = {cm[0, 1]}\n({cm[0, 1] / cm.sum() * 100:.1f}%)",
                ],
                [
                    f"FP = {cm[1, 0]}\n({cm[1, 0] / cm.sum() * 100:.1f}%)",
                    f"TN = {cm[1, 1]}\n({cm[1, 1] / cm.sum() * 100:.1f}%)",
                ],
            ]
        )

        sns.heatmap(
            cm,
            annot=annot,
            fmt="",
            cmap="Blues",
            cbar=False,
            xticklabels=class_names,
            yticklabels=class_names,
            ax=ax,
            linewidths=1.0,
            linecolor="black",
        )
        ax.set_title(
            f"{ev.model_name}\n(Recall: {ev.malignant_recall:.3f} | FN: {ev.fn})",
            fontsize=12,
            fontweight="bold",
        )
        ax.set_xlabel("Predicted Diagnosis", fontsize=10)
        ax.set_ylabel("True Diagnosis", fontsize=10)

    plt.suptitle("Confusion Matrices Across Models (Holdout Test Set, N=114)", fontsize=14, y=0.98)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    return save_path


def plot_accuracy_comparison(
    df: pd.DataFrame,
    output_path: Optional[Path] = None,
) -> Path:
    """Plot and save bar chart comparing model test set accuracy.

    Args:
        df: Comparison DataFrame.
        output_path: Destination file path.

    Returns:
        Path: Path to saved plot.
    """
    save_path = output_path or (config.RESULTS_DIR / "accuracy_comparison.png")

    plt.figure(figsize=(8, 5))
    bars = plt.bar(
        df["Model"],
        df["Accuracy"],
        color="#337ab7",
        width=0.5,
        edgecolor="black",
    )

    for bar in bars:
        h = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + 0.01,
            f"{h:.4f}",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    plt.title("Holdout Test Accuracy Comparison", fontsize=13, pad=12)
    plt.xlabel("Supervised Model", fontsize=11)
    plt.ylabel("Accuracy", fontsize=11)
    plt.ylim(0.85, 1.05)
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()

    plt.savefig(save_path, dpi=300)
    plt.close()
    return save_path


def plot_precision_recall_f1(
    df: pd.DataFrame,
    output_path: Optional[Path] = None,
) -> Path:
    """Plot grouped bar chart comparing Malignant Precision, Recall, and F1 across models.

    Args:
        df: Comparison DataFrame.
        output_path: Destination file path.

    Returns:
        Path: Path to saved figure.
    """
    save_path = output_path or (config.RESULTS_DIR / "precision_recall_f1_comparison.png")

    models = df["Model"].tolist()
    x = np.arange(len(models))
    width = 0.25

    plt.figure(figsize=(10, 6))

    plt.bar(
        x - width,
        df["Malignant Precision"],
        width,
        label="Malignant Precision",
        color="#5bc0de",
        edgecolor="black",
    )
    plt.bar(
        x,
        df["Malignant Recall"],
        width,
        label="Malignant Recall (Priority)",
        color="#d9534f",
        edgecolor="black",
    )
    plt.bar(
        x + width,
        df["Malignant F1"],
        width,
        label="Malignant F1-Score",
        color="#5cb85c",
        edgecolor="black",
    )

    plt.title("Malignant Class (pos_label=0) Clinical Metrics Comparison", fontsize=14, pad=15)
    plt.xticks(x, models, fontsize=10)
    plt.ylabel("Score", fontsize=11)
    plt.ylim(0.80, 1.05)
    plt.legend(loc="lower right", framealpha=0.9)
    plt.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()

    plt.savefig(save_path, dpi=300)
    plt.close()
    return save_path


def plot_roc_curves(
    evaluations: List[ModelEvaluation],
    y_test: np.ndarray,
    probas_dict: Dict[str, np.ndarray],
    output_path: Optional[Path] = None,
) -> Path:
    """Plot ROC curves strictly for Malignant class discrimination.

    Args:
        evaluations: List of ModelEvaluation instances.
        y_test: Ground truth test targets.
        probas_dict: Mapping of model names to predicted probability arrays.
        output_path: Destination file path.

    Returns:
        Path: Path to saved figure.
    """
    save_path = output_path or (config.RESULTS_DIR / "roc_curves.png")

    plt.figure(figsize=(8, 6))
    y_binary_malignant = (np.asarray(y_test) == config.POSITIVE_CLASS).astype(int)

    for ev in evaluations:
        name = ev.model_name
        if name in probas_dict and probas_dict[name] is not None:
            p_malignant = probas_dict[name][:, config.POSITIVE_CLASS]
            fpr, tpr, _ = roc_curve(y_binary_malignant, p_malignant)
            plt.plot(
                fpr,
                tpr,
                lw=2,
                label=f"{name} (AUC = {ev.roc_auc:.4f})",
            )

    plt.plot([0, 1], [0, 1], color="gray", linestyle="--", lw=1.5, label="Random Guess")
    plt.title("Malignant Discrimination ROC Curves (Holdout Test Set)", fontsize=13, pad=12)
    plt.xlabel("False Positive Rate (1 - Specificity)", fontsize=11)
    plt.ylabel("True Positive Rate (Malignant Recall / Sensitivity)", fontsize=11)
    plt.legend(loc="lower right")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()

    plt.savefig(save_path, dpi=300)
    plt.close()
    return save_path


def generate_evaluation_artifacts(
    evaluations: List[ModelEvaluation],
    y_test: np.ndarray,
    probas_dict: Dict[str, np.ndarray],
) -> Tuple[pd.DataFrame, Dict[str, Path]]:
    """Generate and save all tabular and visual artifacts for model comparison.

    Returns:
        Tuple[pd.DataFrame, Dict[str, Path]]: Comparison table and dictionary of saved paths.
    """
    df = create_comparison_table(evaluations)
    saved_paths: Dict[str, Path] = {}

    saved_paths["csv"] = save_comparison_table_csv(df)
    saved_paths["confusion_matrices"] = plot_confusion_matrices(evaluations)
    saved_paths["accuracy_chart"] = plot_accuracy_comparison(df)
    saved_paths["prf_chart"] = plot_precision_recall_f1(df)
    saved_paths["roc_curves"] = plot_roc_curves(evaluations, y_test, probas_dict)

    return df, saved_paths
