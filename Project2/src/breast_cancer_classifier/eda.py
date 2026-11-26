"""Exploratory Data Analysis (EDA) Module.

Generates visualizations and descriptive statistical analyses for the
Wisconsin Diagnostic Breast Cancer dataset, saving visual artifacts to the
results directory.
"""

import sys
from pathlib import Path
from typing import List, Optional

# Ensure package root is in sys.path when executed directly
_PACKAGE_PARENT = Path(__file__).resolve().parent.parent
if str(_PACKAGE_PARENT) not in sys.path:
    sys.path.insert(0, str(_PACKAGE_PARENT))

import matplotlib
# Use Agg backend for headless / server execution
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from breast_cancer_classifier import config
from breast_cancer_classifier.data_loader import load_data


def plot_class_distribution(
    y: pd.Series,
    output_path: Optional[Path] = None,
) -> Path:
    """Generate and save the diagnostic class distribution chart.

    Args:
        y: Target label Series (0=Malignant, 1=Benign).
        output_path: Optional destination file path.

    Returns:
        Path: Path to the saved plot image.
    """
    save_path = output_path or (config.RESULTS_DIR / "class_distribution.png")

    class_counts = y.value_counts().sort_index()
    labels = [config.TARGET_MAP[idx] for idx in class_counts.index]
    counts = class_counts.values
    percentages = [c / len(y) * 100 for c in counts]

    plt.figure(figsize=(7, 5))
    colors = ["#d9534f", "#5cb85c"]  # Red for Malignant, Green for Benign
    bars = plt.bar(labels, counts, color=colors, width=0.5, edgecolor="black", linewidth=1.2)

    # Annotate bars with counts and percentages
    for bar, count, pct in zip(bars, counts, percentages):
        height = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2.0,
            height + 8,
            f"{count} ({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
        )

    plt.title("Breast Cancer Diagnostic Class Distribution", fontsize=14, pad=15)
    plt.xlabel("Diagnostic Class", fontsize=12)
    plt.ylabel("Number of Biopsy Samples", fontsize=12)
    plt.ylim(0, max(counts) + 50)
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()

    plt.savefig(save_path, dpi=300)
    plt.close()
    return save_path


def plot_feature_distributions(
    X: pd.DataFrame,
    y: pd.Series,
    selected_features: Optional[List[str]] = None,
    output_path: Optional[Path] = None,
) -> Path:
    """Generate and save distribution plots for representative morphological features.

    Args:
        X: Feature DataFrame.
        y: Target label Series.
        selected_features: List of feature names to visualize.
        output_path: Destination file path.

    Returns:
        Path: Path to the saved figure.
    """
    save_path = output_path or (config.RESULTS_DIR / "feature_distributions.png")

    if selected_features is None:
        selected_features = [
            "mean radius",
            "mean texture",
            "mean perimeter",
            "mean concavity",
        ]

    # Temporary dataframe for plotting only (never mutates model training inputs)
    plot_df = X[selected_features].copy()
    plot_df["Diagnosis"] = y.map(config.TARGET_MAP)

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    axes = axes.flatten()

    palette = {"Malignant": "#d9534f", "Benign": "#5cb85c"}

    for idx, feature in enumerate(selected_features):
        ax = axes[idx]
        sns.kdeplot(
            data=plot_df,
            x=feature,
            hue="Diagnosis",
            palette=palette,
            fill=True,
            common_norm=False,
            alpha=0.4,
            linewidth=2,
            ax=ax,
        )
        ax.set_title(f"Distribution: {feature.title()}", fontsize=12, fontweight="bold")
        ax.set_xlabel(feature, fontsize=11)
        ax.set_ylabel("Density", fontsize=11)
        ax.grid(True, linestyle="--", alpha=0.4)

    plt.suptitle(
        "Morphological Feature Densities by Diagnostic Class",
        fontsize=15,
        fontweight="bold",
        y=1.00,
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    return save_path


def plot_correlation_heatmap(
    X: pd.DataFrame,
    feature_subset: Optional[List[str]] = None,
    output_path: Optional[Path] = None,
) -> Path:
    """Compute and save the correlation heatmap strictly across input features.

    NOTE: Target labels are strictly excluded to avoid data leakage or improper usage.

    Args:
        X: Feature DataFrame.
        feature_subset: Optional subset of features to include (defaults to 10 'mean' features).
        output_path: Destination file path.

    Returns:
        Path: Path to the saved heatmap image.
    """
    save_path = output_path or (config.RESULTS_DIR / "correlation_heatmap.png")

    if feature_subset is None:
        # Default to the 10 core 'mean' morphological features for readable visualization
        feature_subset = [c for c in X.columns if "mean" in c]

    corr_matrix = X[feature_subset].corr()

    plt.figure(figsize=(10, 8))
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))  # Mask upper triangle

    sns.heatmap(
        corr_matrix,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8},
    )
    plt.title(
        "Feature Correlation Heatmap (Mean Nuclear Characteristics)",
        fontsize=14,
        pad=15,
    )
    plt.xticks(rotation=45, ha="right", fontsize=10)
    plt.yticks(rotation=0, fontsize=10)
    plt.tight_layout()

    plt.savefig(save_path, dpi=300)
    plt.close()
    return save_path


def run_eda() -> None:
    """Execute the full EDA workflow and save all visual artifacts."""
    print("Loading dataset for exploratory data analysis...")
    X, y = load_data()

    print(f"Generating class distribution plot -> {config.RESULTS_DIR / 'class_distribution.png'}")
    plot_class_distribution(y)

    print(f"Generating feature distribution plots -> {config.RESULTS_DIR / 'feature_distributions.png'}")
    plot_feature_distributions(X, y)

    print(f"Generating feature correlation heatmap -> {config.RESULTS_DIR / 'correlation_heatmap.png'}")
    plot_correlation_heatmap(X)

    print("EDA visual outputs generated and saved successfully!")


if __name__ == "__main__":
    run_eda()
