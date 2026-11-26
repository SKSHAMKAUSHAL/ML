"""Unit Tests for Exploratory Data Analysis (EDA) Module."""

from breast_cancer_classifier.data_loader import load_data
from breast_cancer_classifier.eda import (
    plot_class_distribution,
    plot_correlation_heatmap,
    plot_feature_distributions,
)


def test_eda_plot_generators(tmp_path):
    """Verify that EDA functions generate and write valid image files."""
    X, y = load_data()

    class_plot_path = tmp_path / "test_class_dist.png"
    feat_plot_path = tmp_path / "test_feat_dist.png"
    corr_plot_path = tmp_path / "test_corr_dist.png"

    # Test class distribution plotting
    p1 = plot_class_distribution(y, output_path=class_plot_path)
    assert p1.exists()
    assert p1.stat().st_size > 1000

    # Test feature distributions plotting
    p2 = plot_feature_distributions(X, y, output_path=feat_plot_path)
    assert p2.exists()
    assert p2.stat().st_size > 1000

    # Test correlation heatmap plotting
    p3 = plot_correlation_heatmap(X, output_path=corr_plot_path)
    assert p3.exists()
    assert p3.stat().st_size > 1000
