"""Project Configuration Module.

Defines global constants, hyperparameters, path configurations, and label
mappings used across the breast cancer classification pipeline.
"""

from pathlib import Path
from typing import Dict

# ---------------------------------------------------------------------------
# Base Paths
# ---------------------------------------------------------------------------
# Root directory of the project (two levels up from this file: src/breast_cancer_classifier -> project_root)
BASE_DIR: Path = Path(__file__).resolve().parent.parent.parent

# Artifact and Results Directories
MODELS_DIR: Path = BASE_DIR / "models"
RESULTS_DIR: Path = BASE_DIR / "results"
NOTEBOOKS_DIR: Path = BASE_DIR / "notebooks"

# Ensure output directories exist
MODELS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Data & Splitting Parameters
# ---------------------------------------------------------------------------
RANDOM_STATE: int = 42
TEST_SIZE: float = 0.20  # 80% training, 20% testing
STRATIFY: bool = True    # Maintain class proportions across splits

# Expected dataset properties (Wisconsin Diagnostic Breast Cancer)
EXPECTED_SAMPLE_COUNT: int = 569
EXPECTED_FEATURE_COUNT: int = 30

# ---------------------------------------------------------------------------
# Class Label Mappings
# ---------------------------------------------------------------------------
# Scikit-learn encoding: 0 = Malignant, 1 = Benign
LABEL_MALIGNANT: int = 0
LABEL_BENIGN: int = 1

TARGET_MAP: Dict[int, str] = {
    LABEL_MALIGNANT: "Malignant",
    LABEL_BENIGN: "Benign",
}

REVERSE_TARGET_MAP: Dict[str, int] = {
    "Malignant": LABEL_MALIGNANT,
    "Benign": LABEL_BENIGN,
}

# In oncological diagnostics, Malignant (0) is the condition of primary clinical concern.
# For metrics such as precision, recall, and F1, the positive class must be set to 0.
POSITIVE_CLASS: int = LABEL_MALIGNANT
POSITIVE_CLASS_NAME: str = TARGET_MAP[POSITIVE_CLASS]

# ---------------------------------------------------------------------------
# Model Identification
# ---------------------------------------------------------------------------
MODEL_LOGISTIC_REGRESSION: str = "Logistic Regression"
MODEL_DECISION_TREE: str = "Decision Tree"
MODEL_RANDOM_FOREST: str = "Random Forest"
MODEL_KNN: str = "K-Nearest Neighbors"

ALL_MODELS = [
    MODEL_LOGISTIC_REGRESSION,
    MODEL_DECISION_TREE,
    MODEL_RANDOM_FOREST,
    MODEL_KNN,
]
