"""Artifact Management Module.

Responsible for:
1. Securely serializing trained Scikit-Learn pipelines via joblib.
2. Generating and storing rich JSON metadata (package versions, feature schema, metrics, SHA-256 checksum).
3. Securely deserializing models with path-traversal guards and checksum verification.
4. Enforcing boundaries to reject untrusted, unverified third-party serialized files.
"""

import hashlib
import json
import os
import platform
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

# Ensure package root is in sys.path when executed directly
_PACKAGE_PARENT = Path(__file__).resolve().parent.parent
if str(_PACKAGE_PARENT) not in sys.path:
    sys.path.insert(0, str(_PACKAGE_PARENT))

import joblib
import numpy as np
import sklearn
from sklearn.pipeline import Pipeline

from breast_cancer_classifier import config

# Medical & educational disclaimer attached to all model metadata
METADATA_DISCLAIMER: str = (
    "EDUCATIONAL PROJECT ONLY: This machine learning model and its predictions "
    "are created strictly for academic and instructional demonstration. "
    "It is NOT a certified medical diagnostic device and must NEVER be used to "
    "guide patient treatment or clinical decision making."
)


def _compute_sha256(file_path: Path) -> str:
    """Compute the SHA-256 cryptographic digest of a file.

    Args:
        file_path: Path to the target file.

    Returns:
        str: Hexadecimal SHA-256 hash.
    """
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def _sanitize_path(file_path: Union[str, Path], allowed_dir: Path = config.MODELS_DIR) -> Path:
    """Prevent Path Traversal vulnerabilities by verifying path remains inside allowed directory.

    Args:
        file_path: Input path or filename string.
        allowed_dir: Permitted directory boundary (default: config.MODELS_DIR).

    Returns:
        Path: Resolved, safe Path object.

    Raises:
        SecurityError / ValueError: If the path attempts to escape allowed_dir.
    """
    path_obj = Path(file_path)
    # If a bare filename was given, resolve inside allowed_dir
    if not path_obj.is_absolute():
        resolved_path = (allowed_dir / path_obj).resolve()
    else:
        resolved_path = path_obj.resolve()

    allowed_resolved = allowed_dir.resolve()
    try:
        resolved_path.relative_to(allowed_resolved)
    except ValueError:
        raise PermissionError(
            f"Security Violation: Path traversal attempt detected. "
            f"Path '{file_path}' resolves outside allowed directory '{allowed_dir}'."
        )

    return resolved_path


def save_model_artifact(
    pipeline: Pipeline,
    model_name: str,
    feature_names: List[str],
    metrics_summary: Optional[Dict[str, Any]] = None,
    filename: Optional[str] = None,
) -> Tuple[Path, Path]:
    """Serialize a trained model pipeline to disk alongside rich verification metadata.

    Args:
        pipeline: Trained Scikit-Learn Pipeline.
        model_name: Descriptive name of the algorithm.
        feature_names: Ordered list of the 30 morphological feature names.
        metrics_summary: Optional dictionary of evaluation metrics.
        filename: Optional base filename (without extension).

    Returns:
        Tuple[Path, Path]: (Path to saved .joblib model, Path to saved .json metadata).

    Raises:
        TypeError: If pipeline is not an instance of Scikit-Learn Pipeline.
        ValueError: If feature count does not equal 30.
    """
    if not isinstance(pipeline, Pipeline):
        raise TypeError(f"Expected a Scikit-Learn Pipeline, got {type(pipeline).__name__}")

    if len(feature_names) != config.EXPECTED_FEATURE_COUNT:
        raise ValueError(
            f"Expected {config.EXPECTED_FEATURE_COUNT} feature names, got {len(feature_names)}."
        )

    base_slug = filename or model_name.lower().replace(" ", "_").replace("-", "_")
    model_path = _sanitize_path(f"{base_slug}.joblib")
    meta_path = _sanitize_path(f"{base_slug}_metadata.json")

    # 1. Serialize model via joblib
    joblib.dump(pipeline, model_path, compress=3)

    # 2. Compute cryptographic checksum for tamper verification
    sha256_hash = _compute_sha256(model_path)

    # 3. Construct structured metadata
    metadata: Dict[str, Any] = {
        "model_name": model_name,
        "estimator_class": type(pipeline.named_steps["classifier"]).__name__,
        "pipeline_steps": list(pipeline.named_steps.keys()),
        "expected_feature_count": config.EXPECTED_FEATURE_COUNT,
        "feature_names": list(feature_names),
        "target_mapping": {str(k): v for k, v in config.TARGET_MAP.items()},
        "positive_class": config.POSITIVE_CLASS,
        "positive_class_name": config.POSITIVE_CLASS_NAME,
        "training_configuration": {
            "random_state": config.RANDOM_STATE,
            "test_size": config.TEST_SIZE,
            "stratified": config.STRATIFY,
        },
        "environment_versions": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "numpy": np.__version__,
            "joblib": joblib.__version__,
            "os": platform.platform(),
        },
        "sha256_checksum": sha256_hash,
        "metrics": metrics_summary or {},
        "disclaimer": METADATA_DISCLAIMER,
    }

    # 4. Save metadata JSON
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"Artifact persisted successfully:")
    print(f"  - Model   : {model_path}")
    print(f"  - Metadata: {meta_path} (SHA-256: {sha256_hash[:12]}...)")

    return model_path, meta_path


def load_model_artifact(
    model_identifier: Union[str, Path],
    verify_checksum: bool = True,
) -> Tuple[Pipeline, Dict[str, Any]]:
    """Load a locally generated, trusted model artifact and verify its integrity.

    Security & Safety Policies:
    - Path traversal attempts (e.g., '../../etc/passwd') are strictly blocked.
    - If metadata exists, SHA-256 checksum is verified prior to deserialization.
    - Loaded object must be a genuine Scikit-Learn Pipeline.

    Args:
        model_identifier: Filename (e.g., 'logistic_regression.joblib') or Path.
        verify_checksum: Whether to verify SHA-256 digest against metadata.

    Returns:
        Tuple[Pipeline, Dict[str, Any]]: (Loaded Pipeline, Metadata dictionary).

    Raises:
        FileNotFoundError: If model file does not exist.
        ValueError: If checksum verification fails or loaded artifact is invalid.
        PermissionError: If path attempts to escape allowed models directory.
    """
    model_path = _sanitize_path(model_identifier)

    if not model_path.exists():
        raise FileNotFoundError(f"Model artifact not found at: {model_path}")

    # Locate corresponding metadata
    meta_path = model_path.with_name(f"{model_path.stem}_metadata.json")
    metadata: Dict[str, Any] = {}

    if meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)

        if verify_checksum and "sha256_checksum" in metadata:
            current_hash = _compute_sha256(model_path)
            expected_hash = metadata["sha256_checksum"]
            if current_hash != expected_hash:
                raise ValueError(
                    f"Integrity Error: SHA-256 checksum mismatch for {model_path.name}!\n"
                    f"Expected: {expected_hash}\n"
                    f"Calculated: {current_hash}\n"
                    "The model file may have been tampered with or corrupted."
                )

    # Deserialize artifact
    try:
        loaded_pipeline = joblib.load(model_path)
    except Exception as exc:
        raise ValueError(f"Failed to deserialize model artifact {model_path.name}: {exc}") from exc

    if not isinstance(loaded_pipeline, Pipeline):
        raise TypeError(
            f"Security / Integrity Error: Deserialized object is of type "
            f"'{type(loaded_pipeline).__name__}', expected a Scikit-Learn Pipeline."
        )

    return loaded_pipeline, metadata
