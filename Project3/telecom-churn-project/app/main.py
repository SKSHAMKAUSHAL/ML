"""FastAPI service for Telco Customer Churn prediction."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from app.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    CustomerFeatures,
    PredictionResponse,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "churn_model.joblib"
METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata.json"

state: dict[str, Any] = {"model": None, "metadata": {}}


def load_artifacts() -> None:
    """Load serialized Joblib pipeline and metadata into memory."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model artifact not found at {MODEL_PATH}. Run 'python src/train.py' first."
        )
    state["model"] = joblib.load(MODEL_PATH)
    if METADATA_PATH.exists():
        state["metadata"] = json.loads(METADATA_PATH.read_text(encoding="utf-8"))


@asynccontextmanager
async def lifespan(_app: FastAPI):
    load_artifacts()
    yield
    state["model"] = None


app = FastAPI(
    title="Telco Customer Churn Prediction API",
    description="End-to-end ML deployment serving a Tuned Random Forest pipeline.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def classify_risk(probability: float) -> str:
    """Map churn probability to a human-readable retention risk tier."""
    if probability >= 0.65:
        return "High"
    if probability >= 0.35:
        return "Medium"
    return "Low"


def predict_records(records: list[CustomerFeatures]) -> list[PredictionResponse]:
    """Run inference on a list of validated customer records."""
    if state["model"] is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")

    df = pd.DataFrame([record.model_dump() for record in records])
    probabilities = state["model"].predict_proba(df)[:, 1]
    predictions = state["model"].predict(df)
    version = state["metadata"].get("model_version", "1.0.0")

    return [
        PredictionResponse(
            churn_prediction="Yes" if int(pred) == 1 else "No",
            churn_probability=round(float(prob), 4),
            risk_level=classify_risk(float(prob)),
            model_version=version,
        )
        for pred, prob in zip(predictions, probabilities)
    ]


@app.api_route("/", methods=["GET", "HEAD"])
def root() -> dict[str, str]:
    """Basic service welcome endpoint."""
    return {
        "message": "Telco Customer Churn Prediction API is running.",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health")
def health_check() -> dict[str, Any]:
    """Health check reporting model readiness and evaluation metadata."""
    return {
        "status": "healthy" if state["model"] is not None else "unavailable",
        "model_loaded": state["model"] is not None,
        "model_name": state["metadata"].get("model_name", "unknown"),
        "model_version": state["metadata"].get("model_version", "unknown"),
        "test_metrics": state["metadata"].get("test_metrics", {}),
    }


@app.post("/predict", response_model=PredictionResponse)
def predict_single(customer: CustomerFeatures) -> PredictionResponse:
    """Predict churn probability for a single customer."""
    return predict_records([customer])[0]


@app.post("/predict/batch", response_model=BatchPredictionResponse)
def predict_batch(payload: BatchPredictionRequest) -> BatchPredictionResponse:
    """Predict churn probabilities for a batch of customers."""
    results = predict_records(payload.customers)
    return BatchPredictionResponse(count=len(results), predictions=results)
