"""Automated tests for the Telco Churn Prediction model and FastAPI endpoints."""

import pytest
from pydantic import ValidationError

from app.main import (
    health_check,
    load_artifacts,
    predict_batch,
    predict_single,
    root,
)
from app.schemas import BatchPredictionRequest, CustomerFeatures

HIGH_RISK_CUSTOMER = {
    "gender": "Female",
    "SeniorCitizen": "No",
    "Partner": "No",
    "Dependents": "No",
    "tenure": 1,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 70.7,
    "TotalCharges": 70.7,
}

LOW_RISK_CUSTOMER = {
    "gender": "Male",
    "SeniorCitizen": "No",
    "Partner": "Yes",
    "Dependents": "Yes",
    "tenure": 65,
    "PhoneService": "Yes",
    "MultipleLines": "Yes",
    "InternetService": "DSL",
    "OnlineSecurity": "Yes",
    "OnlineBackup": "Yes",
    "DeviceProtection": "Yes",
    "TechSupport": "Yes",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Two year",
    "PaperlessBilling": "No",
    "PaymentMethod": "Credit card (automatic)",
    "MonthlyCharges": 65.0,
    "TotalCharges": 4200.0,
}


def test_root_and_health_endpoint():
    load_artifacts()
    welcome = root()
    assert "running" in welcome["message"].lower()

    health = health_check()
    assert health["status"] == "healthy"
    assert health["model_loaded"] is True


def test_predict_single_high_and_low_risk():
    load_artifacts()
    high_res = predict_single(CustomerFeatures(**HIGH_RISK_CUSTOMER))
    low_res = predict_single(CustomerFeatures(**LOW_RISK_CUSTOMER))

    assert high_res.churn_prediction == "Yes"
    assert 0.0 <= high_res.churn_probability <= 1.0
    assert high_res.risk_level in {"Medium", "High"}

    assert low_res.churn_prediction == "No"
    assert high_res.churn_probability > low_res.churn_probability


def test_predict_batch():
    load_artifacts()
    payload = BatchPredictionRequest(
        customers=[
            CustomerFeatures(**HIGH_RISK_CUSTOMER),
            CustomerFeatures(**LOW_RISK_CUSTOMER),
        ]
    )
    result = predict_batch(payload)
    assert result.count == 2
    assert len(result.predictions) == 2


def test_predict_validation_error():
    invalid_payload = {**HIGH_RISK_CUSTOMER, "tenure": -5}
    with pytest.raises(ValidationError):
        CustomerFeatures(**invalid_payload)
