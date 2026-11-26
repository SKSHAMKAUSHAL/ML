"""Automated tests for the Telco Churn Prediction model and FastAPI endpoints."""

import httpx
import pytest

from app.main import app, load_artifacts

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


@pytest.mark.asyncio
async def test_health_endpoint():
    load_artifacts()
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "healthy"
    assert body["model_loaded"] is True


@pytest.mark.asyncio
async def test_predict_single_high_and_low_risk():
    load_artifacts()
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        high_res = await client.post("/predict", json=HIGH_RISK_CUSTOMER)
        low_res = await client.post("/predict", json=LOW_RISK_CUSTOMER)

    assert high_res.status_code == 200
    assert low_res.status_code == 200

    high_data = high_res.json()
    low_data = low_res.json()

    assert high_data["churn_prediction"] == "Yes"
    assert 0.0 <= high_data["churn_probability"] <= 1.0
    assert low_data["churn_prediction"] == "No"
    assert high_data["churn_probability"] > low_data["churn_probability"]


@pytest.mark.asyncio
async def test_predict_batch():
    load_artifacts()
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        res = await client.post(
            "/predict/batch",
            json={"customers": [HIGH_RISK_CUSTOMER, LOW_RISK_CUSTOMER]},
        )

    assert res.status_code == 200
    data = res.json()
    assert data["count"] == 2
    assert len(data["predictions"]) == 2


@pytest.mark.asyncio
async def test_predict_validation_error():
    load_artifacts()
    invalid_payload = {**HIGH_RISK_CUSTOMER, "tenure": -5}
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        res = await client.post("/predict", json=invalid_payload)
    assert res.status_code == 422
