"""Pydantic request and response schemas for the Telco Churn Prediction API."""

from typing import Literal

from pydantic import BaseModel, Field


class CustomerFeatures(BaseModel):
    """Input feature schema matching the Telco Customer Churn dataset."""

    gender: Literal["Male", "Female"] = Field(..., examples=["Female"])
    SeniorCitizen: Literal["Yes", "No"] = Field(..., examples=["No"])
    Partner: Literal["Yes", "No"] = Field(..., examples=["Yes"])
    Dependents: Literal["Yes", "No"] = Field(..., examples=["No"])
    tenure: int = Field(..., ge=0, le=120, examples=[2])
    PhoneService: Literal["Yes", "No"] = Field(..., examples=["Yes"])
    MultipleLines: Literal["Yes", "No", "No phone service"] = Field(..., examples=["No"])
    InternetService: Literal["DSL", "Fiber optic", "No"] = Field(..., examples=["Fiber optic"])
    OnlineSecurity: Literal["Yes", "No", "No internet service"] = Field(..., examples=["No"])
    OnlineBackup: Literal["Yes", "No", "No internet service"] = Field(..., examples=["No"])
    DeviceProtection: Literal["Yes", "No", "No internet service"] = Field(..., examples=["No"])
    TechSupport: Literal["Yes", "No", "No internet service"] = Field(..., examples=["No"])
    StreamingTV: Literal["Yes", "No", "No internet service"] = Field(..., examples=["No"])
    StreamingMovies: Literal["Yes", "No", "No internet service"] = Field(..., examples=["No"])
    Contract: Literal["Month-to-month", "One year", "Two year"] = Field(
        ..., examples=["Month-to-month"]
    )
    PaperlessBilling: Literal["Yes", "No"] = Field(..., examples=["Yes"])
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ] = Field(..., examples=["Electronic check"])
    MonthlyCharges: float = Field(..., ge=0.0, examples=[70.7])
    TotalCharges: float = Field(..., ge=0.0, examples=[151.65])


class PredictionResponse(BaseModel):
    """Single customer churn prediction output."""

    churn_prediction: Literal["Yes", "No"]
    churn_probability: float
    risk_level: Literal["Low", "Medium", "High"]
    model_version: str


class BatchPredictionRequest(BaseModel):
    """Batch prediction request containing multiple customer records."""

    customers: list[CustomerFeatures] = Field(..., min_length=1, max_length=500)


class BatchPredictionResponse(BaseModel):
    """Batch prediction response containing results for all submitted customers."""

    count: int
    predictions: list[PredictionResponse]
