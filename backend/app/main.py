"""
main.py  –  FastAPI application for Bank Churn Prediction
Run from bank_churn_app/backend/:
    uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator
from typing import Literal
import logging

from app.model import predict_churn

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")
logger = logging.getLogger(__name__)

# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Bank Churn Prediction API",
    description=(
        "Predict whether a bank customer will churn (leave the bank).\n\n"
        "**POST /predict** with customer features → returns `prediction` (0=Stay, 1=Churn) "
        "and `probability` of churn."
    ),
    version="1.0.0",
)

# Allow Streamlit frontend (localhost:8501) to call the API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Request / Response schemas ────────────────────────────────────────────────
class CustomerFeatures(BaseModel):
    CreditScore:     int   = Field(..., ge=300, le=850,   example=619,       description="Credit score (300–850)")
    Geography:       Literal["France", "Germany", "Spain"] = Field(...,       example="France",  description="Country of residence")
    Gender:          Literal["Male", "Female"]              = Field(...,       example="Female",  description="Customer gender")
    Age:             int   = Field(..., ge=18,  le=100,   example=42,        description="Customer age")
    Tenure:          int   = Field(..., ge=0,   le=10,    example=2,         description="Years with the bank (0–10)")
    Balance:         float = Field(..., ge=0.0,           example=0.0,       description="Account balance")
    NumOfProducts:   int   = Field(..., ge=1,   le=4,     example=1,         description="Number of bank products (1–4)")
    HasCrCard:       int   = Field(..., ge=0,   le=1,     example=1,         description="Has credit card? (1=Yes, 0=No)")
    IsActiveMember:  int   = Field(..., ge=0,   le=1,     example=1,         description="Is active member? (1=Yes, 0=No)")
    EstimatedSalary: float = Field(..., ge=0.0,           example=101348.88, description="Estimated annual salary")

    @field_validator("CreditScore")
    @classmethod
    def credit_score_range(cls, v):
        if not (300 <= v <= 850):
            raise ValueError("CreditScore must be between 300 and 850")
        return v


class PredictionResponse(BaseModel):
    prediction:  int   = Field(..., description="0 = Customer will STAY  |  1 = Customer will CHURN")
    probability: float = Field(..., description="Probability of churn (0.0 – 1.0)")
    churn_label: str   = Field(..., description="Human-readable result: 'Churn' or 'No Churn'")

# ── Routes ────────────────────────────────────────────────────────────────────
@app.get("/", tags=["Health"])
def root():
    """Welcome endpoint – confirms the API is running."""
    return {
        "message": "Welcome to the Bank Churn Prediction API!",
        "docs":    "Visit /docs for interactive Swagger documentation.",
        "predict": "POST /predict with customer features to get a churn prediction.",
    }


@app.get("/health", tags=["Health"])
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
def predict(customer: CustomerFeatures):
    """
    Predict customer churn.

    - **prediction**: `0` = Stay, `1` = Churn
    - **probability**: Probability score for churn (0.0 – 1.0)
    - **churn_label**: Human-readable result
    """
    logger.info(f"[/predict] Received request: {customer.model_dump()}")

    try:
        result = predict_churn(customer.model_dump())
    except Exception as e:
        logger.error(f"[/predict] Prediction error: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

    result["churn_label"] = "Churn" if result["prediction"] == 1 else "No Churn"

    logger.info(
        f"[/predict] Result  →  prediction={result['prediction']}  "
        f"probability={result['probability']}  label={result['churn_label']}"
    )
    return result
