from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import sys
import os

# Add src to path for Docker
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from predict import predict

app = FastAPI(
    title="Credit Card Fraud Detection API",
    description="Predict whether a transaction is Fraud or Legitimate",
    version="1.0.0"
)

class Transaction(BaseModel):
    features: list[float]

    class Config:
        json_schema_extra = {
            "example": {
                "features": [0.1] * 30
            }
        }

@app.get("/")
def home():
    return {
        "message": "Fraud Detection API is Live! 🚀",
        "docs": "Go to /docs to test the API"
    }

@app.get("/health")
def health():
    return {"status": "API is healthy ✅"}

@app.post("/predict")
def predict_fraud(transaction: Transaction):
    try:
        if len(transaction.features) != 30:
            raise HTTPException(
                status_code=400,
                detail=f"Expected 30 features, got {len(transaction.features)}"
            )
        result = predict(transaction.features)
        return result

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))