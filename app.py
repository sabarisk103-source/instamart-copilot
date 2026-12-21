from pathlib import Path
from typing import Optional

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# Import your existing RAG retrieval function
from src.d1_rag import retrieve

app = FastAPI(
    title="Instamart Customer Intelligence & Support Copilot API",
    version="1.0.0",
    description="FastAPI service exposing lapse prediction and TF-IDF policy RAG retrieval.",
)

MODEL_PATH = Path("outputs/lapse_model.joblib")
_model = None


def get_model():
    global _model
    if _model is None:
        if not MODEL_PATH.exists():
            raise HTTPException(
                status_code=503,
                detail=f"Model artifact not found at {MODEL_PATH}. Run src/b2_lapse.py first.",
            )
        _model = joblib.load(MODEL_PATH)
    return _model


class LapseRequest(BaseModel):
    recency: float
    frequency: float
    monetary: float
    avg_discount: float
    cancel_rate: float
    avg_delivery: float
    favourite_category: str
    city: str
    age: float
    gender: str
    tenure_days: float


class PolicyQuery(BaseModel):
    question: str
    top_k: Optional[int] = 3


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "model_loaded": MODEL_PATH.exists(),
    }


@app.post("/predict-lapse")
def predict_lapse(payload: LapseRequest):
    model = get_model()
    row = pd.DataFrame([payload.model_dump()])
    prob = float(model.predict_proba(row)[0][1])
    pred = int(prob >= 0.5)
    return {
        "lapse_probability": round(prob, 4),
        "predicted_lapse": pred,
        "risk_tier": "HIGH" if prob >= 0.6 else ("MEDIUM" if prob >= 0.35 else "LOW"),
    }


@app.post("/ask-policy")
def ask_policy(payload: PolicyQuery):
    if not payload.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    results = retrieve(payload.question, k=payload.top_k or 3)
    return {
        "question": payload.question,
        "top_chunks": results,
    }
