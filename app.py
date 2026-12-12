"""FastAPI inference server for real-time phishing URL classification."""

import os
from pathlib import Path
from typing import Dict, List

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from networksecurity.constant.training_pipeline import SCHEMA_FILE_PATH, TARGET_COLUMN
from networksecurity.utils.main_utils.utils import load_object, read_yaml_file

MODEL_PATH = Path(os.getenv("MODEL_PATH", "final_model/model.pkl"))

app = FastAPI(
    title="Phishing Detection MLOps API",
    description="Inference service for classifying phishing URLs from 30 lexical/domain features.",
    version="1.0.0",
)


def _feature_columns() -> List[str]:
    schema = read_yaml_file(SCHEMA_FILE_PATH)
    return [c for c in schema["numerical_columns"] if c != TARGET_COLUMN]


class PredictRequest(BaseModel):
    features: Dict[str, float]


class PredictResponse(BaseModel):
    prediction: int
    label: str


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": MODEL_PATH.exists(),
        "expected_features": len(_feature_columns()),
    }


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    if not MODEL_PATH.exists():
        raise HTTPException(
            status_code=503,
            detail="Model artifact missing. Run `python main.py` first to train a model.",
        )

    cols = _feature_columns()
    missing = [c for c in cols if c not in request.features]
    if missing:
        raise HTTPException(status_code=422, detail=f"Missing required features: {missing[:5]}")

    model = load_object(str(MODEL_PATH))
    row_df = pd.DataFrame([[request.features[c] for c in cols]], columns=cols)
    pred = int(model.predict(row_df)[0])
    return PredictResponse(prediction=pred, label="legitimate" if pred == 1 else "phishing")
