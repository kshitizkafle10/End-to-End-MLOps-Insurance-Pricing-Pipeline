from __future__ import annotations
import os
from typing import Any
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field
from pathlib import Path
from datetime import datetime, timezone
import csv

from src.deployment.model_loader import load_champion_model


app = FastAPI(title="Insurance Pricing API", version="1.0")
PROJECT_ROOT = Path(__file__).resolve().parents[2]
PRED_LOG_PATH = PROJECT_ROOT / "data" / "monitoring" / "prediction_log.csv"

model = None

@app.on_event("startup")
def _load_model() -> None:
    global model

    # For CI/tests: don't load MLflow registry model
    if os.getenv("SKIP_MODEL_LOAD", "0") == "1":
        class DummyModel:
            def predict(self, X):
                return [123.45]
        model = DummyModel()
        return

    model = load_champion_model()


class PredictRequest(BaseModel):
    features: dict[str, Any] = Field(..., description="Feature values for one policy record")


class PredictResponse(BaseModel):
    prediction: float


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    X = pd.DataFrame([req.features])

    # Cast ints -> float for MLflow signature enforcement
    int_cols = X.select_dtypes(include=["int", "int64", "int32"]).columns
    X[int_cols] = X[int_cols].astype("float64")

    pred = float(model.predict(X)[0])
        # --- prediction logging (simple monitoring) ---
    row = dict(req.features)
    row["prediction"] = pred
    row["timestamp_utc"] = datetime.now(timezone.utc).isoformat()

    PRED_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    file_exists = PRED_LOG_PATH.exists()

    with open(PRED_LOG_PATH, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)

    return PredictResponse(prediction=pred)


@app.get("/")
def root():
    return {"message": "Go to /docs for Swagger UI"}