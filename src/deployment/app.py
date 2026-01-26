from __future__ import annotations
import os
from typing import Any
import pandas as pd
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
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


@app.get("/", response_class=HTMLResponse)
def root():
    return """
    <html>
      <head>
        <title>Insurance Pricing API</title>
      </head>
      <body style="font-family: Arial, sans-serif; padding: 24px;">
        <h1>Insurance Pricing API</h1>
        <p>This API serves an insurance pricing model trained and tracked with MLflow.</p>

        <h3>Quick Links</h3>
        <ul>
          <li><a href="/docs">Swagger UI (/docs)</a></li>
          <li><a href="/health">Health Check (/health)</a></li>
          <li><a href="/openapi.json">OpenAPI Schema (/openapi.json)</a></li>
        </ul>

        <h3>How to Use</h3>
        <p><b>POST /predict</b> with JSON body:</p>
        <pre style="background:#f4f4f4; padding:12px; border-radius:8px;">
{
  "features": {
    "age": 37,
    "gender": "Male",
    "marital_status": "Married",
    "employment_status": "Retired",
    "income": 49226,
    "region": "Edinburgh",
    "postcode_risk_score": 0.8445902169908287,
    "car_make": "Volkswagen",
    "car_model": "ModelC",
    "car_year": 2008,
    "car_value": 20628,
    "mileage_per_year": 24050,
    "years_licensed": 20,
    "past_accidents": 1,
    "past_claims": 0,
    "speeding_violations": 1,
    "driving_record_score": 0.85,
    "previous_insurer": "Aviva",
    "years_with_previous_insurer": 7,
    "previous_premium": 420.5828890698882,
    "coverage_type": "Comprehensive",
    "no_claim_bonus": 0.1161631837943302,
    "loyalty_score": 0.2945609156777194,
    "web_visits_last_30_days": 2,
    "clicked_marketing_email": 0
  }
}

        </pre>

        <p>Response example:</p>
        <pre style="background:#f4f4f4; padding:12px; border-radius:8px;">
{
  "prediction": 324.54
}
        </pre>

        <hr />
        <p style="color:#777; font-size: 13px;">
          Deployed on Render • Built with FastAPI + MLflow • Containerized with Docker
        </p>
      </body>
    </html>
    """
