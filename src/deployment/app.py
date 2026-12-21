from __future__ import annotations
import os
from typing import Any
import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from pathlib import Path
from datetime import datetime, timezone
import csv


from src.deployment.model_loader import load_champion_model


app = FastAPI(title="Insurance Pricing API", version="1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://kshitizkafle.uk",
        "https://www.kshitizkafle.uk",
        "http://localhost:4321",
        "http://127.0.0.1:4321",
    ],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
    allow_credentials=False,
)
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
        <meta charset="utf-8">
        <meta name="viewport" content="width=device-width, initial-scale=1">
        <title>Insurance Pricing API</title>
        <style>
          * { box-sizing: border-box; }
          body {
            margin: 0;
            padding: 32px 16px;
            color: #172033;
            background: #f4f6fa;
            font-family: Arial, sans-serif;
          }
          main { width: min(100%, 820px); margin: 0 auto; }
          header, section {
            padding: clamp(20px, 5vw, 34px);
            background: #fff;
            border: 1px solid #dfe5ef;
            border-radius: 14px;
          }
          header { margin-bottom: 20px; }
          h1 { margin: 0 0 12px; font-size: clamp(1.8rem, 5vw, 2.4rem); }
          p { color: #526078; line-height: 1.65; }
          .demo-link {
            display: inline-block;
            margin-top: 10px;
            padding: 13px 18px;
            border-radius: 8px;
            color: #fff;
            background: #155eef;
            font-weight: 700;
            line-height: 1.4;
            text-decoration: none;
          }
          .demo-link:hover { background: #1049bd; }
          h2 { margin: 0 0 12px; font-size: 1.25rem; }
          nav { display: flex; flex-wrap: wrap; gap: 12px 20px; margin-top: 20px; }
          a { color: #155eef; }
          .instructions { margin: 0 0 14px; }
          pre {
            max-width: 100%;
            overflow-wrap: anywhere;
            white-space: pre-wrap;
            padding: 16px;
            border-radius: 8px;
            background: #f3f6fb;
            color: #172033;
            font: .88rem/1.55 ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
          }
          .response-example { margin-top: 18px; }
          @media (max-width: 480px) { body { padding: 16px 10px; } }
        </style>
      </head>
      <body>
        <main>
          <header>
            <h1>Insurance Pricing API</h1>
            <p>This is the FastAPI model API behind the insurance pricing demo on my portfolio. It serves an insurance pricing model tracked with MLflow.</p>
            <a class="demo-link" href="https://kshitizkafle.uk/work/insurance-pricing/demo/">Try the friendly demo on my portfolio</a>
            <nav aria-label="API links">
              <a href="/docs">Swagger UI (/docs)</a>
              <a href="/health">Health Check (/health)</a>
              <a href="/openapi.json">OpenAPI Schema (/openapi.json)</a>
            </nav>
          </header>

          <section>
            <h2>Make a prediction</h2>
            <p class="instructions">To try this in the browser, open Swagger UI, expand POST /predict, choose Try it out, paste or edit the JSON, then Execute.</p>
            <pre>{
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
}</pre>
            <div class="response-example">
              <h2>Response example</h2>
              <pre>{
  "prediction": 324.54
}</pre>
            </div>
          </section>
        </main>
      </body>
    </html>
    """
