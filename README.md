# End-to-End MLOps Insurance Pricing Pipeline

An end-to-end MLOps project that trains an insurance pricing model, tracks experiments with MLflow, promotes a champion model to the MLflow Model Registry (via alias), serves the production model through FastAPI, and adds basic monitoring (prediction logging + drift reporting). The repository also includes automated tests, CI-friendly test mode, and Docker deployment using Docker Compose.

------------------------------------------------------------------------
## Live Demo (Render)

- Root Page: https://end-to-end-mlops-insurance-pricing.onrender.com/
- Swagger UI: https://end-to-end-mlops-insurance-pricing.onrender.com/docs  
- Health Check: https://end-to-end-mlops-insurance-pricing.onrender.com/health  
- OpenAPI Schema: https://end-to-end-mlops-insurance-pricing.onrender.com/openapi.json  

------------------------------------------------------------------------

## Table of Contents

-   [Project Overview](#project-overview)
-   [Architecture](#architecture)
-   [Tech Stack](#tech-stack)
-   [Repository Structure](#repository-structure)
-   [Local Setup](#local-setup)
-   [MLflow Tracking and Model Registry](#mlflow-tracking-and-model-registry)
-   [Run the API Locally](#run-the-api-locally)
-   [Testing](#testing)
-   [How to Test a Prediction](#how-to-test)
-   [Monitoring](#monitoring)
-   [Docker Deployment](#docker-deployment)
-   [Screenshots](#Screenshots)
-   [Troubleshooting](#troubleshooting)
-   [Next Improvements](#next-improvements)
-   [License](#license)

------------------------------------------------------------------------

## Project Overview

This project demonstrates the full lifecycle of a machine learning model in a practical MLOps workflow:

1.  **Data Preparation**: Prepare structured insurance data for training and evaluation.
2.  **Model Training**: Train and evaluate regression models (e.g., LightGBM/XGBoost).
3.  **Experiment Tracking**: Track experiments (params, metrics, artifacts) with **MLflow**.
4.  **Champion Selection**: Pick the best-performing model and register it.
5.  **Model Registry (Alias-Based)**: Serve a production model via `models:/...@production` alias.
6.  **API Serving**: Deploy predictions using **FastAPI** and **Uvicorn**.
7.  **Monitoring**: Log inference requests and produce **Evidently** drift reports.
8.  **Testing + CI Support**: Automated tests using **pytest**, with optional model-load bypass for CI.
9.  **Docker**: Reproducible container deployment using Docker Compose.

------------------------------------------------------------------------

## Architecture

### Training & Registry

-   Data processing → Train/Test split → Model training/tuning
-   MLflow logs metrics/artifacts for each run
-   Best run becomes **champion** → registered as `insurance_pricing_model`
-   Production alias points to the deployed model version:
    -   `models:/insurance_pricing_model@production`

### Serving

-   FastAPI loads the model at startup (from MLflow Registry alias)
-   `/predict` validates request schema → builds DataFrame → casts numeric types → returns prediction

### Monitoring

-   Each `/predict` call appends a row to:
    -   `data/monitoring/prediction_log.csv`
-   Drift report compares:
    -   Reference: `data/processed/train.csv`
    -   Current: `data/monitoring/prediction_log.csv`
-   Output HTML:
    -   `reports/data_drift_report.html`

------------------------------------------------------------------------

## Tech Stack

-   **Python 3.12**
-   **Pandas, NumPy**
-   **scikit-learn**
-   **LightGBM / XGBoost**
-   **MLflow** (Tracking + Model Registry)
-   **FastAPI + Uvicorn**
-   **pytest**
-   **Evidently** (`evidently==0.7.17`)
-   **Docker + Docker Compose**

------------------------------------------------------------------------

## Repository Structure

```text
.
├── src/
│   ├── deployment/
│   │   ├── app.py
│   │   └── model_loader.py
│   └── monitoring/
│       ├── __init__.py
│       └── generate_drift_report.py
├── tests/
│   └── test_api.py
├── examples/
│   ├── predict_request.json
│   └── curl_predict.sh
├── data/
│   ├── processed/
│   └── monitoring/          # prediction_log.csv is ignored, .gitkeep tracked
├── reports/                 # html reports ignored, .gitkeep tracked
├── mlflow.db
├── mlruns/
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
└── .dockerignore
```

------------------------------------------------------------------------

## Local Setup

1)  Create and activate a virtual environment (from project root):

```bash
python3 -m venv venv
source venv/bin/activate
```

2)  Install dependencies:

```bash
pip install -r requirements.txt
pip install pytest
```

------------------------------------------------------------------------

## MLflow Tracking and Model Registry

Local MLflow database:

-   `sqlite:///mlflow.db`

Production model alias:

-   `models:/insurance_pricing_model@production`

Optional: run MLflow UI locally:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Open:

-   `http://127.0.0.1:5000`

------------------------------------------------------------------------

## Run the API Locally

Start the API:

```bash
uvicorn src.deployment.app:app --reload
```

Or specify a port:

```bash
uvicorn src.deployment.app:app --reload --port 8003
```

Endpoints:

-   `GET /health`
-   `POST /predict`
-   `GET /docs`

------------------------------------------------------------------------

## Testing

Run tests:

```bash
pytest -q
```

CI-friendly mode (skip model loading):

```bash
SKIP_MODEL_LOAD=1 pytest -q
```
------------------------------------------------------------------------

## How to Test
1. Open the Swagger UI link above
2. Expand `POST /predict`
3. Click **Try it out**
4. Paste the example JSON payload (full set of fields)
5. Click **Execute**


------------------------------------------------------------------------

## Monitoring

Logs:

-   `data/monitoring/prediction_log.csv`

Generate drift report:

```bash
python3 src/monitoring/generate_drift_report.py
```

Output:

-   `reports/data_drift_report.html`

------------------------------------------------------------------------

## Docker Deployment

Build and run:

```bash
docker compose up --build
```

API:

-   `http://127.0.0.1:8003`

Docker curl test:

```bash
API_URL=http://127.0.0.1:8003 ./examples/curl_predict.sh

```

Stop services:

```bash
docker compose down
```

------------------------------------------------------------------------

## Screenshots

### Swagger UI
![Swagger UI showing endpoints](assets/swagger_endpoints.png)

### Swagger Predict Response
![Swagger showing a real prediction result](assets/swagger_predict_response_1.png)
![Swagger showing a real prediction result 2](assets/swagger_predict_response_2.png)        

### MLflow "Model Registry" showing alias @production
![Model Registry/alias @production](assets/mlflow_registry_production_alias.png)

### MLflow Runs
![MLflow Runs](assets/mlflow_runs_1.png)
![MLflow Runs 2](assets/mlflow_runs_2.png)
              
### Prediction log file proof (monitoring)
![Prediction log file proof (monitoring)](assets/prediction_logging.png)

### Docker Compose Deployment
The API is fully containerised and can be started locally using Docker Compose (reproducible setup, no local Python required).

![Docker Compose build and uvicorn running](assets/docker_compose_up_and_uvicorn.png)
![Swagger UI (Docker deployment)](assets/docker_swagger_docs.png)
![Prediction request in Terminal](assets/prediction_terminal.png)
![Docker container running in Docker Desktop ](assets/docker_desktop.png)

### Drift Report (Evidently)
![Drift Report](assets/evidently_drift_report.png)

------------------------------------------------------------------------

## Troubleshooting

-   **Address already in use** → run Uvicorn on another port (e.g. `--port 8003`)
-   **curl errors** → check the server is running and you are calling the correct port

------------------------------------------------------------------------

## Next Improvements

-   Add data quality checks
-   Prometheus metrics
-   Performance monitoring
-   Scheduled drift jobs
-   MLflow server container
-   `ruff` / `black` formatting

------------------------------------------------------------------------

## License

MIT License