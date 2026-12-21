import os
os.environ["SKIP_MODEL_LOAD"] = "1"
import pandas as pd
from fastapi.testclient import TestClient

from src.deployment.app import app

def test_homepage_contains_portfolio_demo_link():
    with TestClient(app) as client:
        r = client.get("/")
        assert r.status_code == 200
        assert "Insurance Pricing API" in r.text
        assert 'href="https://kshitizkafle.uk/work/insurance-pricing/demo/"' in r.text
        assert "Try the friendly demo on my portfolio" in r.text

def test_predict_cors_preflight_allows_portfolio_origin():
    with TestClient(app) as client:
        r = client.options(
            "/predict",
            headers={
                "Origin": "https://kshitizkafle.uk",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "content-type",
            },
        )
        assert r.status_code == 200
        assert r.headers["access-control-allow-origin"] == "https://kshitizkafle.uk"

def test_health():
    with TestClient(app) as client:
        r = client.get("/health")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"

def test_predict_returns_number():
    df = pd.read_csv("data/processed/test.csv")
    X = df.drop(columns=["personalised_price"])
    payload = {"features": X.iloc[0].to_dict()}

    with TestClient(app) as client:
        r = client.post("/predict", json=payload)
        assert r.status_code == 200
        data = r.json()
        assert "prediction" in data
        assert isinstance(data["prediction"], (int, float))
