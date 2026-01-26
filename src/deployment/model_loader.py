from __future__ import annotations

import os
from pathlib import Path
import mlflow


def load_champion_model():
    """
    Load the production model.

    Priority:
    1) If LOCAL_MODEL_PATH is set -> load exported model folder (best for Docker/Render)
    2) Else -> load from MLflow Model Registry alias @production (best for local MLOps flow)
    """

    # 1) Exported model mode
    local_path = os.getenv("LOCAL_MODEL_PATH")
    if local_path:
        return mlflow.pyfunc.load_model(local_path)

    # 2) Registry mode fallback
    project_root = Path(__file__).resolve().parents[2]
    db_path = project_root / "mlflow.db"
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{db_path}"))

    model_uri = os.getenv("MODEL_URI", "models:/insurance_pricing_model@production")
    return mlflow.pyfunc.load_model(model_uri)
