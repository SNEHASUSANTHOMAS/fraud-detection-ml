"""FastAPI serving endpoint for real-time fraud scoring with MLflow champion alias loading."""

import json
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import mlflow
import mlflow.xgboost
import pandas as pd
import xgboost as xgb

xgb.XGBClassifier._estimator_type = "classifier"
from fastapi import FastAPI, HTTPException
from mlflow.tracking import MlflowClient
from pydantic import BaseModel, Field

from src.config import settings
from src.data import FEATURE_COLUMNS


class Transaction(BaseModel):
    Time: float = Field(..., ge=0.0)
    V1: float
    V2: float
    V3: float
    V4: float
    V5: float
    V6: float
    V7: float
    V8: float
    V9: float
    V10: float
    V11: float
    V12: float
    V13: float
    V14: float
    V15: float
    V16: float
    V17: float
    V18: float
    V19: float
    V20: float
    V21: float
    V22: float
    V23: float
    V24: float
    V25: float
    V26: float
    V27: float
    V28: float
    Amount: float = Field(..., ge=0.0)

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame([self.model_dump()], columns=FEATURE_COLUMNS)


class ScoreOut(BaseModel):
    score: float
    flag: bool
    model_version: str
    threshold: float


class ModelState:
    model: Any = None
    threshold: float = 0.5
    version: str = "unloaded"


state = ModelState()


def load_champion_model() -> None:
    """Load the champion model and its saved threshold from MLflow."""
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    client = MlflowClient()

    mv = client.get_model_version_by_alias(settings.model_name, settings.model_alias)
    model_uri = f"models:/{settings.model_name}@{settings.model_alias}"
    state.model = mlflow.xgboost.load_model(model_uri)
    state.version = str(mv.version)

    # Load threshold artifact from the same run
    local_thresh_path = mlflow.artifacts.download_artifacts(
        artifact_uri=f"runs:/{mv.run_id}/model_metadata/threshold.json"
    )
    thresh_data = json.loads(Path(local_thresh_path).read_text())
    state.threshold = float(thresh_data["threshold"])


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        load_champion_model()
    except Exception as exc:  # noqa: BLE001
        # Allow app to start for health checks / testing even if MLflow has no model yet
        print(f"Warning: could not load champion model at startup: {exc}")
    yield


app = FastAPI(title="Fraud Detection Scoring API", version="1.0.0", lifespan=lifespan)


def log_prediction(tx: Transaction, out: ScoreOut) -> None:
    log_path = Path(settings.request_log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp": time.time(),
        **tx.model_dump(),
        "score": out.score,
        "flag": out.flag,
        "model_version": out.model_version,
    }
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "model_loaded": state.model is not None,
        "model_version": state.version,
        "threshold": state.threshold,
    }


@app.post("/score", response_model=ScoreOut)
def score(tx: Transaction) -> ScoreOut:
    if state.model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    df = tx.to_frame()
    prob = float(state.model.predict_proba(df)[0, 1])
    out = ScoreOut(
        score=round(prob, 6),
        flag=prob >= state.threshold,
        model_version=state.version,
        threshold=state.threshold,
    )
    log_prediction(tx, out)
    return out

