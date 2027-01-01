"""Unit and integration tests for data splitting, threshold tuning, and FastAPI scoring."""

import numpy as np
from fastapi.testclient import TestClient

from src.api import app, state
from src.data import FEATURE_COLUMNS, generate_synthetic_fraud_data, time_based_split
from src.train import find_threshold_for_recall


def test_time_based_split_is_ordered():
    df = generate_synthetic_fraud_data(n_samples=1000, seed=42)
    train_df, val_df, test_df = time_based_split(df, train_frac=0.6, val_frac=0.2)

    assert len(train_df) == 600
    assert len(val_df) == 200
    assert len(test_df) == 200
    assert train_df["Time"].max() <= val_df["Time"].min()
    assert val_df["Time"].max() <= test_df["Time"].min()


def test_find_threshold_for_recall():
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1, 1, 0])
    y_scores = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.35])
    thresh, _ = find_threshold_for_recall(y_true, y_scores, target_recall=0.80)
    assert 0.5 <= thresh <= 0.65


class _DummyModel:
    def predict_proba(self, df):
        return np.array([[0.15, 0.85]] * len(df))


def test_api_health_and_score(tmp_path, monkeypatch):
    monkeypatch.setattr("src.config.settings.request_log_path", str(tmp_path / "requests.jsonl"))
    state.model = _DummyModel()
    state.threshold = 0.75
    state.version = "test-v1"

    client = TestClient(app)
    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json()["model_loaded"] is True

    payload = {col: 0.0 for col in FEATURE_COLUMNS}
    payload["Time"] = 123.4
    payload["Amount"] = 99.5

    score_resp = client.post("/score", json=payload)
    assert score_resp.status_code == 200
    body = score_resp.json()
    assert body["score"] == 0.85
    assert body["flag"] is True
    assert body["model_version"] == "test-v1"
    assert (tmp_path / "requests.jsonl").exists()

