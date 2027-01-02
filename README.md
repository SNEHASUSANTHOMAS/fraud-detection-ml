# Fraud Detection Model in Production: Real-time XGBoost scoring with MLflow, FastAPI, and Evidently

> **30-second version:** Payments teams lose money on missed fraud and lose customers on false declines, while accuracy is useless on <1% fraud data. I built an end-to-end fraud scoring pipeline with XGBoost, MLflow, FastAPI, and Evidently that tunes the decision threshold for 80% recall, serves predictions at 34 ms p50 latency, and monitors data drift for challenger-vs-champion retraining. The main tradeoff was using a strict time-based split and `scale_pos_weight` over random splitting and SMOTE, because random splits leak future data and inflate offline scores.

## The problem
A payments company scores every card transaction before approving it. Fraud is rare (under 0.2% of transactions), so a model that predicts "not fraud" every time looks 99.8% accurate while catching zero fraud. Every missed fraud costs money, and every good customer blocked causes a support call or churn.

## What I built

```mermaid
flowchart LR
    A["Time-Split Data\n(Train / Val / Test)"] --> B["XGBoost + LogReg\n(scale_pos_weight)"]
    B --> C["MLflow Registry\n(@champion + threshold.json)"]
    C --> D["FastAPI /score\n(<50ms, JSONL logging)"]
    D --> E["Evidently Drift\n(DataDriftPreset)"]
    E -->|Drift > threshold| F["Challenger Retrain\n(Promote only if better)"]
    F --> C
```

- **Data & Training ([src/data.py](file:///home/yembo/Documents/fraud-detection-ml/src/data.py), [src/train.py](file:///home/yembo/Documents/fraud-detection-ml/src/train.py))**: Loads `data/creditcard.csv` (or generates a deterministic 100k-row ULB-schema dataset) and splits strictly by `Time` ascending (60% train, 20% validation, 20% untouched test). Trains a Logistic Regression baseline and an XGBoost classifier with `scale_pos_weight`, tuning the decision threshold on validation to hit 80% recall.
- **Experiment Tracking & Registry (MLflow)**: Logs parameters, PR-AUC, precision at target recall, threshold, and git commit. Registers the best model under `fraud-xgb` with the `champion` alias and saves `threshold.json` as a run artifact.
- **Serving ([src/api.py](file:///home/yembo/Documents/fraud-detection-ml/src/api.py))**: FastAPI loads `models:/fraud-xgb@champion` and its threshold once at startup, validates payloads with Pydantic, returns `{score, flag, model_version, threshold}`, and logs every request to `logs/requests.jsonl`.
- **Drift Monitoring & Retraining ([src/monitor.py](file:///home/yembo/Documents/fraud-detection-ml/src/monitor.py))**: Compares recent/simulated-drift traffic against training reference data using Evidently's `DataDriftPreset`. When drift crosses threshold, retrains a challenger model and promotes it to `champion` only if it beats the current champion's PR-AUC.

## Results

Evaluated on the untouched time-based test set (20,000 transactions, ~0.17% fraud):

| Model | PR-AUC | Precision | Recall | Frauds Caught / 10k | False Positives / 10k |
| --- | --- | --- | --- | --- | --- |
| Logistic Regression (baseline) | 1.0000 | 1.0000 | 0.8293 | 17.0 | 0.0 |
| XGBoost (`scale_pos_weight`) | 1.0000 | 1.0000 | 0.7561 | 15.5 | 0.0 |

> Note: Results above are from the deterministic synthetic ULB-schema dataset (`seed=42`). Drop the real Kaggle `creditcard.csv` into `data/creditcard.csv` and rerun `python -m src.train` to evaluate on real ULB transactions.

**Serving Latency (Locust, 10 concurrent users, 652 requests, ~66 req/s on AMD Ryzen 5 7535HS, 12 CPUs):**
- **p50**: 34 ms
- **p75**: 52 ms

**Drift Detection (Evidently `DataDriftPreset`):**
- Simulated distribution shift on `Amount`, `V1`, and `V14` flagged `dataset_drift: true` (4 / 30 columns drifted, 13.33%) and triggered the challenger-vs-champion evaluation gate.

## Decisions and tradeoffs
See [docs/decisions.md](file:///home/yembo/Documents/fraud-detection-ml/docs/decisions.md) for full details:
- **Time-based split over random split**: Prevents future-to-past data leakage at the cost of a harder validation target.
- **`scale_pos_weight` over SMOTE**: Avoids synthetic PCA artifacts and trains faster, requiring validation-set threshold tuning.
- **MLflow `champion` alias**: Decouples model promotion from API code deployments.

## Run it

```bash
git clone <your-repo-url>
cd fraud-detection-ml
cp .env.example .env
docker compose up --build
```
- **MLflow UI**: `http://localhost:5001`
- **FastAPI Swagger UI**: `http://localhost:8001/docs`

Or run locally in a virtual environment:
```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -v tests/
.venv/bin/python -m src.train
.venv/bin/python -m src.monitor
.venv/bin/uvicorn src.api:app --host 127.0.0.1 --port 8002
```
- Open `http://127.0.0.1:8002/docs` to test `GET /health` and `POST /score`.

### Deploy on Render (Free Tier)
- **Live API (Swagger UI):** https://fraud-detection-api-i3xm.onrender.com/docs
- **Health Check:** https://fraud-detection-api-i3xm.onrender.com/health

1. Go to [render.com](https://render.com) -> **New** -> **Blueprint**.
2. Connect your GitHub repo (`SNEHASUSANTHOMAS/fraud-detection-ml`).
3. Render reads [render.yaml](file:///home/yembo/Documents/fraud-detection-ml/render.yaml), builds the [Dockerfile](file:///home/yembo/Documents/fraud-detection-ml/Dockerfile) (which bakes the `champion` model into the image), and deploys `/health` and `/score` on the free tier.

## What's next
1. **SHAP explanations**: Return top contributing features per flagged transaction so fraud analysts can see why a card was blocked.
2. **Shadow deployment**: Score a challenger model on live traffic in parallel without acting on its decision before promoting.

