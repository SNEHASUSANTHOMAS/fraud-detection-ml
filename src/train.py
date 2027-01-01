"""Train baseline (Logistic Regression) and XGBoost models, tune threshold for target recall,
track experiments in MLflow, and register the champion model with its threshold.
"""

import json
import subprocess
from pathlib import Path

import mlflow
import mlflow.sklearn
import mlflow.xgboost
import numpy as np
import xgboost as xgb
from mlflow.tracking import MlflowClient
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
)
from sklearn.preprocessing import StandardScaler

from src.config import settings
from src.data import FEATURE_COLUMNS, TARGET_COLUMN, load_data, time_based_split


def get_git_commit() -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL)
            .decode()
            .strip()
        )
    except (subprocess.SubprocessError, OSError):
        return "unknown"


def find_threshold_for_recall(
    y_true: np.ndarray, y_scores: np.ndarray, target_recall: float
) -> tuple[float, float]:
    """Return (highest_threshold, val_precision) where recall >= target_recall."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_scores)
    valid = recall[:-1] >= target_recall
    if not np.any(valid):
        return 0.5, float(precision[0])
    idx = np.where(valid)[0][-1]
    return float(thresholds[idx]), float(precision[idx])


def evaluate_at_threshold(y_true: np.ndarray, y_scores: np.ndarray, threshold: float) -> dict:
    """Compute PR-AUC, precision, recall, and per-10k-transaction business metrics."""
    pr_auc = float(average_precision_score(y_true, y_scores))
    y_pred = (y_scores >= threshold).astype(int)
    _tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0

    scale = 10_000.0 / len(y_true)
    return {
        "pr_auc": round(pr_auc, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "threshold": round(threshold, 6),
        "frauds_caught_per_10k": round(tp * scale, 2),
        "false_positives_per_10k": round(fp * scale, 2),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
    }


def train_and_register(
    data_path: str | None = None,
    target_recall: float | None = None,
    output_metrics_path: str = "evals/training_results.json",
) -> dict:
    data_path = data_path or settings.data_path
    target_recall = target_recall or settings.target_recall

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(settings.mlflow_experiment_name)

    df = load_data(data_path=data_path, seed=settings.random_seed)
    train_df, val_df, test_df = time_based_split(df)

    X_train, y_train = train_df[FEATURE_COLUMNS], train_df[TARGET_COLUMN].values
    X_val, y_val = val_df[FEATURE_COLUMNS], val_df[TARGET_COLUMN].values
    X_test, y_test = test_df[FEATURE_COLUMNS], test_df[TARGET_COLUMN].values

    git_commit = get_git_commit()
    neg = int((y_train == 0).sum())
    pos = max(1, int((y_train == 1).sum()))
    scale_pos_weight = neg / pos

    results = {"target_recall": target_recall, "git_commit": git_commit, "models": {}}

    # 1. Baseline: Logistic Regression
    with mlflow.start_run(run_name="baseline-logistic-regression"):
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)
        X_test_scaled = scaler.transform(X_test)

        lr = LogisticRegression(class_weight="balanced", max_iter=500, random_state=settings.random_seed)
        lr.fit(X_train_scaled, y_train)

        val_scores = lr.predict_proba(X_val_scaled)[:, 1]
        lr_thresh, _ = find_threshold_for_recall(y_val, val_scores, target_recall)

        test_scores = lr.predict_proba(X_test_scaled)[:, 1]
        lr_metrics = evaluate_at_threshold(y_test, test_scores, lr_thresh)

        mlflow.log_params({"model_type": "logistic_regression", "class_weight": "balanced", "git_commit": git_commit})
        mlflow.log_metrics({k: v for k, v in lr_metrics.items() if isinstance(v, (int, float))})
        results["models"]["logistic_regression"] = lr_metrics

    # 2. XGBoost with scale_pos_weight
    with mlflow.start_run(run_name="xgboost-scale-pos-weight") as run:
        model = xgb.XGBClassifier(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.05,
            scale_pos_weight=scale_pos_weight,
            eval_metric="aucpr",
            random_state=settings.random_seed,
            n_jobs=-1,
        )
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        model._estimator_type = "classifier"

        val_scores = model.predict_proba(X_val)[:, 1]
        xgb_thresh, _ = find_threshold_for_recall(y_val, val_scores, target_recall)

        test_scores = model.predict_proba(X_test)[:, 1]
        xgb_metrics = evaluate_at_threshold(y_test, test_scores, xgb_thresh)

        mlflow.log_params({
            "model_type": "xgboost",
            "n_estimators": 300,
            "max_depth": 5,
            "learning_rate": 0.05,
            "scale_pos_weight": round(scale_pos_weight, 2),
            "git_commit": git_commit,
        })
        mlflow.log_metrics({k: v for k, v in xgb_metrics.items() if isinstance(v, (int, float))})

        # Save threshold alongside model artifact
        thresh_file = Path("evals/threshold.json")
        thresh_file.parent.mkdir(parents=True, exist_ok=True)
        thresh_file.write_text(json.dumps({"threshold": xgb_thresh, "target_recall": target_recall}))
        mlflow.log_artifact(str(thresh_file), artifact_path="model_metadata")

        model_info = mlflow.xgboost.log_model(
            model,
            artifact_path="model",
            registered_model_name=settings.model_name,
        )

        # Set champion alias
        client = MlflowClient()
        model_version = model_info.registered_model_version
        client.set_registered_model_alias(settings.model_name, settings.model_alias, model_version)

        xgb_metrics["model_version"] = str(model_version)
        xgb_metrics["run_id"] = run.info.run_id
        results["models"]["xgboost"] = xgb_metrics

    out_path = Path(output_metrics_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    res = train_and_register()
    print(json.dumps(res, indent=2))

