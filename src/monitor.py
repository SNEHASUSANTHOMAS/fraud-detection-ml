"""Evidently data drift monitoring and challenger-vs-champion retraining."""

import json
from pathlib import Path

import mlflow
import mlflow.xgboost
import numpy as np
import pandas as pd
import xgboost as xgb

xgb.XGBClassifier._estimator_type = "classifier"
from evidently import Report
from evidently.presets import DataDriftPreset
from mlflow.tracking import MlflowClient

from src.config import settings
from src.data import FEATURE_COLUMNS, TARGET_COLUMN, load_data, time_based_split
from src.train import evaluate_at_threshold, find_threshold_for_recall


def simulate_drift(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Simulate a production distribution shift (higher transaction amounts + feature shift)."""
    rng = np.random.default_rng(seed)
    drifted = df.copy()
    drifted["Amount"] = np.round(drifted["Amount"] * rng.uniform(2.5, 4.5, size=len(drifted)), 2)
    drifted["V1"] = drifted["V1"] - rng.normal(1.8, 0.5, size=len(drifted))
    drifted["V14"] = drifted["V14"] + rng.normal(1.5, 0.4, size=len(drifted))
    return drifted


def run_drift_check(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    report_html_path: str = "evals/drift_report.html",
    summary_json_path: str = "evals/drift_summary.json",
) -> dict:
    """Run Evidently DataDriftPreset and return drift summary."""
    ref = reference_df[FEATURE_COLUMNS]
    cur = current_df[FEATURE_COLUMNS]

    report = Report(metrics=[DataDriftPreset()])
    snapshot = report.run(reference_data=ref, current_data=cur)

    Path(report_html_path).parent.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(report_html_path)

    result_dict = snapshot.dict()
    drift_val = result_dict["metrics"][0].get("value", {})
    drifted_count = int(drift_val.get("count", 0))
    drifted_share = round(float(drift_val.get("share", 0.0)), 4)
    summary = {
        "dataset_drift": drifted_share >= 0.1,
        "number_of_columns": len(FEATURE_COLUMNS),
        "number_of_drifted_columns": drifted_count,
        "share_of_drifted_columns": drifted_share,
    }

    Path(summary_json_path).write_text(json.dumps(summary, indent=2))
    return summary


def retrain_if_drifted(
    drift_summary: dict,
    recent_labeled_df: pd.DataFrame,
    drift_threshold: float = 0.2,
) -> dict:
    """Retrain a challenger model if drift exceeds threshold, and promote only if it beats champion."""
    if not drift_summary["dataset_drift"] and drift_summary["share_of_drifted_columns"] < drift_threshold:
        return {"retrained": False, "reason": "Drift below threshold", "promoted": False}

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(settings.mlflow_experiment_name)
    client = MlflowClient()

    # Load current champion
    champ_mv = client.get_model_version_by_alias(settings.model_name, settings.model_alias)
    champ_model = mlflow.xgboost.load_model(f"models:/{settings.model_name}@{settings.model_alias}")
    thresh_path = mlflow.artifacts.download_artifacts(
        run_id=champ_mv.run_id, artifact_path="model_metadata/threshold.json"
    )
    champ_thresh = float(json.loads(Path(thresh_path).read_text())["threshold"])

    # Split recent labeled data by time into train/eval for challenger
    train_recent, val_recent, test_recent = time_based_split(recent_labeled_df, train_frac=0.6, val_frac=0.2)
    X_tr, y_tr = train_recent[FEATURE_COLUMNS], train_recent[TARGET_COLUMN].values
    X_val, y_val = val_recent[FEATURE_COLUMNS], val_recent[TARGET_COLUMN].values
    X_te, y_te = test_recent[FEATURE_COLUMNS], test_recent[TARGET_COLUMN].values

    champ_scores = champ_model.predict_proba(X_te)[:, 1]
    champ_eval = evaluate_at_threshold(y_te, champ_scores, champ_thresh)

    neg = int((y_tr == 0).sum())
    pos = max(1, int((y_tr == 1).sum()))

    with mlflow.start_run(run_name="xgboost-challenger-retrain"):
        challenger = xgb.XGBClassifier(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.05,
            scale_pos_weight=neg / pos,
            eval_metric="aucpr",
            random_state=settings.random_seed,
            n_jobs=-1,
        )
        challenger.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
        challenger._estimator_type = "classifier"

        val_scores = challenger.predict_proba(X_val)[:, 1]
        chal_thresh, _ = find_threshold_for_recall(y_val, val_scores, settings.target_recall)

        chal_scores = challenger.predict_proba(X_te)[:, 1]
        chal_eval = evaluate_at_threshold(y_te, chal_scores, chal_thresh)

        mlflow.log_params({"model_type": "xgboost_challenger", "trigger": "evidently_drift"})
        mlflow.log_metrics({k: v for k, v in chal_eval.items() if isinstance(v, (int, float))})

        promoted = chal_eval["pr_auc"] > champ_eval["pr_auc"]
        if promoted:
            thresh_file = Path("evals/threshold.json")
            thresh_file.write_text(json.dumps({"threshold": chal_thresh, "target_recall": settings.target_recall}))
            mlflow.log_artifact(str(thresh_file), artifact_path="model_metadata")
            model_info = mlflow.xgboost.log_model(
                challenger, artifact_path="model", registered_model_name=settings.model_name
            )
            client.set_registered_model_alias(
                settings.model_name, settings.model_alias, model_info.registered_model_version
            )

    return {
        "retrained": True,
        "promoted": promoted,
        "champion_pr_auc": champ_eval["pr_auc"],
        "challenger_pr_auc": chal_eval["pr_auc"],
    }


if __name__ == "__main__":
    df = load_data(settings.data_path, seed=settings.random_seed)
    train_df, _, test_df = time_based_split(df)
    drifted_test = simulate_drift(test_df, seed=settings.random_seed)
    summary = run_drift_check(train_df, drifted_test)
    print("Drift summary:", json.dumps(summary, indent=2))
    retrain_res = retrain_if_drifted(summary, drifted_test)
    print("Retrain result:", json.dumps(retrain_res, indent=2))

