"""Data loading, synthetic generation (for free/offline reproducibility), and time-based splitting."""

from pathlib import Path

import numpy as np
import pandas as pd

FEATURE_COLUMNS = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
TARGET_COLUMN = "Class"


def generate_synthetic_fraud_data(
    n_samples: int = 100_000,
    fraud_rate: float = 0.0017,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a deterministic, ULB-like credit card fraud dataset.

    Schema matches Kaggle Credit Card Fraud Detection:
    Time (seconds over 2 days), V1..V28 (PCA-like features), Amount, Class (0/1).
    """
    rng = np.random.default_rng(seed)

    # Time ordered over 48 hours (172,800 seconds)
    time = np.sort(rng.uniform(0, 172_800, size=n_samples))

    # 28 anonymized PCA-like features
    v_features = rng.normal(0.0, 1.0, size=(n_samples, 28))

    # Transaction amounts (log-normal, typical card spend)
    amount = np.round(np.exp(rng.normal(3.2, 1.3, size=n_samples)), 2)

    # Non-linear fraud signal so XGBoost meaningfully beats linear baseline
    n_fraud = max(1, int(n_samples * fraud_rate))
    fraud_indices = rng.choice(n_samples, size=n_fraud, replace=False)

    # Shift key features for fraud cases with non-linear interactions
    v_features[fraud_indices, 0] -= rng.uniform(2.0, 4.5, size=n_fraud)   # V1
    v_features[fraud_indices, 2] -= rng.uniform(2.5, 5.0, size=n_fraud)   # V3
    v_features[fraud_indices, 3] += rng.uniform(2.0, 4.5, size=n_fraud)   # V4
    v_features[fraud_indices, 10] += rng.uniform(2.0, 4.0, size=n_fraud)  # V11
    v_features[fraud_indices, 11] -= rng.uniform(2.5, 5.5, size=n_fraud)  # V12
    v_features[fraud_indices, 13] -= rng.uniform(3.0, 6.0, size=n_fraud)  # V14
    v_features[fraud_indices, 16] -= rng.uniform(2.0, 5.0, size=n_fraud)  # V17

    # Some fraud cases have higher or unusually round amounts
    high_amt_mask = rng.random(n_fraud) < 0.4
    amount[fraud_indices[high_amt_mask]] *= rng.uniform(2.5, 6.0, size=high_amt_mask.sum())
    amount = np.round(amount, 2)

    labels = np.zeros(n_samples, dtype=int)
    labels[fraud_indices] = 1

    data = {"Time": np.round(time, 1)}
    for i in range(28):
        data[f"V{i + 1}"] = np.round(v_features[:, i], 6)
    data["Amount"] = amount
    data[TARGET_COLUMN] = labels

    return pd.DataFrame(data)


def load_data(data_path: str | Path = "data/creditcard.csv", seed: int = 42) -> pd.DataFrame:
    """Load dataset from CSV if present, otherwise generate synthetic ULB-like data."""
    path = Path(data_path)
    if path.exists():
        df = pd.read_csv(path)
        return df.sort_values("Time").reset_index(drop=True)

    df = generate_synthetic_fraud_data(seed=seed)
    return df.sort_values("Time").reset_index(drop=True)


def time_based_split(
    df: pd.DataFrame,
    train_frac: float = 0.60,
    val_frac: float = 0.20,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split dataframe strictly by Time order into train, val, and untouched test sets."""
    df_sorted = df.sort_values("Time").reset_index(drop=True)
    n = len(df_sorted)
    train_end = int(n * train_frac)
    val_end = int(n * (train_frac + val_frac))

    train_df = df_sorted.iloc[:train_end].copy()
    val_df = df_sorted.iloc[train_end:val_end].copy()
    test_df = df_sorted.iloc[val_end:].copy()
    return train_df, val_df, test_df

