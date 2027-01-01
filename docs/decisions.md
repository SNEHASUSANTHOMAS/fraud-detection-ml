# Architecture & Design Decisions

## 1. Time-Based Split over Random Split
- **Choice**: Split transactions strictly by `Time` ascending (60% train, 20% validation, 20% untouched test).
- **Tradeoff**: Harder to get high validation scores because fraud patterns evolve over time.
- **Why**: A random split leaks future transactions into training and inflates precision/recall. Production only ever predicts the future from the past.

## 2. `scale_pos_weight` over SMOTE Resampling
- **Choice**: Use XGBoost's native `scale_pos_weight = neg / pos` instead of synthetic oversampling (SMOTE).
- **Tradeoff**: Requires tuning the decision threshold on validation probabilities rather than relying on `0.5`.
- **Why**: Faster training, zero synthetic data artifacts in PCA-like features, and cleaner probability calibration when paired with validation-set threshold tuning.

## 3. MLflow Model Registry Alias (`champion`)
- **Choice**: The FastAPI service loads `models:/fraud-xgb@champion` and its saved `threshold.json` artifact at startup.
- **Tradeoff**: Requires an MLflow tracking server (SQLite-backed in Docker Compose for zero-cost local/cloud use).
- **Why**: Promoting a challenger model never requires a code change or container rebuild—just updating the `champion` alias.

## 4. Evidently Data Drift + Challenger-vs-Champion Gate
- **Choice**: Scheduled `DataDriftPreset` comparison against training reference data, triggering a challenger retrain only when drift crosses threshold and new labels exist.
- **Tradeoff**: Fraud labels arrive with chargeback delay (weeks), so drift monitoring acts as an early warning while promotion waits for labeled evaluation.
- **Why**: Prevents silent model degradation and guarantees we never promote a worse model to production.

