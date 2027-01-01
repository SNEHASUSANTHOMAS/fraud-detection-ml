from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    mlflow_tracking_uri: str = "sqlite:///mlruns/mlflow.db"
    mlflow_experiment_name: str = "fraud-detection"
    model_name: str = "fraud-xgb"
    model_alias: str = "champion"

    target_recall: float = 0.80

    api_host: str = "0.0.0.0"
    api_port: int = 8000
    request_log_path: str = "logs/requests.jsonl"

    data_path: str = "data/creditcard.csv"
    random_seed: int = 42


settings = Settings()

