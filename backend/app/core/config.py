"""Application settings loaded from environment variables with safe defaults."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(REPO_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Smart E-Commerce Demand Forecasting & Inventory Optimization"
    app_env: str = "development"
    log_level: str = "INFO"

    database_url: str = f"sqlite:///{(REPO_ROOT / 'local_forecasting.db').as_posix()}"
    mlflow_tracking_uri: str = (REPO_ROOT / "mlruns").resolve().as_uri()
    mlflow_experiment_name: str = "ecommerce-demand-forecasting"
    registered_model_name: str = "ecommerce_demand_forecaster"

    artifacts_dir: str = str(REPO_ROOT / "ml" / "artifacts")
    processed_data_dir: str = str(REPO_ROOT / "ml" / "data" / "processed")
    reports_dir: str = str(REPO_ROOT / "ml" / "data" / "reports")

    default_service_level_z: float = 1.65
    default_target_coverage_days: int = 21

    cors_origins: str = "http://localhost:3000,http://localhost:5173,http://127.0.0.1:3000"

    @property
    def cors_origin_list(self) -> List[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
