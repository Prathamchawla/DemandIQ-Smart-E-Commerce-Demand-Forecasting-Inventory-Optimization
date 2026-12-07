"""Model loading and MLflow registry integration service."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional

import joblib
import mlflow

from backend.app.core.config import get_settings
from backend.app.core.metrics import MODEL_TEST_WAPE

logger = logging.getLogger(__name__)


class ModelRegistryService:
    """Singleton-style service managing the active champion model bundle and evaluation reports."""

    def __init__(self) -> None:
        self.bundle: Optional[Dict[str, Any]] = None
        self.comparison_report: Optional[Dict[str, Any]] = None
        self.mlflow_registry_status: str = "local_artifact"

    def load(self, artifacts_dir: Path | None = None) -> None:
        settings = get_settings()
        art_dir = artifacts_dir or Path(settings.artifacts_dir)
        bundle_path = art_dir / "best_model.joblib"
        comp_path = art_dir / "model_comparison.json"

        if bundle_path.exists():
            self.bundle = joblib.load(bundle_path)
            wape = float(self.bundle.get("metrics_summary", {}).get("wape", 0.0))
            MODEL_TEST_WAPE.set(wape)
            logger.info(
                "Loaded champion bundle '%s' (%s) from %s",
                self.bundle.get("model_name"),
                self.bundle.get("model_version"),
                bundle_path,
            )
        else:
            logger.warning("Champion model artifact not found at %s", bundle_path)

        if comp_path.exists():
            self.comparison_report = json.loads(comp_path.read_text(encoding="utf-8"))

        # Check MLflow Model Registry metadata when tracking server/store is accessible
        try:
            uri = settings.mlflow_tracking_uri
            if uri.startswith("http"):
                import urllib.request

                urllib.request.urlopen(uri.rstrip("/") + "/health", timeout=1.5)
            mlflow.set_tracking_uri(uri)
            client = mlflow.tracking.MlflowClient()
            versions = client.search_model_versions(f"name='{settings.registered_model_name}'")
            if versions:
                self.mlflow_registry_status = f"connected ({len(versions)} registered versions)"
        except Exception as exc:
            self.mlflow_registry_status = f"artifact_fallback ({type(exc).__name__})"

    @property
    def is_loaded(self) -> bool:
        return self.bundle is not None

    def get_bundle(self) -> Dict[str, Any]:
        if self.bundle is None:
            self.load()
        if self.bundle is None:
            raise FileNotFoundError(
                "Trained model bundle (best_model.joblib) is not available. Run `python -m ml.training.train` first."
            )
        return self.bundle


model_service = ModelRegistryService()
