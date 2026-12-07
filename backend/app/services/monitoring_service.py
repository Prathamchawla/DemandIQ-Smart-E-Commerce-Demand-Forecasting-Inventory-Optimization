"""Model drift & data quality monitoring service."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict

import pandas as pd

from backend.app.core.config import get_settings
from ml.features.engineering import engineer_features, split_chronologically
from ml.monitoring.drift import run_monitoring_report

logger = logging.getLogger(__name__)


def get_or_compute_monitoring_report(force_refresh: bool = False) -> Dict[str, Any]:
    """Return cached Evidently monitoring summary or compute it on demand from artifacts."""
    settings = get_settings()
    art_dir = Path(settings.artifacts_dir)
    proc_dir = Path(settings.processed_data_dir)
    rep_dir = Path(settings.reports_dir)

    summary_path = rep_dir / "monitoring_summary.json"
    if summary_path.exists() and not force_refresh:
        return json.loads(summary_path.read_text(encoding="utf-8"))

    ref_path = art_dir / "reference_features.parquet"
    daily_path = proc_dir / "daily_product_sales.parquet"
    catalog_path = proc_dir / "product_catalog.parquet"
    test_pred_path = art_dir / "test_predictions.parquet"
    comp_path = art_dir / "model_comparison.json"

    if not (ref_path.exists() and daily_path.exists()):
        return {
            "status": "unavailable",
            "message": "Run data pipeline and model training to generate reference and evaluation windows.",
        }

    ref_df = pd.read_parquet(ref_path)
    daily_df = pd.read_parquet(daily_path)
    catalog_df = pd.read_parquet(catalog_path) if catalog_path.exists() else None
    feat_df = engineer_features(daily_df, catalog_df=catalog_df, drop_warmup_rows=True)
    split = split_chronologically(feat_df)

    test_pred_df = pd.read_parquet(test_pred_path) if test_pred_path.exists() else None
    baseline_wape = None
    if comp_path.exists():
        comp = json.loads(comp_path.read_text(encoding="utf-8"))
        champ = comp.get("champion_model")
        for row in comp.get("leaderboard", []):
            if row["model_name"] == champ:
                baseline_wape = float(row["val"]["wape"])
                break

    return run_monitoring_report(
        reference_df=ref_df,
        current_df=split.test_df,
        test_predictions_df=test_pred_df,
        output_dir=rep_dir,
        baseline_wape=baseline_wape,
    )
