"""Model monitoring & drift analysis using Evidently AI plus PSI / KS diagnostics.

Important Production Note:
Data drift (shift in P(X)) does NOT automatically prove that model accuracy has degraded.
Conversely, concept drift (shift in P(Y|X)) can degrade accuracy even when feature
distributions look stable. Therefore, this module tracks BOTH:
1. Feature distribution & data quality drift (Evidently DataDriftPreset + DataQualityPreset)
2. Realized forecast accuracy drift once actual sales arrive (MAE, RMSE, WAPE, Bias)
and triggers a documented retraining recommendation rather than blind auto-promotion.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from evidently.metric_preset import DataDriftPreset, DataQualityPreset
from evidently.report import Report

from ml.evaluation.metrics import compute_regression_metrics

logger = logging.getLogger(__name__)

MONITORED_NUMERIC_FEATURES = [
    "sales_lag_1",
    "sales_lag_7",
    "rolling_mean_7",
    "rolling_mean_28",
    "rolling_std_7",
    "unit_price",
    "discount_pct",
    "is_promotion",
]


def compute_psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index (PSI) for univariate distribution shift."""
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    if ref.size == 0 or cur.size == 0:
        return 0.0
    quantiles = np.linspace(0, 100, bins + 1)
    edges = np.unique(np.percentile(ref, quantiles))
    if len(edges) < 3:
        return 0.0
    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)
    ref_pct = np.clip(ref_counts / max(ref_counts.sum(), 1), 1e-4, 1.0)
    cur_pct = np.clip(cur_counts / max(cur_counts.sum(), 1), 1e-4, 1.0)
    return round(float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct))), 4)


def run_monitoring_report(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    test_predictions_df: pd.DataFrame | None = None,
    output_dir: Path | None = None,
    baseline_wape: float | None = None,
) -> Dict[str, Any]:
    """Run Evidently AI Data Drift + Data Quality presets and realized forecast accuracy checks."""
    cols = [c for c in MONITORED_NUMERIC_FEATURES if c in reference_df.columns and c in current_df.columns]
    if not cols:
        raise ValueError("No overlapping monitored feature columns between reference and current datasets.")

    ref_sub = reference_df[cols].dropna().copy()
    cur_sub = current_df[cols].dropna().copy()

    # Run Evidently Report
    evidently_report = Report(metrics=[DataDriftPreset(), DataQualityPreset()])
    evidently_report.run(reference_data=ref_sub, current_data=cur_sub)
    ev_dict = evidently_report.as_dict()

    # Parse Evidently DataDrift summary safely
    drift_summary = {}
    feature_drift_details: List[Dict[str, Any]] = []
    for metric_block in ev_dict.get("metrics", []):
        metric_name = metric_block.get("metric", "")
        result = metric_block.get("result", {})
        if metric_name == "DatasetDriftMetric":
            drift_summary = {
                "dataset_drift_detected": bool(result.get("dataset_drift", False)),
                "drift_share": round(float(result.get("drift_share", 0.0)), 4),
                "number_of_drifted_columns": int(result.get("number_of_drifted_columns", 0)),
                "number_of_columns": int(result.get("number_of_columns", len(cols))),
            }
        elif metric_name == "DataDriftTable":
            drift_by_col = result.get("drift_by_columns", {})
            for col_name, info in drift_by_col.items():
                psi_val = compute_psi(ref_sub[col_name].to_numpy(), cur_sub[col_name].to_numpy())
                feature_drift_details.append(
                    {
                        "feature": col_name,
                        "drift_detected": bool(info.get("drift_detected", False)),
                        "stattest_name": info.get("stattest_name", "unknown"),
                        "p_value_or_score": round(float(info.get("drift_score", 0.0)), 5),
                        "psi": psi_val,
                        "ref_mean": round(float(ref_sub[col_name].mean()), 3),
                        "cur_mean": round(float(cur_sub[col_name].mean()), 3),
                    }
                )

    # Fallback if DataDriftTable wasn't populated
    if not feature_drift_details:
        for col_name in cols:
            psi_val = compute_psi(ref_sub[col_name].to_numpy(), cur_sub[col_name].to_numpy())
            feature_drift_details.append(
                {
                    "feature": col_name,
                    "drift_detected": psi_val > 0.25,
                    "stattest_name": "psi",
                    "p_value_or_score": psi_val,
                    "psi": psi_val,
                    "ref_mean": round(float(ref_sub[col_name].mean()), 3),
                    "cur_mean": round(float(cur_sub[col_name].mean()), 3),
                }
            )

    # Data quality checks on current window
    null_counts = {c: int(current_df[c].isna().sum()) for c in cols if c in current_df.columns}
    data_quality = {
        "reference_rows": int(len(ref_sub)),
        "current_rows": int(len(cur_sub)),
        "missing_values_total": int(sum(null_counts.values())),
        "missing_by_feature": null_counts,
        "status": "Healthy" if sum(null_counts.values()) == 0 else "Degraded",
    }

    # Realized Forecast Accuracy Monitoring (when actuals are available)
    accuracy_monitoring: Dict[str, Any] = {}
    retraining_recommended = False
    retraining_reasons: List[str] = []

    if test_predictions_df is not None and not test_predictions_df.empty:
        realized = compute_regression_metrics(
            test_predictions_df["quantity_sold"],
            test_predictions_df["predicted_demand"],
        )
        # Split current window into first half vs recent half to monitor error trajectory
        tp = test_predictions_df.sort_values("sales_date")
        mid = len(tp) // 2
        early_m = compute_regression_metrics(tp.iloc[:mid]["quantity_sold"], tp.iloc[:mid]["predicted_demand"]) if mid > 0 else realized
        recent_m = compute_regression_metrics(tp.iloc[mid:]["quantity_sold"], tp.iloc[mid:]["predicted_demand"]) if mid > 0 else realized

        # Weekly error trend
        tp["sales_date"] = pd.to_datetime(tp["sales_date"])
        weekly_rows = []
        for wk, grp in tp.groupby(tp["sales_date"].dt.to_period("W")):
            wm = compute_regression_metrics(grp["quantity_sold"], grp["predicted_demand"])
            weekly_rows.append({"week": str(wk), "mae": wm["mae"], "rmse": wm["rmse"], "wape": wm["wape"], "bias": wm["bias"]})

        accuracy_monitoring = {
            "overall": realized,
            "early_window": early_m,
            "recent_window": recent_m,
            "weekly_trend": weekly_rows,
        }
        if baseline_wape and realized["wape"] > baseline_wape * 1.15:
            retraining_recommended = True
            retraining_reasons.append(f"Realized WAPE ({realized['wape']}%) exceeded validation baseline ({baseline_wape}%) by >15%.")

    if drift_summary.get("dataset_drift_detected"):
        retraining_reasons.append(
            f"Feature distribution shift detected in {drift_summary.get('number_of_drifted_columns', 0)}/{drift_summary.get('number_of_columns', len(cols))} features (e.g. seasonal Q4 surge)."
        )

    report_payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset_drift": drift_summary,
        "feature_drift": sorted(feature_drift_details, key=lambda x: -x["psi"]),
        "data_quality": data_quality,
        "accuracy_monitoring": accuracy_monitoring,
        "retraining_workflow": {
            "retraining_recommended": retraining_recommended,
            "auto_promote_disabled": True,
            "reasons": retraining_reasons or ["Feature distributions and forecast errors remain within operational thresholds."],
            "policy": (
                "Retraining executes in a shadow candidate run via `python -m ml.training.train`; "
                "promotion to Production alias requires lower validation WAPE and passing Pandera/Pytest checks."
            ),
        },
    }

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        evidently_report.save_html(str(output_dir / "evidently_drift_report.html"))
        (output_dir / "monitoring_summary.json").write_text(json.dumps(report_payload, indent=2), encoding="utf-8")
        logger.info("Saved Evidently HTML report and monitoring_summary.json to %s", output_dir)

    return report_payload
