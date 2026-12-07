"""End-to-end model training, tuning, evaluation, MLflow logging, and artifact serialization."""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd

from ml.evaluation.metrics import compute_product_level_metrics, compute_regression_metrics
from ml.features.engineering import (
    CATEGORICAL_FEATURE_COLUMNS,
    NUMERIC_FEATURE_COLUMNS,
    engineer_features,
    split_chronologically,
)
from ml.models.forecasters import EnsembleForecaster, SeasonalNaiveBaseline, TabularForecaster
from ml.models.sarima_model import PerSkuSarimaForecaster

logger = logging.getLogger(__name__)

FEATURE_COLUMNS = NUMERIC_FEATURE_COLUMNS + CATEGORICAL_FEATURE_COLUMNS


def _configure_mlflow(tracking_uri: str | None, experiment_name: str, fallback_dir: Path) -> str:
    """Configure MLflow tracking URI with safe local file-store fallback when remote server is offline."""
    uri = tracking_uri or os.getenv("MLFLOW_TRACKING_URI", "")
    if uri.startswith("http"):
        try:
            import urllib.request

            urllib.request.urlopen(uri.rstrip("/") + "/health", timeout=2)
            mlflow.set_tracking_uri(uri)
            mlflow.set_experiment(experiment_name)
            logger.info("Connected to MLflow tracking server at %s", uri)
            return uri
        except Exception:
            logger.warning("MLflow HTTP server at %s unreachable; using local MLflow store at %s", uri, fallback_dir)

    local_uri = fallback_dir.resolve().as_uri()
    fallback_dir.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(local_uri)
    mlflow.set_experiment(experiment_name)
    return local_uri


def _tune_tabular_model(
    model_name: str,
    estimator_type: str,
    param_grid: List[Dict[str, Any]],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
) -> Tuple[TabularForecaster, Dict[str, Any], Dict[str, float]]:
    """Select best hyperparameters strictly using validation WAPE (tie-break RMSE)."""
    best_model: TabularForecaster | None = None
    best_params: Dict[str, Any] = {}
    best_val_metrics: Dict[str, float] = {}
    best_score = float("inf")

    for params in param_grid:
        candidate = TabularForecaster(name=model_name, estimator_type=estimator_type, params=params)
        candidate.fit(X_train, y_train, X_val=X_val, y_val=y_val)
        val_preds = candidate.predict(X_val)
        metrics = compute_regression_metrics(y_val, val_preds)
        score = metrics["wape"] + 0.01 * metrics["rmse"]
        if score < best_score:
            best_score = score
            best_model = candidate
            best_params = params
            best_val_metrics = metrics

    assert best_model is not None
    logger.info("Tuned %s | best_params=%s | val_wape=%.2f%% | val_rmse=%.3f",
                model_name, best_params, best_val_metrics["wape"], best_val_metrics["rmse"])
    return best_model, best_params, best_val_metrics


def train_and_evaluate(
    daily_sales_path: Path,
    catalog_path: Path,
    artifacts_dir: Path,
    mlruns_dir: Path,
    mlflow_tracking_uri: str | None = None,
    experiment_name: str = "ecommerce-demand-forecasting",
    registered_model_name: str = "ecommerce_demand_forecaster",
    val_days: int = 28,
    test_days: int = 28,
) -> Dict[str, Any]:
    """Train baseline + 6 forecasting approaches, compare on val/test, log to MLflow, and save best bundle."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    active_uri = _configure_mlflow(mlflow_tracking_uri, experiment_name, mlruns_dir)

    daily_df = pd.read_parquet(daily_sales_path)
    catalog_df = pd.read_parquet(catalog_path)

    feature_df = engineer_features(daily_df, catalog_df=catalog_df, drop_warmup_rows=True)
    split = split_chronologically(feature_df, val_days=val_days, test_days=test_days)

    X_train = split.train_df[FEATURE_COLUMNS]
    y_train = split.train_df["quantity_sold"]
    X_val = split.val_df[FEATURE_COLUMNS]
    y_val = split.val_df["quantity_sold"]
    X_test = split.test_df[FEATURE_COLUMNS]
    y_test = split.test_df["quantity_sold"]

    # Save reference sample for Evidently AI drift monitoring
    ref_sample = split.train_df[FEATURE_COLUMNS + ["quantity_sold", "sales_date"]].copy()
    ref_sample.to_parquet(artifacts_dir / "reference_features.parquet", index=False)

    leaderboard: List[Dict[str, Any]] = []
    fitted_tabular: Dict[str, TabularForecaster] = {}
    test_pred_map: Dict[str, np.ndarray] = {}
    val_pred_map: Dict[str, np.ndarray] = {}
    feature_importances: Dict[str, Dict[str, float]] = {}

    # 1. Baseline: Seasonal Naive (lag 7)
    baseline = SeasonalNaiveBaseline().fit(X_train, y_train)
    val_pred_map["seasonal_naive"] = baseline.predict(X_val)
    test_pred_map["seasonal_naive"] = baseline.predict(X_test)
    val_m = compute_regression_metrics(y_val, val_pred_map["seasonal_naive"])
    test_m = compute_regression_metrics(y_test, test_pred_map["seasonal_naive"])
    with mlflow.start_run(run_name="seasonal_naive_baseline"):
        mlflow.log_params({"model_family": "baseline", "rule": "sales_lag_7"})
        mlflow.log_metrics({f"val_{k}": v for k, v in val_m.items() if isinstance(v, (int, float))})
        mlflow.log_metrics({f"test_{k}": v for k, v in test_m.items() if isinstance(v, (int, float))})
    leaderboard.append({"model_name": "seasonal_naive", "params": {"rule": "lag_7"}, "val": val_m, "test": test_m})

    # 2-5. Tuned Tabular ML Models
    model_specs = [
        ("linear_regression", "linear", [{"alpha": 1.0}, {"alpha": 10.0}, {"alpha": 50.0}]),
        (
            "random_forest",
            "random_forest",
            [
                {"n_estimators": 160, "max_depth": 10, "min_samples_leaf": 4, "max_features": 0.7},
                {"n_estimators": 200, "max_depth": 14, "min_samples_leaf": 3, "max_features": 0.75},
            ],
        ),
        (
            "xgboost",
            "xgboost",
            [
                {"n_estimators": 450, "learning_rate": 0.04, "max_depth": 5, "reg_lambda": 5.0},
                {"n_estimators": 450, "learning_rate": 0.03, "max_depth": 6, "reg_lambda": 8.0},
            ],
        ),
        (
            "lightgbm",
            "lightgbm",
            [
                {"n_estimators": 500, "learning_rate": 0.04, "num_leaves": 31, "min_child_samples": 20},
                {"n_estimators": 500, "learning_rate": 0.03, "num_leaves": 45, "min_child_samples": 15},
            ],
        ),
    ]

    for m_name, est_type, grid in model_specs:
        model, best_params, val_m = _tune_tabular_model(m_name, est_type, grid, X_train, y_train, X_val, y_val)
        fitted_tabular[m_name] = model
        val_pred_map[m_name] = model.predict(X_val)
        test_pred_map[m_name] = model.predict(X_test)
        test_m = compute_regression_metrics(y_test, test_pred_map[m_name])
        feature_importances[m_name] = model.get_feature_importance()

        with mlflow.start_run(run_name=m_name):
            mlflow.log_params({"model_family": est_type, **best_params})
            mlflow.log_metrics({f"val_{k}": v for k, v in val_m.items() if isinstance(v, (int, float))})
            mlflow.log_metrics({f"test_{k}": v for k, v in test_m.items() if isinstance(v, (int, float))})
            if model.pipeline is not None:
                mlflow.sklearn.log_model(model.pipeline, artifact_path="model")

        leaderboard.append({"model_name": m_name, "params": best_params, "val": val_m, "test": test_m})

    # 6. SARIMA Statistical Benchmark
    sarima_val_model = PerSkuSarimaForecaster(order=(1, 0, 1), seasonal_order=(1, 0, 1, 7)).fit(split.train_df)
    val_pred_map["sarima"] = sarima_val_model.predict(split.val_df)
    sarima_val_m = compute_regression_metrics(y_val, val_pred_map["sarima"])

    train_plus_val_df = pd.concat([split.train_df, split.val_df], ignore_index=True)
    sarima_test_model = PerSkuSarimaForecaster(order=(1, 0, 1), seasonal_order=(1, 0, 1, 7)).fit(train_plus_val_df)
    test_pred_map["sarima"] = sarima_test_model.predict(split.test_df)
    sarima_test_m = compute_regression_metrics(y_test, test_pred_map["sarima"])

    with mlflow.start_run(run_name="sarima_per_sku"):
        mlflow.log_params({"model_family": "sarima", "order": "(1,0,1)", "seasonal_order": "(1,0,1,7)"})
        mlflow.log_metrics({f"val_{k}": v for k, v in sarima_val_m.items() if isinstance(v, (int, float))})
        mlflow.log_metrics({f"test_{k}": v for k, v in sarima_test_m.items() if isinstance(v, (int, float))})
    leaderboard.append(
        {"model_name": "sarima", "params": {"order": [1, 0, 1], "seasonal_order": [1, 0, 1, 7]}, "val": sarima_val_m, "test": sarima_test_m}
    )

    # 7. Validation-Weighted Ensemble
    ensemble, ensemble_comp = EnsembleForecaster.fit_weights_on_validation(fitted_tabular, X_val, y_val)
    val_pred_map["weighted_ensemble"] = ensemble.predict(X_val)
    test_pred_map["weighted_ensemble"] = ensemble.predict(X_test)
    ens_val_m = compute_regression_metrics(y_val, val_pred_map["weighted_ensemble"])
    ens_test_m = compute_regression_metrics(y_test, test_pred_map["weighted_ensemble"])

    with mlflow.start_run(run_name="weighted_ensemble"):
        mlflow.log_params({"model_family": "ensemble", **{f"weight_{k}": v for k, v in ensemble.weights.items()}})
        mlflow.log_metrics({f"val_{k}": v for k, v in ens_val_m.items() if isinstance(v, (int, float))})
        mlflow.log_metrics({f"test_{k}": v for k, v in ens_test_m.items() if isinstance(v, (int, float))})
    leaderboard.append(
        {"model_name": "weighted_ensemble", "params": {"weights": ensemble.weights}, "val": ens_val_m, "test": ens_test_m}
    )

    # Select best deployable model strictly using Validation WAPE (among ML models + ensemble)
    deployable_candidates = [row for row in leaderboard if row["model_name"] not in {"seasonal_naive", "sarima"}]
    best_row = min(deployable_candidates, key=lambda r: (r["val"]["wape"], r["val"]["rmse"]))
    best_name = best_row["model_name"]
    best_model_obj = ensemble if best_name == "weighted_ensemble" else fitted_tabular[best_name]

    # Compute residual statistics for prediction intervals
    val_residuals = np.asarray(y_val, dtype=float) - val_pred_map[best_name]
    residual_std = float(np.std(val_residuals, ddof=1))
    q10 = float(np.percentile(val_residuals, 10))
    q90 = float(np.percentile(val_residuals, 90))

    # Register best pipeline in MLflow Model Registry
    best_tabular_for_registry = (
        max(ensemble.weights.items(), key=lambda x: x[1])[0]
        if best_name == "weighted_ensemble"
        else best_name
    )
    registry_version = "1"
    with mlflow.start_run(run_name=f"champion_{best_name}") as run:
        mlflow.log_params({"champion_model": best_name, "active_mlflow_uri": active_uri})
        mlflow.log_metrics({f"test_{k}": v for k, v in best_row["test"].items() if isinstance(v, (int, float))})
        mlflow.sklearn.log_model(
            fitted_tabular[best_tabular_for_registry].pipeline,
            artifact_path="champion_model",
            registered_model_name=registered_model_name,
        )
        try:
            client = mlflow.tracking.MlflowClient()
            versions = client.search_model_versions(f"name='{registered_model_name}'")
            if versions:
                latest_v = max(versions, key=lambda v: int(v.version))
                registry_version = str(latest_v.version)
                client.set_registered_model_alias(registered_model_name, "production", registry_version)
        except Exception as exc:
            logger.warning("Could not set MLflow model alias: %s", exc)

    # Product-level & demand-pattern evaluation on held-out test set
    test_eval_df = split.test_df[["stock_code", "product_name", "category", "sales_date", "quantity_sold"]].copy()
    for m_name, preds in test_pred_map.items():
        test_eval_df[f"pred_{m_name}"] = np.round(preds, 3)
    test_eval_df["predicted_demand"] = test_eval_df[f"pred_{best_name}"]
    test_eval_df.to_parquet(artifacts_dir / "test_predictions.parquet", index=False)

    sku_metrics_df = compute_product_level_metrics(test_eval_df, actual_col="quantity_sold", pred_col="predicted_demand")
    pattern_summary = (
        sku_metrics_df.groupby("demand_pattern", as_index=False)
        .agg(sku_count=("stock_code", "count"), mean_mae=("mae", "mean"), mean_rmse=("rmse", "mean"), mean_wape=("wape", "mean"))
        .round(3)
        .to_dict(orient="records")
    )

    # Serialize champion bundle + model comparison report
    champion_bundle = {
        "model_name": best_name,
        "model_version": f"v{registry_version}",
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "feature_columns": FEATURE_COLUMNS,
        "numeric_features": NUMERIC_FEATURE_COLUMNS,
        "categorical_features": CATEGORICAL_FEATURE_COLUMNS,
        "model": best_model_obj,
        "base_models": fitted_tabular,
        "ensemble_weights": ensemble.weights,
        "residual_std": round(residual_std, 4),
        "residual_q10": round(q10, 4),
        "residual_q90": round(q90, 4),
        "metrics_summary": best_row["test"],
        "split_dates": {
            "train_end": str(split.train_end_date.date()),
            "val_end": str(split.val_end_date.date()),
            "test_end": str(split.test_end_date.date()),
        },
    }
    joblib.dump(champion_bundle, artifacts_dir / "best_model.joblib")
    joblib.dump(
        {"baseline": baseline, **fitted_tabular, "sarima": sarima_test_model, "weighted_ensemble": ensemble},
        artifacts_dir / "all_models.joblib",
    )

    baseline_test_wape = leaderboard[0]["test"]["wape"]
    champion_test_wape = best_row["test"]["wape"]
    improvement_pct = round(((baseline_test_wape - champion_test_wape) / max(baseline_test_wape, 1e-6)) * 100.0, 2)

    report = {
        "trained_at": champion_bundle["trained_at"],
        "mlflow_tracking_uri": active_uri,
        "experiment_name": experiment_name,
        "registered_model_name": registered_model_name,
        "registry_version": f"v{registry_version}",
        "champion_model": best_name,
        "baseline_wape_improvement_pct": improvement_pct,
        "split_info": {
            "train_rows": int(len(split.train_df)),
            "val_rows": int(len(split.val_df)),
            "test_rows": int(len(split.test_df)),
            **champion_bundle["split_dates"],
        },
        "ensemble_comparison": ensemble_comp,
        "ensemble_weights": ensemble.weights,
        "leaderboard": leaderboard,
        "feature_importances": feature_importances.get(best_tabular_for_registry, {}),
        "demand_pattern_breakdown": pattern_summary,
        "top_product_metrics": sku_metrics_df.head(15).to_dict(orient="records"),
        "business_caveat": (
            "Lowest RMSE does not automatically maximize business profit when overstock holding costs "
            "and stockout lost-margin penalties are asymmetric; inventory safety stock converts forecast "
            "uncertainty into service-level-aware replenishment."
        ),
    }
    (artifacts_dir / "model_comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info(
        "Training complete! Champion='%s' (%s) | Test WAPE=%.2f%% (%.2f%% improvement vs Seasonal Naive %.2f%%)",
        best_name,
        report["registry_version"],
        champion_test_wape,
        improvement_pct,
        baseline_test_wape,
    )
    return report


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    ml_root = Path(__file__).resolve().parents[1]
    summary = train_and_evaluate(
        daily_sales_path=ml_root / "data" / "processed" / "daily_product_sales.parquet",
        catalog_path=ml_root / "data" / "processed" / "product_catalog.parquet",
        artifacts_dir=ml_root / "artifacts",
        mlruns_dir=ml_root.parent / "mlruns",
    )
    print(json.dumps({"champion": summary["champion_model"], "leaderboard": summary["leaderboard"]}, indent=2))
