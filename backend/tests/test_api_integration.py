"""Integration tests for FastAPI endpoints, SQLAlchemy persistence, ML inference, and error handling."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from backend.app.database.session import Base, get_db
from backend.app.main import app
from backend.app.models.entities import (
    Category,
    DailyProductSales,
    Forecast,
    Inventory,
    ModelVersion,
    PredictionHistory,
    Product,
    Supplier,
)
from backend.app.services.model_service import model_service
from ml.features.engineering import engineer_features
from ml.models.forecasters import TabularForecaster
from ml.training.train import FEATURE_COLUMNS


@pytest.fixture()
def test_client(tmp_path: Path, monkeypatch):
    # Isolated SQLite database per test run
    db_path = tmp_path / "test_api.db"
    test_engine = create_engine(f"sqlite:///{db_path.as_posix()}", connect_args={"check_same_thread": False})
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)
    Base.metadata.create_all(bind=test_engine)

    # Create synthetic daily history & train a lightweight real XGBoost/Ridge model bundle
    dates = pd.date_range("2011-09-01", periods=65, freq="D")
    daily_df = pd.DataFrame(
        {
            "stock_code": ["85123A"] * len(dates),
            "product_name": ["WHITE HANGING HEART T-LIGHT HOLDER"] * len(dates),
            "category": ["Lighting & Lanterns"] * len(dates),
            "sales_date": dates,
            "quantity_sold": [12.0 + (i % 5) for i in range(len(dates))],
            "revenue": [(12.0 + (i % 5)) * 2.95 for i in range(len(dates))],
            "unit_price": [2.95] * len(dates),
            "transaction_count": [3] * len(dates),
            "discount_pct": [0.0] * len(dates),
            "is_promotion": [0] * len(dates),
            "is_zero_sale_day": [0] * len(dates),
        }
    )
    catalog_df = pd.DataFrame(
        [
            {
                "stock_code": "85123A",
                "product_name": "WHITE HANGING HEART T-LIGHT HOLDER",
                "category": "Lighting & Lanterns",
                "unit_price": 2.95,
                "unit_cost": 1.45,
                "supplier_name": "Lumina Homeware Ltd",
                "lead_time_days": 7,
                "current_stock": 25,
                "incoming_stock": 0,
                "is_simulated_inventory": True,
            }
        ]
    )
    feat_df = engineer_features(daily_df, catalog_df=catalog_df, drop_warmup_rows=True)
    lr = TabularForecaster("linear_regression", "linear", {"alpha": 1.0}).fit(
        feat_df[FEATURE_COLUMNS], feat_df["quantity_sold"]
    )

    art_dir = tmp_path / "artifacts"
    art_dir.mkdir()
    bundle = {
        "model_name": "linear_regression",
        "model_version": "v1",
        "trained_at": "2026-12-07T00:00:00Z",
        "feature_columns": FEATURE_COLUMNS,
        "model": lr,
        "base_models": {"linear_regression": lr},
        "ensemble_weights": {"linear_regression": 1.0},
        "residual_std": 2.1,
        "metrics_summary": {"mae": 1.4, "rmse": 1.8, "wape": 11.2},
        "split_dates": {"train_end": "2011-10-20", "val_end": "2011-10-28", "test_end": "2011-11-04"},
    }
    joblib.dump(bundle, art_dir / "best_model.joblib")
    (art_dir / "model_comparison.json").write_text(
        json.dumps(
            {
                "champion_model": "linear_regression",
                "registry_version": "v1",
                "experiment_name": "test-exp",
                "registered_model_name": "test-reg",
                "mlflow_tracking_uri": "file:///tmp/mlruns",
                "baseline_wape_improvement_pct": 22.5,
                "ensemble_weights": {"linear_regression": 1.0},
                "ensemble_comparison": {"simple_avg_val_rmse": 1.8, "weighted_val_rmse": 1.8},
                "leaderboard": [
                    {
                        "model_name": "linear_regression",
                        "params": {"alpha": 1.0},
                        "val": {"mae": 1.3, "mse": 2.5, "rmse": 1.6, "mape_nonzero": 10.0, "wape": 10.5, "smape": 10.2, "bias": 0.1},
                        "test": {"mae": 1.4, "mse": 3.2, "rmse": 1.8, "mape_nonzero": 11.0, "wape": 11.2, "smape": 11.1, "bias": 0.2},
                    }
                ],
                "feature_importances": {"sales_lag_7": 0.45},
                "demand_pattern_breakdown": [],
                "business_caveat": "Test caveat",
            }
        ),
        encoding="utf-8",
    )

    # Seed DB records
    with TestingSessionLocal() as db:
        cat = Category(name="Lighting & Lanterns", description="Lighting")
        sup = Supplier(supplier_code="SUP-001", name="Lumina Homeware Ltd", default_lead_time_days=7, is_simulated=True)
        db.add_all([cat, sup])
        db.flush()

        prod = Product(
            stock_code="85123A",
            product_name="WHITE HANGING HEART T-LIGHT HOLDER",
            unit_price=2.95,
            unit_cost=1.45,
            lead_time_days=7,
            category_id=cat.id,
            supplier_id=sup.id,
        )
        db.add(prod)
        db.flush()

        db.add(
            Inventory(
                product_id=prod.id,
                current_stock=25,
                incoming_stock=0,
                safety_stock=12,
                reorder_point=105,
                target_stock_level=400,
                inventory_status="Low Stock",
                is_simulated=True,
            )
        )
        for r in daily_df.itertuples(index=False):
            db.add(
                DailyProductSales(
                    product_id=prod.id,
                    sales_date=r.sales_date.date(),
                    quantity_sold=r.quantity_sold,
                    revenue=r.revenue,
                    unit_price=r.unit_price,
                    transaction_count=r.transaction_count,
                    discount_pct=0.0,
                    is_promotion=False,
                    is_zero_sale_day=False,
                )
            )
        db.add(
            ModelVersion(
                model_name="linear_regression",
                version="v1",
                algorithm="linear_regression",
                val_mae=1.3,
                val_rmse=1.6,
                val_wape=10.5,
                test_mae=1.4,
                test_rmse=1.8,
                test_wape=11.2,
                metrics_json={},
                is_production=True,
            )
        )
        db.add(
            PredictionHistory(
                stock_code="85123A",
                prediction_date=dates[-1].date(),
                model_name="linear_regression",
                predicted_demand=14.5,
                actual_demand=15.0,
                absolute_error=0.5,
            )
        )
        db.commit()

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    import backend.app.main as main_mod
    import backend.app.database.session as session_mod

    monkeypatch.setattr(main_mod, "engine", test_engine)
    monkeypatch.setattr(main_mod, "SessionLocal", TestingSessionLocal)
    monkeypatch.setattr(session_mod, "engine", test_engine)
    monkeypatch.setattr(session_mod, "SessionLocal", TestingSessionLocal)
    monkeypatch.setenv("ARTIFACTS_DIR", str(art_dir))
    from backend.app.core.config import get_settings

    get_settings.cache_clear()
    model_service.load(artifacts_dir=art_dir)

    with TestClient(app) as client:
        yield client, TestingSessionLocal

    app.dependency_overrides.clear()
    get_settings.cache_clear()


def test_health_overview_and_products_endpoints(test_client):
    client, _ = test_client
    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["model_loaded"] is True

    r_overview = client.get("/api/v1/overview")
    assert r_overview.status_code == 200
    ov = r_overview.json()
    assert ov["total_products"] == 1
    assert ov["total_revenue"] > 0

    r_prods = client.get("/api/v1/products")
    assert r_prods.status_code == 200
    assert len(r_prods.json()) == 1
    assert r_prods.json()[0]["stock_code"] == "85123A"


def test_product_sales_and_unseen_product_404(test_client):
    client, _ = test_client
    r_ok = client.get("/api/v1/products/85123A/sales?days=30")
    assert r_ok.status_code == 200
    assert len(r_ok.json()["history"]) == 30

    r_missing = client.get("/api/v1/products/NON_EXISTENT_SKU/sales")
    assert r_missing.status_code == 404


def test_forecast_persistence_batch_and_validation(test_client):
    client, SessionCls = test_client
    r_fc = client.post(
        "/api/v1/forecast",
        json={"stock_code": "85123A", "horizon_days": 10, "discount_pct": 0.1, "is_promotion": True},
    )
    assert r_fc.status_code == 200
    payload = r_fc.json()
    assert len(payload["points"]) == 10
    assert payload["total_forecasted_demand"] >= 0

    # Verify Forecast rows were persisted to DB
    with SessionCls() as db:
        assert db.query(Forecast).count() == 10

    # Batch forecast
    r_batch = client.post("/api/v1/forecast/batch", json={"horizon_days": 7})
    assert r_batch.status_code == 200
    assert r_batch.json()["count"] == 1

    # Invalid horizon should trigger FastAPI/Pydantic 422
    r_bad = client.post("/api/v1/forecast", json={"stock_code": "85123A", "horizon_days": 500})
    assert r_bad.status_code == 422

    # Unseen SKU forecast -> 404
    r_unseen = client.post("/api/v1/forecast", json={"stock_code": "UNKNOWN999", "horizon_days": 7})
    assert r_unseen.status_code == 404


def test_inventory_models_history_and_prometheus_metrics(test_client):
    client, _ = test_client
    assert client.get("/api/v1/inventory/status").status_code == 200
    assert client.get("/api/v1/inventory/recommendations").status_code == 200
    assert client.get("/api/v1/models/performance").status_code == 200
    assert client.get("/api/v1/models/info").status_code == 200
    assert client.get("/api/v1/predictions/history").status_code == 200

    r_metrics = client.get("/metrics")
    assert r_metrics.status_code == 200
    assert "forecast_api_requests_total" in r_metrics.text


def test_model_missing_returns_503(test_client, tmp_path: Path, monkeypatch):
    client, _ = test_client
    from backend.app.core.config import get_settings

    original_bundle = model_service.bundle
    model_service.bundle = None
    empty_dir = tmp_path / "empty_artifacts"
    empty_dir.mkdir(exist_ok=True)
    monkeypatch.setenv("ARTIFACTS_DIR", str(empty_dir))
    get_settings.cache_clear()
    try:
        res = client.post("/api/v1/forecast", json={"stock_code": "85123A", "horizon_days": 7})
        assert res.status_code == 503
    finally:
        model_service.bundle = original_bundle
        get_settings.cache_clear()
