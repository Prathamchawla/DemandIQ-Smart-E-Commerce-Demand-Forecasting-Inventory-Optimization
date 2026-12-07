"""Unit tests for data cleaning, Pandera validation, leak-free features, metrics, models, and inventory math."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pandera as pa
import pytest

from ml.evaluation.metrics import compute_regression_metrics
from ml.features.engineering import engineer_features, split_chronologically
from ml.inventory.optimizer import (
    calculate_recommended_order_qty,
    calculate_reorder_point,
    calculate_safety_stock,
    classify_inventory_status,
    optimize_sku_inventory,
)
from ml.models.forecasters import EnsembleForecaster, SeasonalNaiveBaseline, TabularForecaster
from ml.preprocessing.clean import clean_transactions
from ml.preprocessing.transform import build_daily_product_series
from ml.preprocessing.validate import DailyProductSalesSchema, validate_dataframe


def _make_sample_raw_df() -> pd.DataFrame:
    dates = pd.date_range("2011-01-01", periods=60, freq="D")
    rows = []
    for i, dt in enumerate(dates):
        rows.append(
            {
                "InvoiceNo": f"500{i:03d}",
                "StockCode": "SKU100",
                "Description": "VINTAGE LAMP HOLDER",
                "Quantity": 10 + (i % 7),
                "InvoiceDate": dt,
                "UnitPrice": 5.0,
                "CustomerID": 12345.0 if i % 3 != 0 else np.nan,
                "Country": "United Kingdom",
            }
        )
    # Add duplicate, cancellation, postage, and negative quantity anomalies
    rows.append(rows[0].copy())
    rows.append(
        {
            "InvoiceNo": "C500999",
            "StockCode": "SKU100",
            "Description": "VINTAGE LAMP HOLDER",
            "Quantity": -5,
            "InvoiceDate": dates[5],
            "UnitPrice": 5.0,
            "CustomerID": 12345.0,
            "Country": "United Kingdom",
        }
    )
    rows.append(
        {
            "InvoiceNo": "500998",
            "StockCode": "POST",
            "Description": "POSTAGE",
            "Quantity": 1,
            "InvoiceDate": dates[5],
            "UnitPrice": 15.0,
            "CustomerID": 12345.0,
            "Country": "United Kingdom",
        }
    )
    return pd.DataFrame(rows)


def test_clean_transactions_removes_duplicates_cancellations_and_postage():
    raw_df = _make_sample_raw_df()
    clean_df, cancels_df, report = clean_transactions(raw_df)

    assert report.exact_duplicates_removed == 1
    assert report.cancellation_rows_separated == 1
    assert report.non_product_codes_removed == 1
    assert len(cancels_df) == 1
    assert len(clean_df) == 60
    assert "GUEST" in set(clean_df["customer_id"])
    assert (clean_df["quantity"] > 0).all()


def test_clean_transactions_empty_raises():
    with pytest.raises(ValueError, match="empty"):
        clean_transactions(pd.DataFrame())


def test_pandera_validation_rejects_negative_quantity():
    bad_df = pd.DataFrame(
        [
            {
                "stock_code": "SKU1",
                "sales_date": pd.Timestamp("2011-05-01"),
                "quantity_sold": -3.0,
                "revenue": 10.0,
                "unit_price": 2.5,
                "transaction_count": 1,
                "discount_pct": 0.0,
                "is_promotion": 0,
                "is_zero_sale_day": 0,
            }
        ]
    )
    with pytest.raises(pa.errors.SchemaErrors):
        validate_dataframe(bad_df, DailyProductSalesSchema)


def test_feature_engineering_prevents_target_leakage_and_splits_chronologically():
    raw_df = _make_sample_raw_df()
    clean_df, _, _ = clean_transactions(raw_df)
    daily_df, _ = build_daily_product_series(clean_df, top_n_products=5, min_active_days=10)
    daily_df["discount_pct"] = 0.0
    daily_df["is_promotion"] = 0

    feat_a = engineer_features(daily_df, drop_warmup_rows=True)

    # Perturb quantity_sold on the LAST date and verify day-t features are completely unchanged
    perturbed = daily_df.copy()
    last_idx = perturbed.index[-1]
    perturbed.loc[last_idx, "quantity_sold"] = 9999.0
    feat_b = engineer_features(perturbed, drop_warmup_rows=True)

    check_cols = ["sales_lag_1", "sales_lag_7", "rolling_mean_7", "rolling_std_7", "rolling_max_7"]
    pd.testing.assert_series_equal(feat_a.iloc[-1][check_cols], feat_b.iloc[-1][check_cols])

    split = split_chronologically(feat_a, val_days=5, test_days=5)
    assert split.train_df["sales_date"].max() < split.val_df["sales_date"].min()
    assert split.val_df["sales_date"].max() < split.test_df["sales_date"].min()


def test_metrics_handle_zero_actuals_safely():
    y_true = np.array([0.0, 10.0, 20.0, 0.0])
    y_pred = np.array([2.0, 12.0, 16.0, -1.0])  # -1 clipped to 0
    m = compute_regression_metrics(y_true, y_pred)

    assert m["mae"] == 2.0
    assert m["wape"] == round((8.0 / 30.0) * 100.0, 2)
    assert m["nonzero_count"] == 2
    assert m["zero_count"] == 2
    assert np.isfinite(m["mape_nonzero"])


def test_models_and_ensemble_predict_non_negative():
    raw_df = _make_sample_raw_df()
    clean_df, _, _ = clean_transactions(raw_df)
    daily_df, _ = build_daily_product_series(clean_df, top_n_products=5, min_active_days=10)
    daily_df["discount_pct"] = 0.0
    daily_df["is_promotion"] = 0
    feat_df = engineer_features(daily_df, drop_warmup_rows=True)
    split = split_chronologically(feat_df, val_days=5, test_days=5)

    feature_cols = [
        c for c in feat_df.columns
        if c not in {"sales_date", "quantity_sold", "revenue", "transaction_count", "product_name", "is_zero_sale_day", "is_simulated_promo"}
    ]
    X_tr, y_tr = split.train_df[feature_cols], split.train_df["quantity_sold"]
    X_val, y_val = split.val_df[feature_cols], split.val_df["quantity_sold"]
    X_te = split.test_df[feature_cols]

    base = SeasonalNaiveBaseline().fit(X_tr, y_tr)
    lr = TabularForecaster("linear_regression", "linear", {"alpha": 1.0}).fit(X_tr, y_tr)
    rf = TabularForecaster("random_forest", "random_forest", {"n_estimators": 20, "max_depth": 5}).fit(X_tr, y_tr)

    ens, comp = EnsembleForecaster.fit_weights_on_validation({"linear": lr, "rf": rf}, X_val, y_val)
    preds = ens.predict(X_te)

    assert len(preds) == len(X_te)
    assert (preds >= 0.0).all()
    assert (base.predict(X_te) >= 0.0).all()
    assert abs(sum(ens.weights.values()) - 1.0) < 1e-3
    assert "weighted_val_rmse" in comp


def test_inventory_calculations_and_status_classification():
    ss = calculate_safety_stock(demand_std=4.0, lead_time_days=9, service_level_z=1.65)
    # 1.65 * 4 * 3 = 19.8 -> ceil = 20
    assert ss == 20

    rop = calculate_reorder_point(avg_daily_demand=10.0, lead_time_days=9, safety_stock=ss)
    assert rop == 110

    roq = calculate_recommended_order_qty(target_stock_level=320, current_inventory=40, incoming_stock=30)
    assert roq == 250

    assert classify_inventory_status(0, ss, rop, 320, 0.0) == "Out of Stock"
    assert classify_inventory_status(15, ss, rop, 320, 1.5) == "Critical Stock"
    assert classify_inventory_status(80, ss, rop, 320, 8.0) == "Low Stock"
    assert classify_inventory_status(200, ss, rop, 320, 20.0) == "Healthy Stock"
    assert classify_inventory_status(600, ss, rop, 320, 60.0) == "Overstocked"

    decision = optimize_sku_inventory(
        stock_code="85123A",
        product_name="HEART T-LIGHT",
        category="Lighting",
        supplier_name="Lumina",
        current_stock=15,
        incoming_stock=0,
        lead_time_days=9,
        unit_cost=2.0,
        avg_daily_demand=10.0,
        demand_std=4.0,
    )
    assert decision.inventory_status == "Critical Stock"
    assert decision.recommended_order_qty > 0
    assert "CRITICAL" in decision.insight

    with pytest.raises(ValueError):
        calculate_safety_stock(demand_std=-1.0, lead_time_days=5)
