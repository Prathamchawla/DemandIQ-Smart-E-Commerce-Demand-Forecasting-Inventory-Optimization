"""Demand forecasting service with database lookup and forecast persistence."""

from __future__ import annotations

from datetime import date
from typing import List, Optional

import pandas as pd
from sqlalchemy.orm import Session, joinedload

from backend.app.core.metrics import FORECASTS_GENERATED_TOTAL
from backend.app.models.entities import DailyProductSales, Forecast, ModelVersion, Product
from backend.app.services.model_service import model_service
from ml.forecasting.predict import generate_sku_forecast


def forecast_single_product(
    db: Session,
    stock_code: str,
    horizon_days: int = 14,
    model_name: Optional[str] = None,
    discount_pct: float = 0.0,
    is_promotion: bool = False,
    persist: bool = True,
) -> dict:
    """Load product history from DB, generate ML forecast, and optionally persist to forecasts table."""
    product = (
        db.query(Product)
        .options(joinedload(Product.category), joinedload(Product.inventory))
        .filter(Product.stock_code == stock_code.strip().upper())
        .first()
    )
    if product is None:
        raise KeyError(f"Product with stock_code '{stock_code}' not found.")

    sales_rows = (
        db.query(DailyProductSales)
        .filter(DailyProductSales.product_id == product.id)
        .order_by(DailyProductSales.sales_date.asc())
        .all()
    )
    if not sales_rows:
        raise ValueError(f"No historical daily sales found for product '{stock_code}'.")

    history_df = pd.DataFrame(
        [
            {
                "sales_date": pd.Timestamp(r.sales_date),
                "quantity_sold": float(r.quantity_sold),
                "revenue": float(r.revenue),
                "unit_price": float(r.unit_price),
            }
            for r in sales_rows
        ]
    )

    product_meta = {
        "stock_code": product.stock_code,
        "product_name": product.product_name,
        "category": product.category.name if product.category else "General Merchandise",
        "unit_price": product.unit_price,
        "current_stock": product.inventory.current_stock if product.inventory else 0,
        "lead_time_days": product.lead_time_days,
    }

    bundle = model_service.get_bundle()
    result = generate_sku_forecast(
        bundle=bundle,
        sku_history_df=history_df,
        product_meta=product_meta,
        horizon_days=horizon_days,
        model_override=model_name,
        discount_pct=discount_pct,
        is_promotion=int(is_promotion),
    )

    FORECASTS_GENERATED_TOTAL.labels(model_name=result["model_name"], mode="single").inc()

    if persist:
        mv = (
            db.query(ModelVersion)
            .filter(ModelVersion.model_name == result["model_name"])
            .order_by(ModelVersion.id.desc())
            .first()
        )
        if mv is None:
            mv = db.query(ModelVersion).filter(ModelVersion.is_production.is_(True)).first()
        if mv is None:
            mv = ModelVersion(
                model_name=result["model_name"],
                version=result["model_version"],
                algorithm=result["model_name"],
                val_mae=0.0,
                val_rmse=0.0,
                val_wape=0.0,
                test_mae=0.0,
                test_rmse=0.0,
                test_wape=0.0,
                metrics_json={},
                is_production=True,
            )
            db.add(mv)
            db.flush()

        # Replace previous forecasts for same product/model so table stays fresh
        db.query(Forecast).filter(Forecast.product_id == product.id, Forecast.model_version_id == mv.id).delete()
        for idx, pt in enumerate(result["points"], start=1):
            db.add(
                Forecast(
                    product_id=product.id,
                    model_version_id=mv.id,
                    forecast_date=date.fromisoformat(pt["forecast_date"]),
                    horizon_step=idx,
                    predicted_demand=pt["predicted_demand"],
                    lower_bound=pt["lower_bound"],
                    upper_bound=pt["upper_bound"],
                )
            )
        db.commit()

    return result


def forecast_batch_products(
    db: Session,
    stock_codes: Optional[List[str]] = None,
    horizon_days: int = 14,
    model_name: Optional[str] = None,
    persist: bool = True,
) -> dict:
    """Run batch forecasts across selected or top products."""
    if stock_codes:
        codes = [c.strip().upper() for c in stock_codes]
    else:
        products = db.query(Product).order_by(Product.id.asc()).limit(10).all()
        codes = [p.stock_code for p in products]

    results = []
    used_model = model_name or model_service.get_bundle()["model_name"]
    for code in codes:
        try:
            res = forecast_single_product(
                db=db,
                stock_code=code,
                horizon_days=horizon_days,
                model_name=model_name,
                persist=persist,
            )
            results.append(res)
            used_model = res["model_name"]
            FORECASTS_GENERATED_TOTAL.labels(model_name=used_model, mode="batch").inc()
        except KeyError:
            continue

    return {
        "model_name": used_model,
        "horizon_days": horizon_days,
        "count": len(results),
        "results": results,
    }
