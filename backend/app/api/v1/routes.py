"""FastAPI v1 REST routes backed by PostgreSQL/SQLAlchemy and MLflow/joblib artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import func
from sqlalchemy.orm import Session, joinedload

from backend.app.core.config import get_settings
from backend.app.database.session import get_db
from backend.app.models.entities import (
    Category,
    DailyProductSales,
    Inventory,
    ModelVersion,
    PredictionHistory,
    Product,
)
from backend.app.schemas.api_schemas import (
    BatchForecastRequest,
    BatchForecastResponse,
    DailySalePoint,
    ForecastRequest,
    ForecastResponse,
    InventoryItemOut,
    InventoryStatusResponse,
    OverviewResponse,
    PredictionHistoryItem,
    ProductOut,
    ProductSalesResponse,
)
from backend.app.services.forecast_service import forecast_batch_products, forecast_single_product
from backend.app.services.inventory_service import compute_live_inventory_status
from backend.app.services.model_service import model_service
from backend.app.services.monitoring_service import get_or_compute_monitoring_report

router = APIRouter(prefix="/api/v1", tags=["v1"])


def _to_product_out(p: Product) -> ProductOut:
    return ProductOut(
        id=p.id,
        stock_code=p.stock_code,
        product_name=p.product_name,
        category=p.category.name if p.category else "General Merchandise",
        supplier_name=p.supplier.name if p.supplier else "Default Supplier",
        unit_price=round(float(p.unit_price), 2),
        unit_cost=round(float(p.unit_cost), 2),
        lead_time_days=int(p.lead_time_days),
        current_stock=int(p.inventory.current_stock) if p.inventory else 0,
        incoming_stock=int(p.inventory.incoming_stock) if p.inventory else 0,
        inventory_status=p.inventory.inventory_status if p.inventory else "Unknown",
    )


@router.get("/overview", response_model=OverviewResponse)
def get_overview(db: Session = Depends(get_db)) -> OverviewResponse:
    """Executive KPIs, recent daily sales trend, critical inventory alerts, and top products."""
    totals = db.query(
        func.coalesce(func.sum(DailyProductSales.revenue), 0.0),
        func.coalesce(func.sum(DailyProductSales.quantity_sold), 0.0),
    ).one()
    total_revenue = round(float(totals[0]), 2)
    total_units = round(float(totals[1]), 2)
    total_products = db.query(Product).count()

    inv_report = compute_live_inventory_status(db)
    summary = inv_report["summary"]
    items = inv_report["items"]

    # Approximate 14-day portfolio demand from recent average daily demand across all SKUs
    forecasted_14d = round(sum(item["avg_daily_demand"] * 14.0 for item in items), 2)

    # Recent 60-day aggregated sales trend
    daily_trend_rows = (
        db.query(
            DailyProductSales.sales_date,
            func.sum(DailyProductSales.quantity_sold).label("units"),
            func.sum(DailyProductSales.revenue).label("revenue"),
        )
        .group_by(DailyProductSales.sales_date)
        .order_by(DailyProductSales.sales_date.desc())
        .limit(60)
        .all()
    )
    recent_daily_trend = [
        {"date": r.sales_date.isoformat(), "units": round(float(r.units), 2), "revenue": round(float(r.revenue), 2)}
        for r in reversed(daily_trend_rows)
    ]

    # Top products by revenue
    top_prod_rows = (
        db.query(
            Product.stock_code,
            Product.product_name,
            Category.name.label("category"),
            func.sum(DailyProductSales.quantity_sold).label("total_units"),
            func.sum(DailyProductSales.revenue).label("total_revenue"),
        )
        .join(DailyProductSales, DailyProductSales.product_id == Product.id)
        .join(Category, Category.id == Product.category_id)
        .group_by(Product.id, Product.stock_code, Product.product_name, Category.name)
        .order_by(func.sum(DailyProductSales.revenue).desc())
        .limit(8)
        .all()
    )
    top_products = [
        {
            "stock_code": r.stock_code,
            "product_name": r.product_name,
            "category": r.category,
            "total_units": round(float(r.total_units), 1),
            "total_revenue": round(float(r.total_revenue), 2),
        }
        for r in top_prod_rows
    ]

    critical_alerts = [
        InventoryItemOut(**item)
        for item in items
        if item["inventory_status"] in {"Out of Stock", "Critical Stock", "Low Stock"}
    ][:8]

    champ_model = "unloaded"
    champ_wape = 0.0
    if model_service.is_loaded and model_service.bundle:
        champ_model = str(model_service.bundle.get("model_name", "champion"))
        champ_wape = float(model_service.bundle.get("metrics_summary", {}).get("wape", 0.0))

    return OverviewResponse(
        total_revenue=total_revenue,
        total_units_sold=total_units,
        total_products=total_products,
        forecasted_14d_demand=forecasted_14d,
        low_stock_count=summary.get("Low Stock", 0),
        critical_or_out_count=summary.get("Out of Stock", 0) + summary.get("Critical Stock", 0),
        overstocked_count=summary.get("Overstocked", 0),
        healthy_count=summary.get("Healthy Stock", 0),
        champion_model=champ_model,
        champion_test_wape=champ_wape,
        recent_daily_trend=recent_daily_trend,
        critical_alerts=critical_alerts,
        top_products=top_products,
    )


@router.get("/products", response_model=List[ProductOut])
def list_products(
    search: Optional[str] = Query(default=None),
    category: Optional[str] = Query(default=None),
    status: Optional[str] = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
    db: Session = Depends(get_db),
) -> List[ProductOut]:
    """List products with optional search, category, and inventory status filtering."""
    query = db.query(Product).options(
        joinedload(Product.category),
        joinedload(Product.supplier),
        joinedload(Product.inventory),
    )
    if category:
        query = query.join(Category).filter(Category.name == category)
    if status:
        query = query.join(Inventory).filter(Inventory.inventory_status == status)
    if search:
        term = f"%{search.strip()}%"
        query = query.filter((Product.stock_code.ilike(term)) | (Product.product_name.ilike(term)))

    products = query.order_by(Product.stock_code.asc()).limit(limit).all()
    return [_to_product_out(p) for p in products]


@router.get("/products/{product_id}/sales", response_model=ProductSalesResponse)
def get_product_sales(
    product_id: str,
    days: int = Query(default=120, ge=7, le=500),
    db: Session = Depends(get_db),
) -> ProductSalesResponse:
    """Fetch historical daily sales for a SKU (accepts either numeric id or stock_code)."""
    query = db.query(Product).options(
        joinedload(Product.category),
        joinedload(Product.supplier),
        joinedload(Product.inventory),
    )
    if product_id.isdigit():
        product = query.filter(Product.id == int(product_id)).first()
    else:
        product = query.filter(Product.stock_code == product_id.strip().upper()).first()

    if product is None:
        raise HTTPException(status_code=404, detail=f"Product '{product_id}' not found.")

    rows = (
        db.query(DailyProductSales)
        .filter(DailyProductSales.product_id == product.id)
        .order_by(DailyProductSales.sales_date.desc())
        .limit(days)
        .all()
    )
    rows = list(reversed(rows))
    qtys = [float(r.quantity_sold) for r in rows]
    total_units = round(sum(qtys), 2)
    total_revenue = round(sum(float(r.revenue) for r in rows), 2)
    avg_d = round(float(np.mean(qtys)), 2) if qtys else 0.0
    std_d = round(float(np.std(qtys, ddof=0)), 2) if qtys else 0.0

    return ProductSalesResponse(
        product=_to_product_out(product),
        total_units=total_units,
        total_revenue=total_revenue,
        avg_daily_demand=avg_d,
        demand_std=std_d,
        history=[
            DailySalePoint(
                sales_date=r.sales_date.isoformat(),
                quantity_sold=round(float(r.quantity_sold), 2),
                revenue=round(float(r.revenue), 2),
                unit_price=round(float(r.unit_price), 2),
                transaction_count=int(r.transaction_count),
                discount_pct=round(float(r.discount_pct), 3),
                is_promotion=bool(r.is_promotion),
            )
            for r in rows
        ],
    )


@router.get("/analytics/sales")
def get_sales_analytics(db: Session = Depends(get_db)) -> Dict[str, Any]:
    """Aggregated sales analytics for Sales Analytics dashboard page."""
    daily_rows = (
        db.query(
            DailyProductSales.sales_date,
            func.sum(DailyProductSales.quantity_sold).label("units"),
            func.sum(DailyProductSales.revenue).label("revenue"),
            func.sum(DailyProductSales.transaction_count).label("orders"),
        )
        .group_by(DailyProductSales.sales_date)
        .order_by(DailyProductSales.sales_date.asc())
        .all()
    )
    daily_series = [
        {
            "date": r.sales_date.isoformat(),
            "units": round(float(r.units), 1),
            "revenue": round(float(r.revenue), 2),
            "orders": int(r.orders),
        }
        for r in daily_rows
    ]

    cat_rows = (
        db.query(
            Category.name.label("category"),
            func.count(func.distinct(Product.id)).label("sku_count"),
            func.sum(DailyProductSales.quantity_sold).label("units"),
            func.sum(DailyProductSales.revenue).label("revenue"),
        )
        .join(Product, Product.category_id == Category.id)
        .join(DailyProductSales, DailyProductSales.product_id == Product.id)
        .group_by(Category.name)
        .order_by(func.sum(DailyProductSales.revenue).desc())
        .all()
    )
    by_category = [
        {
            "category": r.category,
            "sku_count": int(r.sku_count),
            "units": round(float(r.units), 1),
            "revenue": round(float(r.revenue), 2),
        }
        for r in cat_rows
    ]

    # Day-of-week demand pattern
    df_daily = pd.DataFrame(daily_series)
    dow_pattern: List[Dict[str, Any]] = []
    if not df_daily.empty:
        df_daily["dt"] = pd.to_datetime(df_daily["date"])
        df_daily["dow_num"] = df_daily["dt"].dt.dayofweek
        df_daily["day_name"] = df_daily["dt"].dt.day_name()
        grp = (
            df_daily.groupby(["dow_num", "day_name"], as_index=False)
            .agg(avg_units=("units", "mean"), avg_revenue=("revenue", "mean"))
            .sort_values("dow_num")
        )
        dow_pattern = [
            {"day": r["day_name"][:3], "avg_units": round(float(r["avg_units"]), 1), "avg_revenue": round(float(r["avg_revenue"]), 2)}
            for _, r in grp.iterrows()
        ]

    # Top 15 products
    prod_rows = (
        db.query(
            Product.stock_code,
            Product.product_name,
            Category.name.label("category"),
            func.sum(DailyProductSales.quantity_sold).label("units"),
            func.sum(DailyProductSales.revenue).label("revenue"),
        )
        .join(DailyProductSales, DailyProductSales.product_id == Product.id)
        .join(Category, Category.id == Product.category_id)
        .group_by(Product.id, Product.stock_code, Product.product_name, Category.name)
        .order_by(func.sum(DailyProductSales.revenue).desc())
        .limit(15)
        .all()
    )

    return {
        "daily_series": daily_series,
        "by_category": by_category,
        "day_of_week_pattern": dow_pattern,
        "top_products": [
            {
                "stock_code": r.stock_code,
                "product_name": r.product_name,
                "category": r.category,
                "units": round(float(r.units), 1),
                "revenue": round(float(r.revenue), 2),
            }
            for r in prod_rows
        ],
    }


@router.post("/forecast", response_model=ForecastResponse)
def generate_forecast(req: ForecastRequest, db: Session = Depends(get_db)) -> ForecastResponse:
    """Generate a live multi-horizon ML forecast for a single product."""
    try:
        res = forecast_single_product(
            db=db,
            stock_code=req.stock_code,
            horizon_days=req.horizon_days,
            model_name=req.model_name,
            discount_pct=req.discount_pct,
            is_promotion=req.is_promotion,
            persist=req.persist,
        )
        return ForecastResponse(**res)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/forecast/batch", response_model=BatchForecastResponse)
def generate_batch_forecast(req: BatchForecastRequest, db: Session = Depends(get_db)) -> BatchForecastResponse:
    """Generate live ML forecasts across multiple SKUs."""
    try:
        res = forecast_batch_products(
            db=db,
            stock_codes=req.stock_codes,
            horizon_days=req.horizon_days,
            model_name=req.model_name,
            persist=req.persist,
        )
        return BatchForecastResponse(**res)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("/inventory/status", response_model=InventoryStatusResponse)
def get_inventory_status(
    service_level_z: Optional[float] = Query(default=None, ge=0.5, le=3.5),
    target_coverage_days: Optional[int] = Query(default=None, ge=7, le=90),
    db: Session = Depends(get_db),
) -> InventoryStatusResponse:
    """Return live safety stock, reorder point, and health classification for every product."""
    report = compute_live_inventory_status(
        db=db,
        service_level_z=service_level_z,
        target_coverage_days=target_coverage_days,
    )
    return InventoryStatusResponse(**report)


@router.get("/inventory/recommendations")
def get_inventory_recommendations(
    only_actionable: bool = Query(default=True),
    service_level_z: Optional[float] = Query(default=None, ge=0.5, le=3.5),
    target_coverage_days: Optional[int] = Query(default=None, ge=7, le=90),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Return prioritized reorder recommendations and actionable business insights."""
    report = compute_live_inventory_status(
        db=db,
        service_level_z=service_level_z,
        target_coverage_days=target_coverage_days,
    )
    items = report["items"]
    if only_actionable:
        items = [i for i in items if i["recommended_order_qty"] > 0 or i["inventory_status"] == "Overstocked"]
    return {
        "summary": report["summary"],
        "total_recommended_order_cost": report["total_recommended_order_cost"],
        "count": len(items),
        "recommendations": items,
    }


@router.get("/models/performance")
def get_models_performance(db: Session = Depends(get_db)) -> Dict[str, Any]:
    """Return model comparison leaderboard, feature importances, and actual-vs-predicted samples."""
    settings = get_settings()
    art_dir = Path(settings.artifacts_dir)
    comp_path = art_dir / "model_comparison.json"

    if model_service.comparison_report:
        report = dict(model_service.comparison_report)
    elif comp_path.exists():
        report = json.loads(comp_path.read_text(encoding="utf-8"))
    else:
        versions = db.query(ModelVersion).all()
        if not versions:
            raise HTTPException(status_code=404, detail="Model evaluation report not found. Run training first.")
        report = {
            "champion_model": next((v.model_name for v in versions if v.is_production), versions[0].model_name),
            "leaderboard": [v.metrics_json for v in versions],
        }

    # Add aggregated daily actual vs predicted series on test window
    test_pred_path = art_dir / "test_predictions.parquet"
    actual_vs_pred_series: List[Dict[str, Any]] = []
    if test_pred_path.exists():
        tp = pd.read_parquet(test_pred_path)
        tp["sales_date"] = pd.to_datetime(tp["sales_date"])
        agg = (
            tp.groupby("sales_date", as_index=False)
            .agg(actual=("quantity_sold", "sum"), predicted=("predicted_demand", "sum"))
            .sort_values("sales_date")
        )
        actual_vs_pred_series = [
            {
                "date": r["sales_date"].strftime("%Y-%m-%d"),
                "actual": round(float(r["actual"]), 1),
                "predicted": round(float(r["predicted"]), 1),
            }
            for _, r in agg.iterrows()
        ]

    report["actual_vs_predicted_series"] = actual_vs_pred_series
    report["mlflow_registry_status"] = model_service.mlflow_registry_status
    return report


@router.get("/models/info")
def get_model_info() -> Dict[str, Any]:
    """Return metadata about the currently loaded production forecasting model."""
    if not model_service.is_loaded or not model_service.bundle:
        return {"loaded": False, "mlflow_registry_status": model_service.mlflow_registry_status}
    b = model_service.bundle
    return {
        "loaded": True,
        "model_name": b.get("model_name"),
        "model_version": b.get("model_version"),
        "trained_at": b.get("trained_at"),
        "feature_count": len(b.get("feature_columns", [])),
        "feature_columns": b.get("feature_columns", []),
        "ensemble_weights": b.get("ensemble_weights", {}),
        "residual_std": b.get("residual_std"),
        "metrics_summary": b.get("metrics_summary", {}),
        "split_dates": b.get("split_dates", {}),
        "mlflow_registry_status": model_service.mlflow_registry_status,
    }


@router.get("/monitoring/drift")
def get_monitoring_drift(refresh: bool = Query(default=False)) -> Dict[str, Any]:
    """Return Evidently AI feature drift, data quality, and realized accuracy monitoring report."""
    return get_or_compute_monitoring_report(force_refresh=refresh)


@router.get("/predictions/history", response_model=List[PredictionHistoryItem])
def get_prediction_history(
    stock_code: Optional[str] = Query(default=None),
    limit: int = Query(default=150, ge=1, le=1000),
    db: Session = Depends(get_db),
) -> List[PredictionHistoryItem]:
    """Return historical predictions vs actual sales outcomes stored in the database."""
    query = db.query(PredictionHistory)
    if stock_code:
        query = query.filter(PredictionHistory.stock_code == stock_code.strip().upper())
    rows = query.order_by(PredictionHistory.prediction_date.desc()).limit(limit).all()
    return [
        PredictionHistoryItem(
            stock_code=r.stock_code,
            prediction_date=r.prediction_date.isoformat(),
            model_name=r.model_name,
            predicted_demand=round(float(r.predicted_demand), 2),
            actual_demand=round(float(r.actual_demand), 2) if r.actual_demand is not None else None,
            absolute_error=round(float(r.absolute_error), 2) if r.absolute_error is not None else None,
        )
        for r in rows
    ]
