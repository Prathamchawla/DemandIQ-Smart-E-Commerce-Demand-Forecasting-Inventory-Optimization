"""Pydantic v2 request and response schemas for FastAPI endpoints."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    database_connected: bool
    model_loaded: bool
    champion_model: Optional[str] = None
    model_version: Optional[str] = None
    total_products: int = 0


class ProductOut(BaseModel):
    id: int
    stock_code: str
    product_name: str
    category: str
    supplier_name: str
    unit_price: float
    unit_cost: float
    lead_time_days: int
    current_stock: int
    incoming_stock: int
    inventory_status: str


class DailySalePoint(BaseModel):
    sales_date: str
    quantity_sold: float
    revenue: float
    unit_price: float
    transaction_count: int
    discount_pct: float
    is_promotion: bool


class ProductSalesResponse(BaseModel):
    product: ProductOut
    total_units: float
    total_revenue: float
    avg_daily_demand: float
    demand_std: float
    history: List[DailySalePoint]


class ForecastRequest(BaseModel):
    stock_code: str = Field(..., min_length=1, max_length=32)
    horizon_days: int = Field(default=14, ge=1, le=90)
    model_name: Optional[str] = Field(default=None, description="Optional override e.g. xgboost, lightgbm, random_forest, linear_regression")
    discount_pct: float = Field(default=0.0, ge=0.0, le=0.75)
    is_promotion: bool = Field(default=False)
    persist: bool = Field(default=True)


class ForecastPointOut(BaseModel):
    forecast_date: str
    predicted_demand: float
    lower_bound: float
    upper_bound: float


class ForecastResponse(BaseModel):
    stock_code: str
    product_name: str
    category: str
    model_name: str
    model_version: str
    horizon_days: int
    total_forecasted_demand: float
    avg_daily_forecast: float
    points: List[ForecastPointOut]


class BatchForecastRequest(BaseModel):
    stock_codes: Optional[List[str]] = Field(default=None, description="Subset of stock_codes; defaults to top 10 SKUs")
    horizon_days: int = Field(default=14, ge=1, le=60)
    model_name: Optional[str] = None
    persist: bool = True


class BatchForecastResponse(BaseModel):
    model_name: str
    horizon_days: int
    count: int
    results: List[ForecastResponse]


class InventoryItemOut(BaseModel):
    stock_code: str
    product_name: str
    category: str
    supplier_name: str
    current_stock: int
    incoming_stock: int
    effective_stock: int
    lead_time_days: int
    avg_daily_demand: float
    demand_std: float
    demand_cv: float
    safety_stock: int
    reorder_point: int
    target_stock_level: int
    recommended_order_qty: int
    days_of_supply: float
    estimated_order_cost: float
    inventory_status: str
    priority_score: float
    insight: str


class InventoryStatusResponse(BaseModel):
    summary: Dict[str, int]
    total_recommended_order_cost: float
    items: List[InventoryItemOut]


class OverviewResponse(BaseModel):
    total_revenue: float
    total_units_sold: float
    total_products: int
    forecasted_14d_demand: float
    low_stock_count: int
    critical_or_out_count: int
    overstocked_count: int
    healthy_count: int
    champion_model: str
    champion_test_wape: float
    recent_daily_trend: List[Dict[str, Any]]
    critical_alerts: List[InventoryItemOut]
    top_products: List[Dict[str, Any]]


class PredictionHistoryItem(BaseModel):
    stock_code: str
    prediction_date: str
    model_name: str
    predicted_demand: float
    actual_demand: Optional[float]
    absolute_error: Optional[float]
