"""Prometheus instrumentation metrics for API latency, forecasts, and model health."""

from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

API_REQUESTS_TOTAL = Counter(
    "forecast_api_requests_total",
    "Total HTTP requests handled by the forecasting backend",
    ["method", "endpoint", "status_code"],
)

API_REQUEST_LATENCY = Histogram(
    "forecast_api_request_latency_seconds",
    "HTTP request latency in seconds",
    ["endpoint"],
)

FORECASTS_GENERATED_TOTAL = Counter(
    "demand_forecasts_generated_total",
    "Total SKU demand forecasts generated",
    ["model_name", "mode"],
)

MODEL_TEST_WAPE = Gauge(
    "champion_model_test_wape_pct",
    "Latest champion model WAPE percentage on held-out test window",
)

LOW_STOCK_SKUS_GAUGE = Gauge(
    "inventory_low_or_critical_skus",
    "Count of SKUs in Out of Stock, Critical Stock, or Low Stock state",
)
