"""Multi-horizon recursive demand forecasting with empirical confidence intervals."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from ml.features.engineering import build_next_step_feature_row


@dataclass
class ForecastPoint:
    forecast_date: str
    predicted_demand: float
    lower_bound: float
    upper_bound: float


def generate_sku_forecast(
    bundle: Dict,
    sku_history_df: pd.DataFrame,
    product_meta: Dict,
    horizon_days: int = 14,
    model_override: Optional[str] = None,
    discount_pct: float = 0.0,
    is_promotion: int = 0,
    z_interval: float = 1.28,
) -> Dict:
    """Recursively forecast `horizon_days` ahead for a single SKU without data leakage.

    Each step h = 1..H constructs lags and rolling statistics from actual history up to t_0
    plus predicted values y_hat(t_0+1 .. t_0+h-1). Uncertainty widens by sqrt(h) * residual_std.
    """
    if sku_history_df.empty:
        raise ValueError("Cannot forecast SKU with empty historical sales.")
    if horizon_days < 1 or horizon_days > 90:
        raise ValueError("horizon_days must be between 1 and 90.")

    hist = sku_history_df.sort_values("sales_date").copy()
    hist_qty = hist["quantity_sold"].astype(float).tolist()
    hist_rev = hist["revenue"].astype(float).tolist()
    last_date = pd.Timestamp(hist["sales_date"].max()).normalize()

    # Select active model (champion or explicit comparison override)
    if model_override and model_override in bundle.get("base_models", {}):
        model = bundle["base_models"][model_override]
        used_model = model_override
    else:
        model = bundle["model"]
        used_model = bundle["model_name"]

    unit_price = float(product_meta.get("unit_price", hist["unit_price"].iloc[-1]))
    effective_price = round(unit_price * (1.0 - discount_pct), 4)
    residual_std = float(bundle.get("residual_std", 2.0))
    feature_cols: List[str] = bundle["feature_columns"]

    points: List[Dict] = []
    for step in range(1, horizon_days + 1):
        target_date = last_date + pd.Timedelta(days=step)
        row_dict = build_next_step_feature_row(
            history_quantities=hist_qty,
            history_revenues=hist_rev,
            target_date=target_date,
            stock_code=str(product_meta["stock_code"]),
            category=str(product_meta.get("category", "General Merchandise")),
            unit_price=effective_price,
            discount_pct=float(discount_pct),
            is_promotion=int(is_promotion),
            inventory_level=float(product_meta.get("current_stock", 0)),
            lead_time_days=int(product_meta.get("lead_time_days", 7)),
        )
        X_step = pd.DataFrame([row_dict])[feature_cols]
        pred = float(np.clip(model.predict(X_step)[0], 0.0, None))

        # Horizon-scaled empirical interval: widens with sqrt(step) but dampened for daily retail noise
        band = z_interval * residual_std * np.sqrt(1.0 + 0.15 * (step - 1))
        lower = float(max(0.0, round(pred - band, 2)))
        upper = float(round(pred + band, 2))
        pred_rounded = float(round(pred, 2))

        points.append(
            {
                "forecast_date": target_date.strftime("%Y-%m-%d"),
                "predicted_demand": pred_rounded,
                "lower_bound": lower,
                "upper_bound": upper,
            }
        )
        hist_qty.append(pred_rounded)
        hist_rev.append(round(pred_rounded * effective_price, 2))

    total_forecast = round(sum(p["predicted_demand"] for p in points), 2)
    avg_daily_forecast = round(total_forecast / horizon_days, 2)

    return {
        "stock_code": str(product_meta["stock_code"]),
        "product_name": str(product_meta.get("product_name", "")),
        "category": str(product_meta.get("category", "")),
        "model_name": used_model,
        "model_version": str(bundle.get("model_version", "v1")),
        "horizon_days": horizon_days,
        "total_forecasted_demand": total_forecast,
        "avg_daily_forecast": avg_daily_forecast,
        "points": points,
    }
