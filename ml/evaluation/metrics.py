"""Forecast accuracy metrics with safe zero-demand handling and segment breakdowns."""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd


def compute_regression_metrics(y_true: np.ndarray | pd.Series, y_pred: np.ndarray | pd.Series) -> Dict[str, float]:
    """Compute MAE, MSE, RMSE, safe MAPE, WAPE, and sMAPE.

    All predictions are clipped at 0 because physical unit demand cannot be negative.
    """
    yt = np.asarray(y_true, dtype=float)
    yp = np.clip(np.asarray(y_pred, dtype=float), 0.0, None)

    if yt.size == 0:
        raise ValueError("Cannot compute metrics on an empty array.")

    errors = yt - yp
    abs_errors = np.abs(errors)

    mae = float(np.mean(abs_errors))
    mse = float(np.mean(errors ** 2))
    rmse = float(np.sqrt(mse))

    # Safe MAPE: exclude y_true == 0 to avoid division by zero
    nonzero_mask = yt > 0.0
    if np.any(nonzero_mask):
        mape = float(np.mean(abs_errors[nonzero_mask] / yt[nonzero_mask]) * 100.0)
    else:
        mape = 0.0

    # WAPE: total absolute error normalized by total actual volume
    total_actual = float(np.sum(np.abs(yt)))
    wape = float((np.sum(abs_errors) / total_actual) * 100.0) if total_actual > 0 else 0.0

    # sMAPE: symmetric percentage error bounded in [0, 200]
    denom = np.abs(yt) + np.abs(yp)
    smape_terms = np.divide(
        2.0 * abs_errors,
        denom,
        out=np.zeros_like(abs_errors, dtype=float),
        where=denom > 1e-8,
    )
    smape = float(np.mean(smape_terms) * 100.0)

    bias = float(np.mean(yp - yt))

    return {
        "mae": round(mae, 4),
        "mse": round(mse, 4),
        "rmse": round(rmse, 4),
        "mape_nonzero": round(mape, 2),
        "wape": round(wape, 2),
        "smape": round(smape, 2),
        "bias": round(bias, 4),
        "nonzero_count": int(np.sum(nonzero_mask)),
        "zero_count": int(np.sum(~nonzero_mask)),
    }


def compute_product_level_metrics(
    eval_df: pd.DataFrame,
    actual_col: str = "quantity_sold",
    pred_col: str = "predicted_demand",
) -> pd.DataFrame:
    """Compute MAE, RMSE, WAPE, and bias grouped by stock_code."""
    rows = []
    for sku, grp in eval_df.groupby("stock_code"):
        m = compute_regression_metrics(grp[actual_col], grp[pred_col])
        mean_actual = float(grp[actual_col].mean())
        std_actual = float(grp[actual_col].std(ddof=0))
        cv = std_actual / mean_actual if mean_actual > 0 else 0.0
        pattern = "Stable" if cv < 0.75 else ("Seasonal/Moderate" if cv < 1.3 else "Erratic/High-Var")
        rows.append(
            {
                "stock_code": sku,
                "demand_pattern": pattern,
                "mean_actual": round(mean_actual, 3),
                "cv": round(cv, 3),
                **m,
            }
        )
    return pd.DataFrame(rows).sort_values("wape").reset_index(drop=True)
