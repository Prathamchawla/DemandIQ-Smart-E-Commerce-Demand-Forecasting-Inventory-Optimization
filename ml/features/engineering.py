"""Leak-free feature engineering for e-commerce demand forecasting.

Mathematical & Anti-Leakage Guarantees:
1. Every lag feature l_k(t) = y_{t-k} uses strict `.shift(k)` grouped by `stock_code`.
2. Every rolling statistic at day t is computed over the shifted series y_{t-1}, y_{t-2}, ..., y_{t-w}
   via `series.shift(1).rolling(window=w)`, guaranteeing zero target leakage from day t.
3. Chronological Train / Validation / Test splits partition by calendar date cutoff rather than
   random sampling, and any encoders/scalers fit exclusively on the training partition.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# UK retail & bank holidays covering UCI Online Retail (Dec 2010 - Dec 2011) plus fixed annual dates
UK_FIXED_HOLIDAYS = {(1, 1), (12, 25), (12, 26)}
UK_SPECIFIC_HOLIDAYS = {
    "2010-12-25", "2010-12-26", "2010-12-27", "2010-12-28",
    "2011-01-01", "2011-01-03", "2011-04-22", "2011-04-25",
    "2011-04-29", "2011-05-02", "2011-05-30", "2011-08-29",
    "2011-12-25", "2011-12-26", "2011-12-27",
}

NUMERIC_FEATURE_COLUMNS = [
    "day_of_week",
    "day_of_month",
    "month",
    "quarter",
    "year",
    "is_weekend",
    "is_holiday",
    "dow_sin",
    "dow_cos",
    "month_sin",
    "month_cos",
    "sales_lag_1",
    "sales_lag_7",
    "sales_lag_14",
    "sales_lag_28",
    "rolling_mean_7",
    "rolling_mean_14",
    "rolling_mean_28",
    "rolling_std_7",
    "rolling_std_14",
    "rolling_std_28",
    "rolling_min_7",
    "rolling_max_7",
    "rolling_min_28",
    "rolling_max_28",
    "unit_price",
    "discount_pct",
    "is_promotion",
    "historical_revenue_lag_1",
    "rolling_revenue_7",
    "inventory_level",
    "lead_time_days",
]

CATEGORICAL_FEATURE_COLUMNS = ["stock_code", "category"]


@dataclass
class ChronologicalSplit:
    """Container for strictly chronological train, validation, and test datasets."""

    train_df: pd.DataFrame
    val_df: pd.DataFrame
    test_df: pd.DataFrame
    train_end_date: pd.Timestamp
    val_end_date: pd.Timestamp
    test_end_date: pd.Timestamp


def _is_holiday_series(dates: pd.Series) -> pd.Series:
    date_strs = dates.dt.strftime("%Y-%m-%d")
    fixed = [(m, d) in UK_FIXED_HOLIDAYS for m, d in zip(dates.dt.month, dates.dt.day)]
    return (date_strs.isin(UK_SPECIFIC_HOLIDAYS) | pd.Series(fixed, index=dates.index)).astype(int)


def engineer_features(
    daily_df: pd.DataFrame,
    catalog_df: pd.DataFrame | None = None,
    drop_warmup_rows: bool = True,
) -> pd.DataFrame:
    """Create calendar, shifted lag, shifted rolling, and business features without data leakage."""
    if daily_df.empty:
        raise ValueError("Cannot engineer features from an empty daily DataFrame.")

    df = daily_df.copy()
    df["sales_date"] = pd.to_datetime(df["sales_date"]).dt.normalize()
    df = df.sort_values(["stock_code", "sales_date"]).reset_index(drop=True)

    # Merge business inventory & supplier lead-time attributes if provided
    if catalog_df is not None and not catalog_df.empty:
        meta = catalog_df[["stock_code", "current_stock", "lead_time_days", "category"]].drop_duplicates("stock_code")
        df = df.merge(meta, on="stock_code", how="left", suffixes=("", "_cat"))
        if "category_cat" in df.columns:
            df["category"] = df["category"].fillna(df["category_cat"])
            df = df.drop(columns=["category_cat"])
        df["inventory_level"] = df["current_stock"].fillna(0).astype(float)
        df["lead_time_days"] = df["lead_time_days"].fillna(7).astype(int)
        df = df.drop(columns=["current_stock"])
    else:
        if "inventory_level" not in df.columns:
            df["inventory_level"] = 100.0
        if "lead_time_days" not in df.columns:
            df["lead_time_days"] = 7
        if "category" not in df.columns:
            df["category"] = "General Merchandise"

    # 1. Calendar features
    dt = df["sales_date"].dt
    df["day_of_week"] = dt.dayofweek.astype(int)
    df["day_of_month"] = dt.day.astype(int)
    df["month"] = dt.month.astype(int)
    df["quarter"] = dt.quarter.astype(int)
    df["year"] = dt.year.astype(int)
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["is_holiday"] = _is_holiday_series(df["sales_date"])
    df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7.0)
    df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7.0)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12.0)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12.0)

    # 2. Lag features (grouped strictly by stock_code)
    grouped_qty = df.groupby("stock_code", sort=False)["quantity_sold"]
    for lag in (1, 7, 14, 28):
        df[f"sales_lag_{lag}"] = grouped_qty.shift(lag)

    # 3. Rolling statistics on SHIFTED demand (t-1 backwards) -> zero leakage from t
    shifted_qty = grouped_qty.shift(1)
    for window in (7, 14, 28):
        roller = shifted_qty.groupby(df["stock_code"], sort=False).rolling(window=window, min_periods=1)
        df[f"rolling_mean_{window}"] = roller.mean().reset_index(level=0, drop=True)
        df[f"rolling_std_{window}"] = roller.std(ddof=0).fillna(0.0).reset_index(level=0, drop=True)

    for window in (7, 28):
        roller = shifted_qty.groupby(df["stock_code"], sort=False).rolling(window=window, min_periods=1)
        df[f"rolling_min_{window}"] = roller.min().reset_index(level=0, drop=True)
        df[f"rolling_max_{window}"] = roller.max().reset_index(level=0, drop=True)

    # 4. Lagged revenue features (revenue at time t is unknown prior to day t!)
    grouped_rev = df.groupby("stock_code", sort=False)["revenue"]
    df["historical_revenue_lag_1"] = grouped_rev.shift(1)
    shifted_rev = grouped_rev.shift(1)
    df["rolling_revenue_7"] = (
        shifted_rev.groupby(df["stock_code"], sort=False)
        .rolling(window=7, min_periods=1)
        .mean()
        .reset_index(level=0, drop=True)
    )

    if drop_warmup_rows:
        before = len(df)
        df = df.dropna(subset=["sales_lag_28", "historical_revenue_lag_1"]).reset_index(drop=True)
        logger.info("Dropped %d warm-up rows lacking 28-day lag history; %d rows remain.", before - len(df), len(df))

    return df


def split_chronologically(
    feature_df: pd.DataFrame,
    val_days: int = 28,
    test_days: int = 28,
) -> ChronologicalSplit:
    """Partition engineered dataset strictly by date into Train / Validation / Test sets."""
    if feature_df.empty:
        raise ValueError("Cannot split an empty feature DataFrame.")

    df = feature_df.copy()
    df["sales_date"] = pd.to_datetime(df["sales_date"]).dt.normalize()
    max_date = df["sales_date"].max()
    min_date = df["sales_date"].min()
    total_span = (max_date - min_date).days + 1

    if total_span <= (val_days + test_days + 14):
        # Adapt cleanly for small unit-test fixtures while remaining chronological
        unique_dates = sorted(df["sales_date"].unique())
        n_dates = len(unique_dates)
        if n_dates < 6:
            raise ValueError(f"Insufficient distinct dates ({n_dates}) for chronological split.")
        test_start = unique_dates[max(2, int(n_dates * 0.8))]
        val_start = unique_dates[max(1, int(n_dates * 0.65))]
    else:
        test_start = max_date - pd.Timedelta(days=test_days - 1)
        val_start = test_start - pd.Timedelta(days=val_days)

    train_df = df[df["sales_date"] < val_start].copy()
    val_df = df[(df["sales_date"] >= val_start) & (df["sales_date"] < test_start)].copy()
    test_df = df[df["sales_date"] >= test_start].copy()

    if train_df.empty or val_df.empty or test_df.empty:
        raise ValueError(
            f"Empty partition after chronological split: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}"
        )

    logger.info(
        "Chronological split complete | train=%d (<= %s) | val=%d (%s..%s) | test=%d (>= %s)",
        len(train_df),
        train_df["sales_date"].max().date(),
        len(val_df),
        val_df["sales_date"].min().date(),
        val_df["sales_date"].max().date(),
        len(test_df),
        test_df["sales_date"].min().date(),
    )

    return ChronologicalSplit(
        train_df=train_df.reset_index(drop=True),
        val_df=val_df.reset_index(drop=True),
        test_df=test_df.reset_index(drop=True),
        train_end_date=pd.Timestamp(train_df["sales_date"].max()),
        val_end_date=pd.Timestamp(val_df["sales_date"].max()),
        test_end_date=pd.Timestamp(test_df["sales_date"].max()),
    )


def build_next_step_feature_row(
    history_quantities: List[float],
    history_revenues: List[float],
    target_date: pd.Timestamp,
    stock_code: str,
    category: str,
    unit_price: float,
    discount_pct: float,
    is_promotion: int,
    inventory_level: float,
    lead_time_days: int,
) -> Dict[str, float | int | str]:
    """Construct a single-day feature vector from prior demand history for recursive forecasting."""
    n = len(history_quantities)
    if n == 0:
        raise ValueError("history_quantities must contain at least 1 prior observation.")

    def _lag(k: int) -> float:
        return float(history_quantities[-k]) if n >= k else float(history_quantities[0])

    def _window(w: int) -> np.ndarray:
        return np.asarray(history_quantities[-w:], dtype=float)

    rev_window = np.asarray(history_revenues[-7:], dtype=float) if history_revenues else np.array([0.0])

    dow = int(target_date.dayofweek)
    month = int(target_date.month)
    is_hol = int(
        target_date.strftime("%Y-%m-%d") in UK_SPECIFIC_HOLIDAYS
        or (target_date.month, target_date.day) in UK_FIXED_HOLIDAYS
    )

    w7 = _window(7)
    w14 = _window(14)
    w28 = _window(28)

    return {
        "stock_code": stock_code,
        "category": category,
        "day_of_week": dow,
        "day_of_month": int(target_date.day),
        "month": month,
        "quarter": int(target_date.quarter),
        "year": int(target_date.year),
        "is_weekend": int(dow >= 5),
        "is_holiday": is_hol,
        "dow_sin": float(np.sin(2 * np.pi * dow / 7.0)),
        "dow_cos": float(np.cos(2 * np.pi * dow / 7.0)),
        "month_sin": float(np.sin(2 * np.pi * month / 12.0)),
        "month_cos": float(np.cos(2 * np.pi * month / 12.0)),
        "sales_lag_1": _lag(1),
        "sales_lag_7": _lag(7),
        "sales_lag_14": _lag(14),
        "sales_lag_28": _lag(28),
        "rolling_mean_7": float(np.mean(w7)),
        "rolling_mean_14": float(np.mean(w14)),
        "rolling_mean_28": float(np.mean(w28)),
        "rolling_std_7": float(np.std(w7, ddof=0)),
        "rolling_std_14": float(np.std(w14, ddof=0)),
        "rolling_std_28": float(np.std(w28, ddof=0)),
        "rolling_min_7": float(np.min(w7)),
        "rolling_max_7": float(np.max(w7)),
        "rolling_min_28": float(np.min(w28)),
        "rolling_max_28": float(np.max(w28)),
        "unit_price": float(unit_price),
        "discount_pct": float(discount_pct),
        "is_promotion": int(is_promotion),
        "historical_revenue_lag_1": float(history_revenues[-1]) if history_revenues else 0.0,
        "rolling_revenue_7": float(np.mean(rev_window)),
        "inventory_level": float(inventory_level),
        "lead_time_days": int(lead_time_days),
    }
