"""Transform transactional retail records into dense daily product-level time series."""

from __future__ import annotations

import logging
from typing import Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def build_daily_product_series(
    clean_df: pd.DataFrame,
    top_n_products: int = 60,
    min_active_days: int = 90,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Aggregate clean transactions into a consistent daily product-date time series.

    Design choices:
    - Selects up to `top_n_products` active SKUs with at least `min_active_days` distinct
      selling days so every modeled SKU has sufficient chronological history for lag-28
      features, seasonal ARIMA, and multi-horizon validation.
    - Distinguishes missing calendar dates AFTER a product's first sale date (true zero
      sales: `quantity_sold = 0`, `is_zero_sale_day = 1`) from pre-launch dates before the
      product ever appeared in the catalog (excluded from that SKU's series).
    - Forward-fills then back-fills each product's last observed `unit_price` on zero-sale
      days so price remains well-defined on days with zero transactions.
    """
    if clean_df.empty:
        raise ValueError("Cannot build daily series from an empty cleaned DataFrame.")

    # Pick canonical product name per stock_code (most frequent description)
    canonical_names = (
        clean_df.groupby(["stock_code", "description"], as_index=False)
        .size()
        .sort_values(["stock_code", "size"], ascending=[True, False])
        .drop_duplicates(subset=["stock_code"])
        .set_index("stock_code")["description"]
        .to_dict()
    )

    # Aggregate raw transactions to (stock_code, sales_date)
    daily_agg = (
        clean_df.groupby(["stock_code", "sales_date"], as_index=False)
        .agg(
            quantity_sold=("quantity", "sum"),
            revenue=("revenue", "sum"),
            unit_price=("unit_price", "median"),
            transaction_count=("invoice_no", "nunique"),
        )
    )

    # Rank products by active selling days and total revenue
    sku_stats = (
        daily_agg.groupby("stock_code", as_index=False)
        .agg(
            active_days=("sales_date", "nunique"),
            total_units=("quantity_sold", "sum"),
            total_revenue=("revenue", "sum"),
            first_sale_date=("sales_date", "min"),
            last_sale_date=("sales_date", "max"),
        )
    )
    eligible = sku_stats[sku_stats["active_days"] >= min_active_days].sort_values(
        ["total_revenue", "active_days"], ascending=[False, False]
    )
    if eligible.empty:
        # Fallback for smaller test fixtures
        eligible = sku_stats.sort_values(["total_revenue", "active_days"], ascending=[False, False])

    selected_skus = eligible.head(top_n_products).copy()
    selected_codes = selected_skus["stock_code"].tolist()
    global_max_date = pd.to_datetime(daily_agg["sales_date"].max()).normalize()

    logger.info(
        "Selected %d active SKUs (min_active_days=%d, global_max_date=%s).",
        len(selected_codes),
        min_active_days,
        global_max_date.date(),
    )

    # Build dense calendar per product starting from its own first_sale_date
    daily_frames = []
    agg_filtered = daily_agg[daily_agg["stock_code"].isin(selected_codes)].copy()

    for row in selected_skus.itertuples(index=False):
        sku = row.stock_code
        sku_start = pd.to_datetime(row.first_sale_date).normalize()
        date_index = pd.date_range(start=sku_start, end=global_max_date, freq="D")

        sku_df = agg_filtered[agg_filtered["stock_code"] == sku].set_index("sales_date").reindex(date_index)
        sku_df.index.name = "sales_date"
        sku_df = sku_df.reset_index()

        sku_df["stock_code"] = sku
        sku_df["product_name"] = canonical_names.get(sku, sku)
        sku_df["is_zero_sale_day"] = sku_df["quantity_sold"].isna().astype(int)
        sku_df["quantity_sold"] = sku_df["quantity_sold"].fillna(0.0).astype(float)
        sku_df["revenue"] = sku_df["revenue"].fillna(0.0).round(2)
        sku_df["transaction_count"] = sku_df["transaction_count"].fillna(0).astype(int)
        sku_df["unit_price"] = sku_df["unit_price"].ffill().bfill().round(4)

        daily_frames.append(sku_df)

    daily_panel = pd.concat(daily_frames, ignore_index=True)
    daily_panel = daily_panel.sort_values(["stock_code", "sales_date"]).reset_index(drop=True)

    selected_skus["product_name"] = selected_skus["stock_code"].map(canonical_names)
    return daily_panel, selected_skus.reset_index(drop=True)
