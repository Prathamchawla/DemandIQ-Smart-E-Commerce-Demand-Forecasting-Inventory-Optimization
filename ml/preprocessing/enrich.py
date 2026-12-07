"""Supplementary simulated business enrichment (categories, suppliers, lead times, promos, inventory).

IMPORTANT TRANSPARENCY NOTE:
The UCI Online Retail dataset provides historical transactions (InvoiceNo, StockCode,
Description, Quantity, InvoiceDate, UnitPrice, CustomerID, Country) but does NOT
contain warehouse stock on hand, supplier lead times, or explicit promotion flags.
This module deterministically derives product categories from real descriptions and
generates reproducible simulated inventory, supplier, and promotion attributes—clearly
marked with `is_simulated_*` flags—so the inventory optimization engine operates on
realistic business constraints.
"""

from __future__ import annotations

import hashlib
import logging
from typing import Tuple

import numpy as np
import pandas as pd

from ml.preprocessing.validate import DailyProductSalesSchema, ProductCatalogSchema, validate_dataframe

logger = logging.getLogger(__name__)

CATEGORY_KEYWORDS = [
    ("Lighting & Lanterns", ["light", "lantern", "candle", "t-light", "tealight", "lamp", "holder"]),
    ("Kitchen & Dining", ["mug", "cup", "bowl", "plate", "cake", "lunch", "tea", "coffee", "bottle", "jar", "tin", "spoon"]),
    ("Bags & Accessories", ["bag", "tote", "purse", "wallet", "umbrella", "pouch", "backpack"]),
    ("Home Decor", ["sign", "frame", "heart", "clock", "mirror", "vase", "cushion", "bunting", "garland", "hang"]),
    ("Stationery & Crafts", ["card", "notebook", "pen", "pencil", "tape", "ribbon", "craft", "wrap", "paper", "sticker"]),
    ("Seasonal & Gifts", ["christmas", "xmas", "santa", "tree", "easter", "party", "gift", "box"]),
    ("Garden & Outdoor", ["garden", "bird", "plant", "pot", "flower", "outdoor"]),
]

SUPPLIER_MAP = {
    "Lighting & Lanterns": ("SUP-001", "Lumina Homeware Ltd", 7),
    "Kitchen & Dining": ("SUP-002", "Albion Tableware Co", 10),
    "Bags & Accessories": ("SUP-003", "Thames Textile & Bags", 12),
    "Home Decor": ("SUP-004", "Cotswold Living Craft", 9),
    "Stationery & Crafts": ("SUP-005", "PaperMill Studio UK", 5),
    "Seasonal & Gifts": ("SUP-006", "Festive Imports Group", 14),
    "Garden & Outdoor": ("SUP-007", "Greenfield Supply Co", 11),
    "General Merchandise": ("SUP-008", "Metro Wholesale Partners", 8),
}


def classify_category(description: str) -> str:
    """Assign a human-readable category from a product description."""
    lower = str(description).lower()
    for category, keywords in CATEGORY_KEYWORDS:
        if any(kw in lower for kw in keywords):
            return category
    return "General Merchandise"


def _deterministic_seed(stock_code: str) -> int:
    digest = hashlib.sha256(stock_code.encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


def enrich_with_business_attributes(
    daily_panel: pd.DataFrame,
    random_seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Add derived categories plus clearly tagged simulated promos, suppliers, and inventory.

    Returns:
        enriched_daily_df: Daily product-date DataFrame validated against DailyProductSalesSchema.
        product_catalog_df: SKU-level catalog & inventory snapshot validated against ProductCatalogSchema.
    """
    df = daily_panel.copy()
    rng = np.random.default_rng(random_seed)

    # 1. Derive product categories from real product descriptions
    sku_names = df.groupby("stock_code")["product_name"].first().to_dict()
    sku_categories = {sku: classify_category(name) for sku, name in sku_names.items()}
    df["category"] = df["stock_code"].map(sku_categories)

    # 2. Simulate promotional calendar & discount percentage
    # Detect natural price drops vs trailing median OR scheduled weekend/seasonal promos
    sku_median_price = df.groupby("stock_code")["unit_price"].transform("median")
    price_discount = np.clip((sku_median_price - df["unit_price"]) / np.maximum(sku_median_price, 1e-6), 0.0, 0.5)

    # Deterministic promo bursts (~10% of days in Nov/Dec and mid-month weekends)
    dates = pd.to_datetime(df["sales_date"])
    seasonal_promo = ((dates.dt.month.isin([11, 12])) & (dates.dt.day.isin([11, 12, 25, 26, 27]))).astype(int)
    hash_vals = df["stock_code"].map(_deterministic_seed)
    pseudo_promo = (((dates.dt.dayofyear + hash_vals) % 19) == 0).astype(int)

    is_promo = ((price_discount >= 0.08) | (seasonal_promo == 1) | (pseudo_promo == 1)).astype(int)
    random_disc = np.where(is_promo == 1, rng.uniform(0.08, 0.25, size=len(df)), 0.0)
    discount_pct = np.maximum(price_discount, random_disc).round(3)

    df["discount_pct"] = np.clip(discount_pct, 0.0, 0.8)
    df["is_promotion"] = is_promo
    df["is_simulated_promo"] = True

    enriched_daily_df = validate_dataframe(df, DailyProductSalesSchema)

    # 3. Build SKU-level product catalog & simulated warehouse inventory snapshot
    # Intentionally span realistic stock states (Out of Stock, Critical, Low, Healthy, Overstocked)
    catalog_rows = []
    sorted_skus = sorted(sku_names.keys())

    # Use last 30 days of demand to anchor realistic inventory levels
    max_date = enriched_daily_df["sales_date"].max()
    recent_cutoff = max_date - pd.Timedelta(days=30)
    recent_df = enriched_daily_df[enriched_daily_df["sales_date"] > recent_cutoff]

    for idx, sku in enumerate(sorted_skus):
        sku_hist = enriched_daily_df[enriched_daily_df["stock_code"] == sku]
        sku_recent = recent_df[recent_df["stock_code"] == sku]
        avg_daily = float(sku_recent["quantity_sold"].mean()) if not sku_recent.empty else float(sku_hist["quantity_sold"].mean())
        avg_daily = max(avg_daily, 1.0)
        std_daily = float(sku_recent["quantity_sold"].std(ddof=0)) if len(sku_recent) > 1 else float(sku_hist["quantity_sold"].std(ddof=0))

        category = sku_categories[sku]
        supplier_id, supplier_name, base_lead = SUPPLIER_MAP.get(category, SUPPLIER_MAP["General Merchandise"])
        sku_rng = np.random.default_rng(_deterministic_seed(sku) % 100_000)
        lead_time = int(np.clip(base_lead + int(sku_rng.integers(-2, 4)), 3, 21))

        # Assign coverage bands cyclically so all 5 operational stock health categories appear organically
        band = idx % 10
        if band == 0:
            coverage_days = 0.0  # Out of Stock
            incoming = int(round(avg_daily * lead_time))
        elif band in (1, 2):
            coverage_days = float(sku_rng.uniform(1.5, 4.0))  # Critical Stock
            incoming = int(round(avg_daily * 2)) if band == 2 else 0
        elif band in (3, 4):
            low_b = max(3.5, lead_time * 0.6)
            high_b = max(low_b + 1.0, lead_time + 1.5)
            coverage_days = float(sku_rng.uniform(low_b, high_b))  # Low Stock
            incoming = 0
        elif band in (5, 6, 7, 8):
            coverage_days = float(sku_rng.uniform(lead_time + 6.0, lead_time + 22.0))  # Healthy Stock
            incoming = 0
        else:
            coverage_days = float(sku_rng.uniform(45.0, 75.0))  # Overstocked
            incoming = 0

        current_stock = int(max(0, round(avg_daily * coverage_days)))
        median_price = float(sku_hist["unit_price"].median())
        unit_cost = round(median_price * float(sku_rng.uniform(0.45, 0.65)), 2)

        catalog_rows.append(
            {
                "stock_code": sku,
                "product_name": sku_names[sku],
                "category": category,
                "unit_price": round(median_price, 2),
                "unit_cost": max(unit_cost, 0.10),
                "supplier_code": supplier_id,
                "supplier_name": supplier_name,
                "lead_time_days": lead_time,
                "current_stock": current_stock,
                "incoming_stock": incoming,
                "historical_avg_daily_demand": round(avg_daily, 3),
                "historical_std_daily_demand": round(std_daily, 3),
                "is_simulated_inventory": True,
            }
        )

    catalog_df = pd.DataFrame(catalog_rows)
    catalog_df = validate_dataframe(catalog_df, ProductCatalogSchema)
    logger.info("Built product catalog and inventory snapshot for %d SKUs.", len(catalog_df))
    return enriched_daily_df, catalog_df
