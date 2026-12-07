"""Inventory optimization service backed by PostgreSQL product & sales tables."""

from __future__ import annotations

from collections import Counter
from typing import Dict, List

import numpy as np
from sqlalchemy import func
from sqlalchemy.orm import Session, joinedload

from backend.app.core.config import get_settings
from backend.app.core.metrics import LOW_STOCK_SKUS_GAUGE
from backend.app.models.entities import DailyProductSales, Product
from ml.inventory.optimizer import optimize_portfolio


def compute_live_inventory_status(
    db: Session,
    service_level_z: float | None = None,
    target_coverage_days: int | None = None,
) -> Dict:
    """Compute live safety stock, reorder points, and replenishment recommendations for all SKUs."""
    settings = get_settings()
    z = service_level_z if service_level_z is not None else settings.default_service_level_z
    cov_days = target_coverage_days if target_coverage_days is not None else settings.default_target_coverage_days

    products: List[Product] = (
        db.query(Product)
        .options(joinedload(Product.category), joinedload(Product.supplier), joinedload(Product.inventory))
        .all()
    )

    # Fetch recent 30-day sales window per product for demand mean & std
    max_date = db.query(func.max(DailyProductSales.sales_date)).scalar()
    sales_stats: Dict[int, tuple[float, float]] = {}
    if max_date is not None:
        all_sales = db.query(
            DailyProductSales.product_id,
            DailyProductSales.sales_date,
            DailyProductSales.quantity_sold,
        ).all()
        by_prod: Dict[int, List[float]] = {}
        for pid, sdate, qty in all_sales:
            if (max_date - sdate).days <= 30:
                by_prod.setdefault(pid, []).append(float(qty))
        for pid, qtys in by_prod.items():
            arr = np.asarray(qtys, dtype=float)
            sales_stats[pid] = (float(np.mean(arr)), float(np.std(arr, ddof=0)))

    items_input = []
    for p in products:
        avg_d, std_d = sales_stats.get(p.id, (2.0, 1.5))
        inv = p.inventory
        items_input.append(
            {
                "stock_code": p.stock_code,
                "product_name": p.product_name,
                "category": p.category.name if p.category else "General Merchandise",
                "supplier_name": p.supplier.name if p.supplier else "Default Supplier",
                "current_stock": inv.current_stock if inv else 0,
                "incoming_stock": inv.incoming_stock if inv else 0,
                "lead_time_days": p.lead_time_days,
                "unit_cost": p.unit_cost,
                "avg_daily_demand": max(avg_d, 0.25),
                "demand_std": max(std_d, 0.2),
            }
        )

    decisions = [d.to_dict() for d in optimize_portfolio(items_input, service_level_z=z, target_coverage_days=cov_days)]
    status_counts = Counter(d["inventory_status"] for d in decisions)

    at_risk_count = (
        status_counts.get("Out of Stock", 0)
        + status_counts.get("Critical Stock", 0)
        + status_counts.get("Low Stock", 0)
    )
    LOW_STOCK_SKUS_GAUGE.set(at_risk_count)

    total_cost = round(sum(d["estimated_order_cost"] for d in decisions), 2)
    return {
        "summary": {
            "total_skus": len(decisions),
            "Out of Stock": status_counts.get("Out of Stock", 0),
            "Critical Stock": status_counts.get("Critical Stock", 0),
            "Low Stock": status_counts.get("Low Stock", 0),
            "Healthy Stock": status_counts.get("Healthy Stock", 0),
            "Overstocked": status_counts.get("Overstocked", 0),
        },
        "total_recommended_order_cost": total_cost,
        "items": decisions,
    }
