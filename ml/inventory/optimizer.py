"""Inventory Optimization Engine converting demand forecasts into replenishment decisions.

Mathematical Foundations:
1. Safety Stock:
       SS = Z * sigma_d * sqrt(L)
   Assumes independent daily demand errors with standard deviation `sigma_d` and constant
   supplier lead time `L` days. `Z` corresponds to the desired cycle service level
   (e.g., Z=1.65 -> ~95%, Z=2.33 -> ~99%).
2. Reorder Point:
       ROP = D_avg * L + SS
   Triggers replenishment when effective stock drops to expected lead-time demand plus buffer.
3. Recommended Order Quantity:
       ROQ = max(0, TargetStock - CurrentInventory - IncomingStock)
   where TargetStock = D_avg * (L + target_coverage_days) + SS.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Dict, List


@dataclass
class InventoryDecision:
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

    def to_dict(self) -> Dict:
        return asdict(self)


def calculate_safety_stock(
    demand_std: float,
    lead_time_days: int,
    service_level_z: float = 1.65,
) -> int:
    """Compute statistical safety stock: Z * sigma_d * sqrt(L)."""
    if lead_time_days < 0 or demand_std < 0 or service_level_z < 0:
        raise ValueError("demand_std, lead_time_days, and service_level_z must be non-negative.")
    if lead_time_days == 0 or demand_std == 0:
        return 0
    return int(math.ceil(service_level_z * demand_std * math.sqrt(lead_time_days)))


def calculate_reorder_point(
    avg_daily_demand: float,
    lead_time_days: int,
    safety_stock: int,
) -> int:
    """Compute demand-based Reorder Point: avg_daily_demand * lead_time + safety_stock."""
    if avg_daily_demand < 0 or lead_time_days < 0 or safety_stock < 0:
        raise ValueError("Inputs to calculate_reorder_point must be non-negative.")
    return int(math.ceil(avg_daily_demand * lead_time_days + safety_stock))


def calculate_recommended_order_qty(
    target_stock_level: int,
    current_inventory: int,
    incoming_stock: int = 0,
) -> int:
    """Compute Recommended Order Quantity: max(0, TargetStock - Current - Incoming)."""
    return int(max(0, target_stock_level - current_inventory - incoming_stock))


def classify_inventory_status(
    current_stock: int,
    safety_stock: int,
    reorder_point: int,
    target_stock_level: int,
    days_of_supply: float,
) -> str:
    """Classify inventory health into one of 5 operational states."""
    if current_stock <= 0:
        return "Out of Stock"
    if current_stock <= safety_stock or days_of_supply <= 3.0:
        return "Critical Stock"
    if current_stock <= reorder_point:
        return "Low Stock"
    if current_stock > max(target_stock_level * 1.45, reorder_point * 2.0) or days_of_supply >= 45.0:
        return "Overstocked"
    return "Healthy Stock"


def optimize_sku_inventory(
    stock_code: str,
    product_name: str,
    category: str,
    supplier_name: str,
    current_stock: int,
    incoming_stock: int,
    lead_time_days: int,
    unit_cost: float,
    avg_daily_demand: float,
    demand_std: float,
    service_level_z: float = 1.65,
    target_coverage_days: int = 21,
) -> InventoryDecision:
    """Evaluate complete replenishment policy and operational insight for a single SKU."""
    avg_d = max(0.0, float(avg_daily_demand))
    std_d = max(0.0, float(demand_std))
    effective_stock = int(current_stock + incoming_stock)

    ss = calculate_safety_stock(std_d, lead_time_days, service_level_z=service_level_z)
    rop = calculate_reorder_point(avg_d, lead_time_days, ss)
    target_stock = int(math.ceil(avg_d * (lead_time_days + target_coverage_days) + ss))
    roq = calculate_recommended_order_qty(target_stock, current_stock, incoming_stock)

    days_of_supply = round(current_stock / avg_d, 1) if avg_d > 0.05 else 999.0
    cv = round(std_d / avg_d, 2) if avg_d > 0.05 else 0.0
    status = classify_inventory_status(current_stock, ss, rop, target_stock, days_of_supply)

    # Priority score for sorting urgent replenishment actions
    status_weight = {
        "Out of Stock": 100.0,
        "Critical Stock": 80.0,
        "Low Stock": 55.0,
        "Healthy Stock": 15.0,
        "Overstocked": 5.0,
    }[status]
    urgency_bonus = max(0.0, (rop - effective_stock) / max(rop, 1)) * 20.0
    priority_score = round(status_weight + urgency_bonus, 2)

    if status == "Out of Stock":
        insight = (
            f"{product_name} ({stock_code}) is OUT OF STOCK with forecasted demand of {avg_d:.1f} units/day; "
            f"expedite {roq} units immediately ({lead_time_days}d supplier lead time)."
        )
    elif status == "Critical Stock":
        insight = (
            f"{product_name} ({stock_code}) is in CRITICAL condition ({days_of_supply:.1f} days of supply left, "
            f"below safety stock {ss}); place urgent order for {roq} units."
        )
    elif status == "Low Stock":
        insight = (
            f"{product_name} ({stock_code}) dropped below Reorder Point ({rop} units); "
            f"replenish {roq} units to cover {lead_time_days + target_coverage_days} days."
        )
    elif status == "Overstocked":
        excess = max(0, current_stock - target_stock)
        insight = (
            f"{product_name} ({stock_code}) has excessive inventory ({days_of_supply:.1f} days of supply, "
            f"~{excess} excess units); pause reorders and consider promotional markdown."
        )
    elif cv >= 1.1:
        insight = (
            f"{product_name} ({stock_code}) is Healthy ({days_of_supply:.1f}d supply) but exhibits high demand "
            f"variability (CV={cv:.2f}); maintain safety stock buffer of {ss} units."
        )
    else:
        insight = (
            f"{product_name} ({stock_code}) is Healthy with {days_of_supply:.1f} days of supply "
            f"(stock={current_stock}, ROP={rop})."
        )

    return InventoryDecision(
        stock_code=stock_code,
        product_name=product_name,
        category=category,
        supplier_name=supplier_name,
        current_stock=int(current_stock),
        incoming_stock=int(incoming_stock),
        effective_stock=effective_stock,
        lead_time_days=int(lead_time_days),
        avg_daily_demand=round(avg_d, 2),
        demand_std=round(std_d, 2),
        demand_cv=cv,
        safety_stock=ss,
        reorder_point=rop,
        target_stock_level=target_stock,
        recommended_order_qty=roq,
        days_of_supply=days_of_supply,
        estimated_order_cost=round(roq * float(unit_cost), 2),
        inventory_status=status,
        priority_score=priority_score,
        insight=insight,
    )


def optimize_portfolio(
    items: List[Dict],
    service_level_z: float = 1.65,
    target_coverage_days: int = 21,
) -> List[InventoryDecision]:
    """Run inventory optimization across all SKUs sorted by replenishment priority."""
    decisions = [
        optimize_sku_inventory(
            stock_code=item["stock_code"],
            product_name=item["product_name"],
            category=item["category"],
            supplier_name=item["supplier_name"],
            current_stock=int(item["current_stock"]),
            incoming_stock=int(item.get("incoming_stock", 0)),
            lead_time_days=int(item["lead_time_days"]),
            unit_cost=float(item["unit_cost"]),
            avg_daily_demand=float(item["avg_daily_demand"]),
            demand_std=float(item["demand_std"]),
            service_level_z=service_level_z,
            target_coverage_days=target_coverage_days,
        )
        for item in items
    ]
    return sorted(decisions, key=lambda d: (-d.priority_score, -d.estimated_order_cost))
