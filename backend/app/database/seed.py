"""Idempotent database initializer and seeder loading processed ML data and model artifacts."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict

import pandas as pd
from sqlalchemy.orm import Session

from backend.app.core.config import get_settings
from backend.app.database.session import Base, SessionLocal, engine
from backend.app.models.entities import (
    Category,
    DailyProductSales,
    Forecast,
    Inventory,
    ModelVersion,
    PredictionHistory,
    Product,
    ReorderRecommendation,
    SalesTransaction,
    Supplier,
)
from ml.inventory.optimizer import optimize_sku_inventory

logger = logging.getLogger(__name__)


def init_and_seed_database(
    db: Session,
    processed_dir: Path | None = None,
    artifacts_dir: Path | None = None,
    max_transactions_to_seed: int = 15000,
) -> Dict[str, int]:
    """Create tables if needed and populate normalized relational tables idempotently."""
    settings = get_settings()
    proc_dir = processed_dir or Path(settings.processed_data_dir)
    art_dir = artifacts_dir or Path(settings.artifacts_dir)

    Base.metadata.create_all(bind=engine)

    if db.query(Product).count() > 0:
        logger.info("Database already seeded (%d products); skipping duplicate seed.", db.query(Product).count())
        return {"products": db.query(Product).count(), "seeded_now": 0}

    catalog_df = pd.read_parquet(proc_dir / "product_catalog.parquet")
    daily_df = pd.read_parquet(proc_dir / "daily_product_sales.parquet")
    clean_tx_df = pd.read_parquet(proc_dir / "cleaned_transactions.parquet")

    # 1. Seed Categories
    category_map: Dict[str, Category] = {}
    for cat_name in sorted(catalog_df["category"].unique()):
        cat = Category(name=str(cat_name), description=f"E-commerce category: {cat_name}")
        db.add(cat)
        category_map[str(cat_name)] = cat
    db.flush()

    # 2. Seed Suppliers
    supplier_map: Dict[str, Supplier] = {}
    for sup_code, sup_grp in catalog_df.groupby("supplier_code"):
        sup = Supplier(
            supplier_code=str(sup_code),
            name=str(sup_grp["supplier_name"].iloc[0]),
            default_lead_time_days=int(sup_grp["lead_time_days"].median()),
            is_simulated=True,
        )
        db.add(sup)
        supplier_map[str(sup_code)] = sup
    db.flush()

    # 3. Seed Products + Initial Inventory + Reorder Recommendations
    product_map: Dict[str, Product] = {}
    for row in catalog_df.itertuples(index=False):
        prod = Product(
            stock_code=str(row.stock_code),
            product_name=str(row.product_name),
            unit_price=float(row.unit_price),
            unit_cost=float(row.unit_cost),
            lead_time_days=int(row.lead_time_days),
            category_id=category_map[str(row.category)].id,
            supplier_id=supplier_map[str(row.supplier_code)].id,
        )
        db.add(prod)
        db.flush()
        product_map[str(row.stock_code)] = prod

        decision = optimize_sku_inventory(
            stock_code=str(row.stock_code),
            product_name=str(row.product_name),
            category=str(row.category),
            supplier_name=str(row.supplier_name),
            current_stock=int(row.current_stock),
            incoming_stock=int(row.incoming_stock),
            lead_time_days=int(row.lead_time_days),
            unit_cost=float(row.unit_cost),
            avg_daily_demand=float(row.historical_avg_daily_demand),
            demand_std=float(row.historical_std_daily_demand),
            service_level_z=settings.default_service_level_z,
            target_coverage_days=settings.default_target_coverage_days,
        )

        db.add(
            Inventory(
                product_id=prod.id,
                current_stock=decision.current_stock,
                incoming_stock=decision.incoming_stock,
                safety_stock=decision.safety_stock,
                reorder_point=decision.reorder_point,
                target_stock_level=decision.target_stock_level,
                inventory_status=decision.inventory_status,
                is_simulated=True,
            )
        )
        db.add(
            ReorderRecommendation(
                product_id=prod.id,
                avg_daily_demand=decision.avg_daily_demand,
                safety_stock=decision.safety_stock,
                reorder_point=decision.reorder_point,
                target_stock_level=decision.target_stock_level,
                recommended_order_qty=decision.recommended_order_qty,
                estimated_order_cost=decision.estimated_order_cost,
                days_of_supply=decision.days_of_supply,
                inventory_status=decision.inventory_status,
                priority_score=decision.priority_score,
                insight=decision.insight,
            )
        )

    # 4. Bulk Seed Daily Product Sales
    daily_df["sales_date"] = pd.to_datetime(daily_df["sales_date"]).dt.date
    daily_records = [
        DailyProductSales(
            product_id=product_map[str(r.stock_code)].id,
            sales_date=r.sales_date,
            quantity_sold=float(r.quantity_sold),
            revenue=float(r.revenue),
            unit_price=float(r.unit_price),
            transaction_count=int(r.transaction_count),
            discount_pct=float(r.discount_pct),
            is_promotion=bool(r.is_promotion),
            is_zero_sale_day=bool(r.is_zero_sale_day),
        )
        for r in daily_df.itertuples(index=False)
        if str(r.stock_code) in product_map
    ]
    db.bulk_save_objects(daily_records)

    # 5. Seed Recent Transactions for modeled SKUs
    modeled_tx = clean_tx_df[clean_tx_df["stock_code"].isin(product_map.keys())].tail(max_transactions_to_seed)
    tx_records = [
        SalesTransaction(
            invoice_no=str(r.invoice_no),
            product_id=product_map[str(r.stock_code)].id,
            invoice_date=pd.Timestamp(r.invoice_date).to_pydatetime(),
            quantity=int(r.quantity),
            unit_price=float(r.unit_price),
            revenue=float(r.revenue),
            customer_id=str(r.customer_id),
            country=str(r.country),
        )
        for r in modeled_tx.itertuples(index=False)
    ]
    db.bulk_save_objects(tx_records)

    # 6. Seed Model Versions & Historical Test Predictions if training artifacts exist
    comp_path = art_dir / "model_comparison.json"
    if comp_path.exists():
        comp = json.loads(comp_path.read_text(encoding="utf-8"))
        champ_name = comp.get("champion_model", "")
        champ_version = comp.get("registry_version", "v1")
        for row in comp.get("leaderboard", []):
            is_prod = row["model_name"] == champ_name
            db.add(
                ModelVersion(
                    model_name=row["model_name"],
                    version=champ_version if is_prod else "v1",
                    algorithm=row["model_name"],
                    val_mae=float(row["val"]["mae"]),
                    val_rmse=float(row["val"]["rmse"]),
                    val_wape=float(row["val"]["wape"]),
                    test_mae=float(row["test"]["mae"]),
                    test_rmse=float(row["test"]["rmse"]),
                    test_wape=float(row["test"]["wape"]),
                    metrics_json=row,
                    is_production=is_prod,
                )
            )
        db.flush()

    test_pred_path = art_dir / "test_predictions.parquet"
    if test_pred_path.exists():
        tp_df = pd.read_parquet(test_pred_path)
        tp_df["sales_date"] = pd.to_datetime(tp_df["sales_date"]).dt.date
        champ_label = comp.get("champion_model", "champion") if comp_path.exists() else "champion"
        hist_rows = [
            PredictionHistory(
                stock_code=str(r.stock_code),
                prediction_date=r.sales_date,
                model_name=champ_label,
                predicted_demand=float(r.predicted_demand),
                actual_demand=float(r.quantity_sold),
                absolute_error=round(abs(float(r.quantity_sold) - float(r.predicted_demand)), 3),
            )
            for r in tp_df.itertuples(index=False)
        ]
        db.bulk_save_objects(hist_rows)

    db.commit()
    counts = {
        "products": len(product_map),
        "daily_sales_rows": len(daily_records),
        "transactions_seeded": len(tx_records),
        "seeded_now": 1,
    }
    logger.info("Database seeding completed: %s", counts)
    return counts


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    with SessionLocal() as session:
        res = init_and_seed_database(session)
        print(json.dumps(res, indent=2))
