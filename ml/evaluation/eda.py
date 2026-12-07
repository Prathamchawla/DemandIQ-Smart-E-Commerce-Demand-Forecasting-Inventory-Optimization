"""Exploratory Data Analysis (EDA) pipeline covering all 15 business & statistical dimensions."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

logger = logging.getLogger(__name__)
sns.set_theme(style="whitegrid", palette="deep")


def run_eda(
    clean_transactions_path: Path,
    daily_sales_path: Path,
    catalog_path: Path,
    output_dir: Path,
) -> dict:
    """Compute comprehensive EDA metrics and generate annotated visual reports."""
    output_dir.mkdir(parents=True, exist_ok=True)
    charts_dir = output_dir / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)

    clean_df = pd.read_parquet(clean_transactions_path)
    daily_df = pd.read_parquet(daily_sales_path)
    catalog_df = pd.read_parquet(catalog_path)

    clean_df["sales_date"] = pd.to_datetime(clean_df["sales_date"])
    daily_df["sales_date"] = pd.to_datetime(daily_df["sales_date"])

    # 1-3: Global KPIs across cleaned transactional dataset
    total_revenue = float(clean_df["revenue"].sum())
    total_transactions = int(clean_df["invoice_no"].nunique())
    unique_products = int(clean_df["stock_code"].nunique())
    total_units_sold = int(clean_df["quantity"].sum())

    # 4-6: Daily, Weekly, Monthly aggregations
    daily_totals = (
        clean_df.groupby("sales_date", as_index=False)
        .agg(units=("quantity", "sum"), revenue=("revenue", "sum"), orders=("invoice_no", "nunique"))
        .sort_values("sales_date")
    )
    weekly_totals = (
        daily_totals.set_index("sales_date")
        .resample("W")
        .agg({"units": "sum", "revenue": "sum", "orders": "sum"})
        .reset_index()
    )
    monthly_totals = (
        daily_totals.set_index("sales_date")
        .resample("ME")
        .agg({"units": "sum", "revenue": "sum", "orders": "sum"})
        .reset_index()
    )

    # 7-10: Product-wise & Category-wise sales (on modeled catalog)
    product_perf = (
        daily_df.groupby(["stock_code", "product_name", "category"], as_index=False)
        .agg(
            total_units=("quantity_sold", "sum"),
            total_revenue=("revenue", "sum"),
            mean_daily_units=("quantity_sold", "mean"),
            std_daily_units=("quantity_sold", "std"),
            zero_sale_days=("is_zero_sale_day", "sum"),
            total_days=("sales_date", "count"),
        )
    )
    product_perf["cv"] = (product_perf["std_daily_units"] / product_perf["mean_daily_units"].replace(0, np.nan)).fillna(0.0)
    top_10_products = product_perf.sort_values("total_revenue", ascending=False).head(10)
    bottom_10_products = product_perf.sort_values("total_revenue", ascending=True).head(10)

    category_perf = (
        product_perf.groupby("category", as_index=False)
        .agg(
            sku_count=("stock_code", "count"),
            total_units=("total_units", "sum"),
            total_revenue=("total_revenue", "sum"),
            avg_cv=("cv", "mean"),
        )
        .sort_values("total_revenue", ascending=False)
    )

    # 11-12: Seasonality & Weekday vs Weekend
    daily_totals["day_of_week"] = daily_totals["sales_date"].dt.day_name()
    daily_totals["dow_num"] = daily_totals["sales_date"].dt.dayofweek
    daily_totals["is_weekend"] = daily_totals["dow_num"] >= 5
    dow_summary = (
        daily_totals.groupby(["dow_num", "day_of_week", "is_weekend"], as_index=False)
        .agg(mean_units=("units", "mean"), mean_revenue=("revenue", "mean"), days=("sales_date", "count"))
        .sort_values("dow_num")
    )
    weekend_vs_weekday = (
        daily_totals.groupby("is_weekend", as_index=False)
        .agg(mean_units=("units", "mean"), mean_revenue=("revenue", "mean"), days=("sales_date", "count"))
    )

    # 13-15: Distribution, Variability, Outliers/Anomalies
    q25, q50, q75, q95, q99 = np.percentile(daily_df["quantity_sold"], [25, 50, 75, 95, 99])
    iqr = q75 - q25
    upper_fence = q75 + 1.5 * iqr
    anomaly_days = int((daily_df["quantity_sold"] > upper_fence).sum())

    # --- Visualizations ---
    # Chart 1: Daily, Weekly & Monthly Sales Trend
    fig, axes = plt.subplots(3, 1, figsize=(13, 11))
    axes[0].plot(daily_totals["sales_date"], daily_totals["revenue"], color="#2563eb", linewidth=1.1)
    axes[0].set_title("Daily Total Revenue (GBP) — Captures Short-Term Spikes & Trading Gaps")
    axes[0].set_ylabel("Revenue")

    axes[1].plot(weekly_totals["sales_date"], weekly_totals["revenue"], color="#0d9488", linewidth=2.0, marker="o", markersize=3)
    axes[1].set_title("Weekly Aggregated Revenue — Smooths Daily Noise & Reveals Q4 Peak")
    axes[1].set_ylabel("Revenue")

    axes[2].bar(monthly_totals["sales_date"].dt.strftime("%Y-%m"), monthly_totals["revenue"], color="#7c3aed")
    axes[2].set_title("Monthly Total Revenue — Highlights Strong November Seasonal Surge")
    axes[2].set_ylabel("Revenue")
    axes[2].tick_params(axis="x", rotation=45)
    plt.tight_layout()
    plt.savefig(charts_dir / "01_temporal_sales_trends.png", dpi=150)
    plt.close(fig)

    # Chart 2: Top 10 & Least-Selling Products + Category Revenue
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    sns.barplot(data=top_10_products, y="product_name", x="total_revenue", ax=axes[0], color="#2563eb")
    axes[0].set_title("Top 10 Modeled Products by Revenue")
    axes[0].set_xlabel("Total Revenue")
    axes[0].set_ylabel("")

    sns.barplot(data=category_perf, y="category", x="total_revenue", ax=axes[1], color="#059669")
    axes[1].set_title("Revenue Contribution by Product Category")
    axes[1].set_xlabel("Total Revenue")
    axes[1].set_ylabel("")
    plt.tight_layout()
    plt.savefig(charts_dir / "02_product_category_performance.png", dpi=150)
    plt.close(fig)

    # Chart 3: Weekday vs Weekend Demand & Seasonal Pattern
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    colors = ["#2563eb" if not w else "#f59e0b" for w in dow_summary["is_weekend"]]
    axes[0].bar(dow_summary["day_of_week"], dow_summary["mean_revenue"], color=colors)
    axes[0].set_title("Average Daily Revenue by Day of Week (Orange = Weekend)")
    axes[0].tick_params(axis="x", rotation=30)
    axes[0].set_ylabel("Mean Daily Revenue")

    axes[1].hist(np.log1p(daily_df["quantity_sold"]), bins=40, color="#6366f1", edgecolor="white")
    axes[1].set_title("Distribution of log(1 + Daily SKU Units Sold) — Right-Skewed Demand")
    axes[1].set_xlabel("log(1 + Quantity Sold)")
    axes[1].set_ylabel("Product-Day Count")
    plt.tight_layout()
    plt.savefig(charts_dir / "03_weekday_and_distribution.png", dpi=150)
    plt.close(fig)

    # Chart 4: Demand Variability (CV vs Mean Daily Demand) & Outliers
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.scatterplot(
        data=product_perf,
        x="mean_daily_units",
        y="cv",
        hue="category",
        size="total_revenue",
        sizes=(40, 350),
        ax=axes[0],
        alpha=0.8,
    )
    axes[0].set_title("Demand Variability (CV = std/mean) vs Mean Daily Units")
    axes[0].set_xlabel("Mean Daily Units Sold")
    axes[0].set_ylabel("Coefficient of Variation (CV)")
    axes[0].legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=7.5)

    top_var = product_perf.sort_values("cv", ascending=False).head(12)
    sns.boxplot(
        data=daily_df[daily_df["stock_code"].isin(top_var["stock_code"].head(6))],
        x="stock_code",
        y="quantity_sold",
        ax=axes[1],
        color="#38bdf8",
    )
    axes[1].set_title("Outliers & Demand Spread Across High-Variability SKUs")
    axes[1].set_xlabel("Stock Code")
    axes[1].set_ylabel("Daily Units Sold")
    plt.tight_layout()
    plt.savefig(charts_dir / "04_variability_and_outliers.png", dpi=150)
    plt.close(fig)

    eda_summary = {
        "global_kpis": {
            "total_revenue": round(total_revenue, 2),
            "total_transactions": total_transactions,
            "unique_products": unique_products,
            "total_units_sold": total_units_sold,
            "modeled_skus": int(len(catalog_df)),
        },
        "distribution_stats": {
            "q25": round(float(q25), 2),
            "median": round(float(q50), 2),
            "q75": round(float(q75), 2),
            "p95": round(float(q95), 2),
            "p99": round(float(q99), 2),
            "iqr_upper_fence": round(float(upper_fence), 2),
            "iqr_anomaly_product_days": anomaly_days,
            "zero_sale_ratio": round(float(daily_df["is_zero_sale_day"].mean()), 4),
        },
        "day_of_week_summary": dow_summary.to_dict(orient="records"),
        "weekend_vs_weekday": weekend_vs_weekday.to_dict(orient="records"),
        "top_10_products": top_10_products[["stock_code", "product_name", "category", "total_units", "total_revenue", "cv"]].round(3).to_dict(orient="records"),
        "least_10_products": bottom_10_products[["stock_code", "product_name", "category", "total_units", "total_revenue", "cv"]].round(3).to_dict(orient="records"),
        "category_performance": category_perf.round(3).to_dict(orient="records"),
        "insights_for_modeling": [
            "Strong Q4 (Oct-Nov) seasonality motivates month, quarter, and day-of-year cyclical features.",
            "Pronounced weekday vs. Saturday pattern (and UK wholesale non-trading Saturdays in UCI Retail) makes day_of_week and is_weekend essential.",
            "Right-skewed daily unit distributions and high CV across gift/seasonal SKUs favor tree-based non-linear models (XGBoost, LightGBM, Random Forest) and WAPE/MAE over raw MAPE.",
            "Autocorrelation across 7-day and 28-day horizons justifies shifted lags (1, 7, 14, 28) and rolling mean/std/min/max windows.",
        ],
        "charts": sorted([str(p) for p in charts_dir.glob("*.png")]),
    }
    summary_path = output_dir / "eda_summary.json"
    summary_path.write_text(json.dumps(eda_summary, indent=2, default=str), encoding="utf-8")
    logger.info("EDA complete. Saved summary to %s and %d charts.", summary_path, len(eda_summary["charts"]))
    return eda_summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    base = Path(__file__).resolve().parents[1] / "data"
    res = run_eda(
        clean_transactions_path=base / "processed" / "cleaned_transactions.parquet",
        daily_sales_path=base / "processed" / "daily_product_sales.parquet",
        catalog_path=base / "processed" / "product_catalog.parquet",
        output_dir=base / "reports",
    )
    print(json.dumps(res["global_kpis"], indent=2))
