"""End-to-end data engineering pipeline runner."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

from ml.preprocessing.clean import clean_transactions
from ml.preprocessing.enrich import enrich_with_business_attributes
from ml.preprocessing.ingest import ingest_data
from ml.preprocessing.transform import build_daily_product_series

logger = logging.getLogger(__name__)


def run_data_pipeline(
    raw_dir: Path,
    processed_dir: Path,
    top_n_products: int = 60,
    min_active_days: int = 90,
    custom_raw_file: Optional[Path] = None,
) -> dict:
    """Execute ingestion, cleaning, transformation, and business enrichment."""
    processed_dir.mkdir(parents=True, exist_ok=True)

    raw_df = ingest_data(raw_dir=raw_dir, custom_file=custom_raw_file)
    clean_df, cancellations_df, cleaning_report = clean_transactions(raw_df)
    daily_panel, sku_summary = build_daily_product_series(
        clean_df,
        top_n_products=top_n_products,
        min_active_days=min_active_days,
    )
    enriched_daily_df, catalog_df = enrich_with_business_attributes(daily_panel)

    # Persist artifacts as Parquet + JSON audit reports
    clean_path = processed_dir / "cleaned_transactions.parquet"
    daily_path = processed_dir / "daily_product_sales.parquet"
    catalog_path = processed_dir / "product_catalog.parquet"
    report_path = processed_dir / "cleaning_report.json"

    clean_df.to_parquet(clean_path, index=False)
    enriched_daily_df.to_parquet(daily_path, index=False)
    catalog_df.to_parquet(catalog_path, index=False)

    summary = {
        "cleaning_report": cleaning_report.to_dict(),
        "cancellations_count": int(len(cancellations_df)),
        "selected_sku_count": int(len(catalog_df)),
        "daily_panel_rows": int(len(enriched_daily_df)),
        "date_range": {
            "start": str(enriched_daily_df["sales_date"].min().date()),
            "end": str(enriched_daily_df["sales_date"].max().date()),
        },
        "artifacts": {
            "cleaned_transactions": str(clean_path),
            "daily_product_sales": str(daily_path),
            "product_catalog": str(catalog_path),
        },
    }
    report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Saved processed datasets and cleaning report to %s", processed_dir)
    return summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    base = Path(__file__).resolve().parents[1] / "data"
    result = run_data_pipeline(raw_dir=base / "raw", processed_dir=base / "processed")
    print(json.dumps(result, indent=2))
