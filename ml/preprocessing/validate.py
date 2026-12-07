"""Reusable Pandera data quality validation schemas for raw, cleaned, and daily aggregated datasets."""

from __future__ import annotations

import logging
import pandas as pd
import pandera as pa
from pandera import Check, Column, DataFrameSchema

logger = logging.getLogger(__name__)


RawTransactionSchema = DataFrameSchema(
    columns={
        "InvoiceNo": Column(str, nullable=False, coerce=True),
        "StockCode": Column(str, nullable=False, coerce=True),
        "Description": Column(str, nullable=True, coerce=True),
        "Quantity": Column(float, nullable=False, coerce=True),
        "InvoiceDate": Column("datetime64[ns]", nullable=False, coerce=True),
        "UnitPrice": Column(float, nullable=False, coerce=True),
        "CustomerID": Column(float, nullable=True, coerce=True),
        "Country": Column(str, nullable=False, coerce=True),
    },
    strict=False,
    coerce=True,
    name="RawTransactionSchema",
)


CleanedTransactionSchema = DataFrameSchema(
    columns={
        "invoice_no": Column(str, nullable=False, checks=Check.str_length(min_value=1)),
        "stock_code": Column(str, nullable=False, checks=Check.str_length(min_value=1)),
        "description": Column(str, nullable=False, checks=Check.str_length(min_value=1)),
        "quantity": Column(int, nullable=False, checks=[Check.gt(0), Check.le(5000)]),
        "invoice_date": Column("datetime64[ns]", nullable=False),
        "sales_date": Column("datetime64[ns]", nullable=False),
        "unit_price": Column(float, nullable=False, checks=[Check.gt(0.0), Check.le(5000.0)]),
        "revenue": Column(float, nullable=False, checks=Check.gt(0.0)),
        "customer_id": Column(str, nullable=False),
        "country": Column(str, nullable=False),
    },
    strict=False,
    coerce=True,
    name="CleanedTransactionSchema",
)


DailyProductSalesSchema = DataFrameSchema(
    columns={
        "stock_code": Column(str, nullable=False, checks=Check.str_length(min_value=1)),
        "sales_date": Column("datetime64[ns]", nullable=False),
        "quantity_sold": Column(float, nullable=False, checks=Check.ge(0.0)),
        "revenue": Column(float, nullable=False, checks=Check.ge(0.0)),
        "unit_price": Column(float, nullable=False, checks=Check.gt(0.0)),
        "transaction_count": Column(int, nullable=False, checks=Check.ge(0)),
        "discount_pct": Column(float, nullable=False, checks=Check.in_range(0.0, 0.8)),
        "is_promotion": Column(int, nullable=False, checks=Check.isin([0, 1])),
        "is_zero_sale_day": Column(int, nullable=False, checks=Check.isin([0, 1])),
    },
    unique=["stock_code", "sales_date"],
    strict=False,
    coerce=True,
    name="DailyProductSalesSchema",
)


ProductCatalogSchema = DataFrameSchema(
    columns={
        "stock_code": Column(str, nullable=False, unique=True),
        "product_name": Column(str, nullable=False, checks=Check.str_length(min_value=1)),
        "category": Column(str, nullable=False),
        "unit_price": Column(float, nullable=False, checks=Check.gt(0.0)),
        "unit_cost": Column(float, nullable=False, checks=Check.gt(0.0)),
        "supplier_name": Column(str, nullable=False),
        "lead_time_days": Column(int, nullable=False, checks=Check.in_range(1, 60)),
        "current_stock": Column(int, nullable=False, checks=Check.ge(0)),
        "incoming_stock": Column(int, nullable=False, checks=Check.ge(0)),
        "is_simulated_inventory": Column(bool, nullable=False),
    },
    strict=False,
    coerce=True,
    name="ProductCatalogSchema",
)


def validate_dataframe(df: pd.DataFrame, schema: DataFrameSchema) -> pd.DataFrame:
    """Validate a DataFrame against a Pandera schema and log summary diagnostics."""
    if df.empty:
        raise ValueError(f"Validation failed for {schema.name}: DataFrame is empty.")
    try:
        validated = schema.validate(df, lazy=True)
        logger.info("Pandera validation passed for %s (%d rows).", schema.name, len(validated))
        return validated
    except pa.errors.SchemaErrors as exc:
        logger.error(
            "Pandera validation failed for %s with %d failure cases:\n%s",
            schema.name,
            len(exc.failure_cases),
            exc.failure_cases.head(10).to_string(),
        )
        raise
