"""Data cleaning pipeline for e-commerce retail transactions."""

from __future__ import annotations

import logging
from dataclasses import dataclass, asdict
from typing import Tuple

import numpy as np
import pandas as pd

from ml.preprocessing.validate import CleanedTransactionSchema, validate_dataframe

logger = logging.getLogger(__name__)

# Non-merchandise stock codes present in UCI Online Retail (postage, fees, samples, manual adjustments)
NON_PRODUCT_STOCK_CODES = {
    "POST",
    "D",
    "M",
    "DOT",
    "CRUK",
    "BANK CHARGES",
    "AMAZONFEE",
    "S",
    "ADJUST",
    "ADJUST2",
    "B",
    "C2",
    "PADS",
}


@dataclass
class CleaningReport:
    """Audit summary of records removed, separated, or winsorized during cleaning."""

    raw_rows: int
    exact_duplicates_removed: int
    missing_core_fields_removed: int
    cancellation_rows_separated: int
    non_positive_qty_or_price_removed: int
    non_product_codes_removed: int
    quantity_outliers_winsorized: int
    unit_price_outliers_removed: int
    clean_rows: int

    def to_dict(self) -> dict:
        return asdict(self)


def clean_transactions(
    raw_df: pd.DataFrame,
    max_quantity_quantile: float = 0.995,
    max_unit_price_cap: float = 500.0,
) -> Tuple[pd.DataFrame, pd.DataFrame, CleaningReport]:
    """Clean raw UCI Online Retail transactions and return (clean_df, cancellations_df, report).

    Key cleaning rules:
    1. Remove exact duplicate line items.
    2. Separate credit-note cancellations (InvoiceNo starting with 'C') into cancellations_df.
    3. Remove records missing StockCode/Description/InvoiceDate or with non-positive Quantity/UnitPrice.
    4. Filter non-merchandise accounting codes (POST, DOT, BANK CHARGES, etc.).
    5. Cap extreme B2B wholesale quantity spikes at the 99.5th percentile (winsorization) so
       single-day bulk anomalies do not distort everyday retail demand models.
    6. Fill missing CustomerID with 'GUEST' instead of dropping valid anonymous retail sales.
    """
    if raw_df.empty:
        raise ValueError("Cannot clean an empty transaction DataFrame.")

    df = raw_df.copy()
    raw_rows = len(df)

    # Standardize string columns
    df["InvoiceNo"] = df["InvoiceNo"].astype(str).str.strip()
    df["StockCode"] = df["StockCode"].astype(str).str.strip().str.upper()
    df["Description"] = df["Description"].astype(str).str.strip()
    df["Description"] = df["Description"].replace({"nan": np.nan, "None": np.nan, "": np.nan})
    df["Country"] = df["Country"].fillna("Unknown").astype(str).str.strip()

    # 1. Remove exact duplicate rows
    before_dedupe = len(df)
    df = df.drop_duplicates().copy()
    exact_duplicates_removed = before_dedupe - len(df)

    # 2. Remove rows missing essential identifiers/descriptions
    before_missing = len(df)
    df = df.dropna(subset=["InvoiceNo", "StockCode", "Description", "InvoiceDate", "Quantity", "UnitPrice"]).copy()
    missing_core_fields_removed = before_missing - len(df)

    # 3. Separate cancellations (InvoiceNo starting with 'C') for auditability
    is_cancellation = df["InvoiceNo"].str.upper().str.startswith("C")
    cancellations_df = df[is_cancellation].copy()
    cancellation_rows_separated = len(cancellations_df)
    df = df[~is_cancellation].copy()

    # 4. Remove non-positive quantity or unit price
    before_pos = len(df)
    df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)].copy()
    non_positive_qty_or_price_removed = before_pos - len(df)

    # 5. Remove non-product accounting/postage codes
    before_non_prod = len(df)
    df = df[~df["StockCode"].isin(NON_PRODUCT_STOCK_CODES)].copy()
    # Also filter non-merchandise descriptions like 'manual', 'discount', 'lost', '?'
    invalid_desc_mask = df["Description"].str.lower().isin({"?", "??", "check", "damaged", "found", "lost", "manual", "discount"})
    df = df[~invalid_desc_mask].copy()
    non_product_codes_removed = before_non_prod - len(df)

    # 6. Remove extreme unit price accounting errors (e.g., > 500 GBP in giftware retail)
    before_price = len(df)
    df = df[df["UnitPrice"] <= max_unit_price_cap].copy()
    unit_price_outliers_removed = before_price - len(df)

    # 7. Winsorize extreme bulk quantity outliers at upper quantile
    qty_upper = float(df["Quantity"].quantile(max_quantity_quantile))
    qty_upper = max(qty_upper, 50.0)
    outlier_mask = df["Quantity"] > qty_upper
    quantity_outliers_winsorized = int(outlier_mask.sum())
    df.loc[outlier_mask, "Quantity"] = round(qty_upper)

    # 8. Impute guest CustomerID and normalize schema
    df["customer_id"] = df["CustomerID"].apply(
        lambda x: "GUEST" if pd.isna(x) else str(int(float(x)))
    )
    df["quantity"] = df["Quantity"].round().astype(int)
    df["unit_price"] = df["UnitPrice"].astype(float).round(4)
    df["revenue"] = (df["quantity"] * df["unit_price"]).round(2)
    df["invoice_no"] = df["InvoiceNo"]
    df["stock_code"] = df["StockCode"]
    df["description"] = df["Description"].str.replace(r"\s+", " ", regex=True).str.strip()
    df["invoice_date"] = pd.to_datetime(df["InvoiceDate"])
    df["sales_date"] = df["invoice_date"].dt.normalize()
    df["country"] = df["Country"]

    clean_cols = [
        "invoice_no",
        "stock_code",
        "description",
        "quantity",
        "invoice_date",
        "sales_date",
        "unit_price",
        "revenue",
        "customer_id",
        "country",
    ]
    clean_df = df[clean_cols].sort_values(["invoice_date", "stock_code"]).reset_index(drop=True)
    clean_df = validate_dataframe(clean_df, CleanedTransactionSchema)

    report = CleaningReport(
        raw_rows=raw_rows,
        exact_duplicates_removed=exact_duplicates_removed,
        missing_core_fields_removed=missing_core_fields_removed,
        cancellation_rows_separated=cancellation_rows_separated,
        non_positive_qty_or_price_removed=non_positive_qty_or_price_removed,
        non_product_codes_removed=non_product_codes_removed,
        quantity_outliers_winsorized=quantity_outliers_winsorized,
        unit_price_outliers_removed=unit_price_outliers_removed,
        clean_rows=len(clean_df),
    )
    logger.info("Cleaning complete: %s", report.to_dict())
    return clean_df, cancellations_df, report
