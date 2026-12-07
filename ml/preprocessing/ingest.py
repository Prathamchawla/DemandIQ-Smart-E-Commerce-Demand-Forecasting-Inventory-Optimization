"""Data ingestion module for the UCI Online Retail dataset."""

from __future__ import annotations

import logging
import urllib.request
import zipfile
from pathlib import Path
from typing import Optional

import pandas as pd

from ml.preprocessing.validate import RawTransactionSchema, validate_dataframe

logger = logging.getLogger(__name__)

UCI_ONLINE_RETAIL_ZIP_URL = "https://archive.ics.uci.edu/static/public/352/online+retail.zip"
REQUIRED_RAW_COLUMNS = {
    "InvoiceNo",
    "StockCode",
    "Description",
    "Quantity",
    "InvoiceDate",
    "UnitPrice",
    "CustomerID",
    "Country",
}


def download_uci_online_retail(raw_dir: Path, force: bool = False) -> Path:
    """Download and extract the UCI Online Retail dataset into raw_dir.

    Returns the path to the extracted CSV/XLSX file.
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    csv_path = raw_dir / "online_retail.csv"
    xlsx_path = raw_dir / "Online Retail.xlsx"
    zip_path = raw_dir / "online_retail.zip"

    if csv_path.exists() and not force:
        logger.info("Using cached raw CSV at %s", csv_path)
        return csv_path
    if xlsx_path.exists() and not force:
        logger.info("Converting cached Excel dataset %s to CSV...", xlsx_path)
        df = pd.read_excel(xlsx_path, engine="openpyxl")
        df.to_csv(csv_path, index=False)
        return csv_path

    logger.info("Downloading UCI Online Retail dataset from %s...", UCI_ONLINE_RETAIL_ZIP_URL)
    req = urllib.request.Request(
        UCI_ONLINE_RETAIL_ZIP_URL,
        headers={"User-Agent": "Mozilla/5.0 (SmartDemandForecasting/1.0)"},
    )
    with urllib.request.urlopen(req, timeout=120) as response, open(zip_path, "wb") as out_file:
        out_file.write(response.read())

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(raw_dir)
        extracted_names = zf.namelist()
    logger.info("Extracted files: %s", extracted_names)

    # Locate the extracted Excel or CSV file
    candidate_xlsx = list(raw_dir.glob("*.xlsx"))
    candidate_csv = [p for p in raw_dir.glob("*.csv") if p.name != "online_retail.csv"]

    if candidate_xlsx:
        df = pd.read_excel(candidate_xlsx[0], engine="openpyxl")
        df.to_csv(csv_path, index=False)
        logger.info("Saved standardized raw CSV to %s (%d rows).", csv_path, len(df))
        return csv_path
    if candidate_csv:
        candidate_csv[0].rename(csv_path)
        return csv_path

    raise FileNotFoundError(f"No CSV or XLSX file found after extracting {zip_path}.")


def load_raw_transactions(file_path: Path) -> pd.DataFrame:
    """Load raw transactional records from CSV or Excel with structural validation."""
    if not file_path.exists():
        raise FileNotFoundError(f"Raw dataset not found at: {file_path}")

    suffix = file_path.suffix.lower()
    if suffix == ".csv":
        df = pd.read_csv(file_path, dtype={"InvoiceNo": str, "StockCode": str}, low_memory=False)
    elif suffix in {".xlsx", ".xls"}:
        df = pd.read_excel(file_path, dtype={"InvoiceNo": str, "StockCode": str}, engine="openpyxl")
    else:
        raise ValueError(f"Unsupported file format '{suffix}'. Expected .csv or .xlsx.")

    if df.empty:
        raise ValueError(f"Loaded raw dataset at {file_path} is empty.")

    missing_cols = REQUIRED_RAW_COLUMNS - set(df.columns)
    if missing_cols:
        raise ValueError(f"Raw dataset is missing required columns: {sorted(missing_cols)}")

    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    bad_dates = int(df["InvoiceDate"].isna().sum())
    if bad_dates > 0:
        logger.warning("Dropping %d malformed records with unparseable InvoiceDate.", bad_dates)
        df = df.dropna(subset=["InvoiceDate"]).copy()

    validated = validate_dataframe(df, RawTransactionSchema)
    logger.info("Loaded and validated %d raw transactions from %s.", len(validated), file_path)
    return validated


def ingest_data(raw_dir: Path, custom_file: Optional[Path] = None, force_download: bool = False) -> pd.DataFrame:
    """Entry point for data ingestion: downloads if needed and returns validated raw DataFrame."""
    target_path = custom_file if custom_file is not None else download_uci_online_retail(raw_dir, force=force_download)
    return load_raw_transactions(target_path)
