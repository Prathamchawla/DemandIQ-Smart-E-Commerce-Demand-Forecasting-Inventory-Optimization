"""End-to-end Playwright browser verification and screenshot capture against live Docker services."""

from __future__ import annotations

import json
from pathlib import Path
from playwright.sync_api import sync_playwright

CHROME_PATH = r"C:\Program Files\Google\Chrome\Application\chrome.exe"


def run_e2e(base_url: str = "http://localhost:3000", out_dir: Path | None = None) -> dict:
    screenshots_dir = out_dir or (Path(__file__).resolve().parents[2] / "docs" / "screenshots")
    screenshots_dir.mkdir(parents=True, exist_ok=True)

    console_errors = []
    page_errors = []
    http_errors = []

    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=CHROME_PATH, headless=True)
        context = browser.new_context(viewport={"width": 1600, "height": 960})
        page = context.new_page()

        page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
        page.on("pageerror", lambda err: page_errors.append(str(err)))
        page.on("response", lambda res: http_errors.append(f"{res.status} {res.url}") if res.status >= 400 else None)

        # 1. Overview
        page.goto(base_url, wait_until="networkidle", timeout=30000)
        page.get_by_text("Executive Overview").wait_for(timeout=15000)
        page.get_by_text("PostgreSQL Connected").wait_for(timeout=10000)
        page.wait_for_timeout(800)
        page.screenshot(path=str(screenshots_dir / "01_overview.png"), full_page=True)

        # 2. Sales Analytics
        page.get_by_role("button", name="Sales Analytics").click()
        page.get_by_text("Historical Sales Analytics").wait_for(timeout=15000)
        page.get_by_text("Category Revenue Breakdown").wait_for(timeout=15000)
        page.wait_for_timeout(1000)
        page.screenshot(path=str(screenshots_dir / "02_sales_analytics.png"), full_page=True)

        # 3. Demand Forecasting
        page.get_by_role("button", name="Demand Forecasting").click()
        page.get_by_text("Demand Forecasting Studio").wait_for(timeout=15000)
        page.get_by_text("Daily Forecast Schedule").wait_for(timeout=15000)
        page.locator("#horizon-select").select_option("30")
        page.get_by_role("button", name="Generate Forecast").click()
        page.get_by_text("Total 30d Demand").wait_for(timeout=15000)
        page.wait_for_timeout(800)
        page.screenshot(path=str(screenshots_dir / "03_demand_forecasting.png"), full_page=True)

        # 4. Inventory Management
        page.get_by_role("button", name="Inventory Management").click()
        page.get_by_text("Inventory Optimization & Replenishment").wait_for(timeout=15000)
        page.locator("#service-z").select_option("2.33")
        page.wait_for_timeout(800)
        page.screenshot(path=str(screenshots_dir / "04_inventory_management.png"), full_page=True)

        # 5. Model Performance
        page.get_by_role("button", name="Model Performance").click()
        page.get_by_text("Model Performance & MLflow Registry").wait_for(timeout=15000)
        page.get_by_text("weighted_ensemble").first.wait_for(timeout=15000)
        page.wait_for_timeout(800)
        page.screenshot(path=str(screenshots_dir / "05_model_performance.png"), full_page=True)

        # 6. Monitoring & Drift
        page.get_by_role("button", name="Monitoring & Drift").click()
        page.get_by_text("Model Monitoring & Data Drift").wait_for(timeout=15000)
        page.get_by_text("Historical Forecasts vs. Actual Outcomes").wait_for(timeout=15000)
        page.wait_for_timeout(800)
        page.screenshot(path=str(screenshots_dir / "06_monitoring_drift.png"), full_page=True)

        # 7. FastAPI Swagger Docs
        page.goto("http://localhost:8000/docs", wait_until="networkidle", timeout=30000)
        page.get_by_text("Smart E-Commerce Demand Forecasting").first.wait_for(timeout=15000)
        page.wait_for_timeout(800)
        page.screenshot(path=str(screenshots_dir / "07_swagger_docs.png"), full_page=False)

        # 8. MLflow Tracking UI (open ecommerce-demand-forecasting experiment directly)
        page.goto("http://localhost:5000/#/experiments/1", wait_until="networkidle", timeout=30000)
        page.wait_for_timeout(1500)
        page.screenshot(path=str(screenshots_dir / "08_mlflow_ui.png"), full_page=False)

        browser.close()

    result = {
        "status": "passed" if not (page_errors or http_errors) else "failed",
        "console_errors": console_errors,
        "page_errors": page_errors,
        "http_errors": http_errors,
        "screenshots": sorted([p.name for p in screenshots_dir.glob("*.png")]),
    }
    if result["status"] != "passed":
        raise AssertionError(f"E2E verification failed: {json.dumps(result, indent=2)}")
    return result


if __name__ == "__main__":
    summary = run_e2e()
    print(json.dumps(summary, indent=2))
