# Smart E-Commerce Demand Forecasting & Inventory Optimization Platform

An end-to-end, production-grade Machine Learning application built from scratch to forecast daily SKU demand, optimize safety stock and reorder quantities, track ML experiments with MLflow, monitor data/concept drift with Evidently AI, and deploy the full stack via Docker Compose.

![System Architecture](architecture.png)

## 1. Business Problem

E-commerce retailers managing hundreds or thousands of SKUs face dual inventory costs:
- **Overstocking** ties up working capital and increases warehousing/markdown costs.
- **Understocking** causes stockouts, lost revenue, and customer churn.
- Demand varies strongly across seasonality (Q4 holiday surges), weekday/weekend cycles, pricing, and promotions.

This platform turns historical retail transactions into **actionable daily demand forecasts** and **automated replenishment recommendations**.

## 2. Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Data Engineering & Validation** | Python 3.11, Pandas, NumPy, PyArrow, Pandera |
| **Machine Learning & Stats** | Scikit-learn (Ridge, Random Forest), XGBoost, LightGBM, Statsmodels (SARIMA), SciPy |
| **MLOps & Drift Monitoring** | MLflow (Tracking & Model Registry), Evidently AI, Prometheus, Grafana |
| **Backend & Database** | FastAPI, Pydantic v2, SQLAlchemy 2.0, Alembic, PostgreSQL 16 |
| **Frontend** | React 18, TypeScript, Vite, Recharts |
| **Deployment & Testing** | Docker, Docker Compose, Nginx, Pytest, Vitest, GitHub Actions |

## 3. Dataset & Simulated Business Attributes

- **Real Historical Data**: [UCI Online Retail Dataset](https://archive.ics.uci.edu/dataset/352/online+retail) (`InvoiceNo`, `StockCode`, `Description`, `Quantity`, `InvoiceDate`, `UnitPrice`, `CustomerID`, `Country`).
- **Derived & Simulated Attributes** (explicitly tagged `is_simulated=True`):
  - Derived `category` taxonomy from product descriptions.
  - Simulated supplier lead times (`lead_time_days`), promotional flags/discounts (`is_promotion`, `discount_pct`), and current/incoming warehouse inventory (`current_stock`, `incoming_stock`) anchored to recent trailing demand so all 5 operational stock states appear naturally.

## 4. Repository Structure

```text
smart-demand-forecasting/
├── backend/
│   ├── app/
│   │   ├── api/v1/          # REST endpoints (/overview, /products, /forecast, /inventory, /models, /monitoring)
│   │   ├── core/            # Settings, structured logging, Prometheus metrics
│   │   ├── database/        # SQLAlchemy session, idempotent seed.py
│   │   ├── models/          # 10 normalized PostgreSQL ORM models
│   │   ├── schemas/         # Pydantic v2 validation schemas
│   │   ├── services/        # Inference, inventory optimization, MLflow loader, Evidently monitor
│   │   └── main.py          # FastAPI entrypoint
│   ├── tests/               # API + DB integration tests
│   └── Dockerfile
├── frontend/
│   ├── src/
│   │   ├── components/      # Sidebar, KpiCard, StatusBadge
│   │   ├── pages/           # 6 live SaaS dashboard pages
│   │   ├── services/        # Typed Fetch API client
│   │   └── __tests__/       # Vitest + React Testing Library tests
│   ├── nginx.conf
│   └── Dockerfile
├── ml/
│   ├── preprocessing/       # Ingestion, cleaning, dense daily transformation, enrichment, Pandera schemas
│   ├── features/            # Leak-free shifted lags/rolling stats & chronological splitting
│   ├── models/              # Seasonal Naive, Ridge, RF, XGBoost, LightGBM, SARIMA, Ensemble
│   ├── training/            # Hyperparameter tuning, MLflow tracking & model registry
│   ├── evaluation/          # EDA pipeline + MAE/MSE/RMSE/MAPE/WAPE/sMAPE metrics
│   ├── forecasting/         # Multi-horizon recursive inference + empirical intervals
│   ├── inventory/           # Safety Stock, Reorder Point, ROQ, status & business insights
│   ├── monitoring/          # Evidently AI DataDrift + PSI + realized accuracy tracking
│   └── tests/               # Pytest unit tests (anti-leakage, validation, metrics, inventory)
├── database/                # Alembic migrations (`0001_initial_schema.py`)
├── monitoring/              # Prometheus scrape config & Grafana provisioning/dashboards
├── docs/                    # Architecture & Mathematical Foundations documentation
├── docker-compose.yml
├── .env.example
└── architecture.png
```

## 5. Quickstart (Local ML Pipeline)

```bash
# 1. Activate virtual environment & install pinned dependencies
python -m venv .venv
# Windows: .venv\Scripts\activate  | Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

# 2. Run Data Engineering (Download UCI Retail, Clean, Transform, Pandera Validate)
python -m ml.preprocessing.pipeline

# 3. Run Exploratory Data Analysis (15 analyses + 4 charts)
python -m ml.evaluation.eda

# 4. Train, Tune & Compare All 7 Models + Log to MLflow Registry
python -m ml.training.train

# 5. Generate Evidently AI Drift & Accuracy Monitoring Report
python -m ml.services_or_cli  # or via FastAPI /api/v1/monitoring/drift
```

## 6. Docker Compose Production Deployment

```bash
cp .env.example .env
docker compose build
docker compose up -d
docker compose ps
```

Services exposed:
- **React SaaS Dashboard (Nginx)**: `http://localhost:3000`
- **FastAPI Backend & Swagger Docs**: `http://localhost:8000/docs`
- **MLflow Tracking & Model Registry**: `http://localhost:5000`
- **Prometheus**: `http://localhost:9090`
- **Grafana**: `http://localhost:3001` (`admin` / `admin123`)

## 7. Verified Model Benchmark & Screenshots

Chronological evaluation on UCI Online Retail (`train=15,877`, `val=1,680`, `test=1,680`):

| Model | Val MAE | Val RMSE | Val WAPE | Test MAE | Test RMSE | Test WAPE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Seasonal Naïve (`lag_7`) | 35.16 | 68.83 | 80.08% | 41.79 | 78.09 | 72.37% |
| Linear Regression (Ridge) | 33.61 | 59.83 | 76.53% | 38.49 | 68.55 | 66.65% |
| SARIMA `(1,0,1)(1,0,1,7)` | 35.81 | 68.24 | 81.54% | 37.87 | 73.19 | 65.58% |
| XGBoost | 30.88 | 58.90 | 70.32% | 35.69 | 72.92 | 61.81% |
| LightGBM | 30.91 | 58.65 | 70.39% | 35.18 | 72.02 | 60.93% |
| Random Forest (Champion) | 30.65 | 57.28 | 69.80% | 34.38 | 65.48 | 59.54% |
| Weighted Ensemble | 30.65 | 57.28 | 69.80% | 34.38 | 65.48 | 59.54% |

### Live Application Screenshots

- [Executive Overview](docs/screenshots/01_overview.png)
- [Sales Analytics](docs/screenshots/02_sales_analytics.png)
- [Demand Forecasting Studio](docs/screenshots/03_demand_forecasting.png)
- [Inventory Optimization](docs/screenshots/04_inventory_management.png)
- [Model Performance & MLflow](docs/screenshots/05_model_performance.png)
- [Monitoring & Data Drift](docs/screenshots/06_monitoring_drift.png)
- [FastAPI Swagger Docs](docs/screenshots/07_swagger_docs.png)
- [MLflow Experiment UI](docs/screenshots/08_mlflow_ui.png)

## 8. Running Tests

See [docs/test_report.md](docs/test_report.md) for the complete verification report.

```bash
# Backend & ML Unit + Integration Tests (12 passed)
pytest ml/tests backend/tests -v

# Frontend Unit & Component Tests (1 passed) + TypeScript Build
cd frontend && npm test && npm run build

# End-to-End Browser Verification against live Docker stack
python backend/tests/e2e_verify.py
```

## 9. Known Limitations & Production Roadmap

- UCI Online Retail spans ~12 months (Dec 2010–Dec 2011) of UK giftware B2B/B2C transactions; warehouse stock and supplier lead times are simulated.
- Multi-horizon recursive forecasting accumulates uncertainty over longer horizons (14–45 days); direct multi-horizon models or quantile regression would tighten wider intervals.
- See `docs/mathematical_foundations.md` and `docs/architecture.md` for deeper technical details.
