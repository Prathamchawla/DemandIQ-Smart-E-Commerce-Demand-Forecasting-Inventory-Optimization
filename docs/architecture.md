# System Architecture — Smart E-Commerce Demand Forecasting & Inventory Optimization Platform

## 1. High-Level Overview

The platform is an end-to-end, containerized ML product structured into six decoupled layers:

1. **Data Engineering & Validation Layer (`ml/preprocessing`, `ml/features`)**
   - Ingests raw transactional records (UCI Online Retail II / Online Retail dataset) and enriches product catalog metadata with inventory stock levels, supplier lead times, and promotional schedules (explicitly tagged as real vs. simulated attributes).
   - Cleans cancellations (`InvoiceNo` starting with `C`), invalid quantities/prices, missing product descriptions, and extreme statistical outliers.
   - Aggregates transactions into a dense daily product-date time series, distinguishing true zero-sales days from pre-launch/inactive windows.
   - Validates schemas and distributions using **Pandera** before feature engineering.

2. **Machine Learning & Forecasting Layer (`ml/models`, `ml/training`, `ml/evaluation`, `ml/forecasting`)**
   - Engineers strictly leak-free chronological features: calendar indicators, shifted lags (`lag_1`, `lag_7`, `lag_14`, `lag_28`), shifted rolling statistics (`7d`, `14d`, `28d` mean/std/min/max), and business/inventory attributes.
   - Trains and benchmarks six forecasting approaches against a Seasonal Naïve (`lag_7`) baseline using chronological train / validation / test splits:
     - Linear Regression (Ridge-regularized / OLS baseline)
     - Random Forest Regressor (Bagging)
     - XGBoost Regressor (Gradient Boosting with 2nd-order Hessian)
     - LightGBM Regressor (Histogram + Leaf-wise GBDT)
     - SARIMA (`statsmodels` seasonal ARIMA for top-volume series)
     - Validation-Weighted Ensemble (convex weights optimized strictly on the validation set)
   - Evaluates with MAE, MSE, RMSE, WAPE, sMAPE, and safe MAPE (excluding zero-actual denominators).

3. **Inventory Optimization Engine (`ml/inventory`)**
   - Converts probabilistic/point demand forecasts and historical demand variability into operational replenishment decisions:
     - Safety Stock: $SS = Z \cdot \sigma_d \cdot \sqrt{L}$
     - Reorder Point: $ROP = \bar{d}_{forecast} \cdot L + SS$
     - Recommended Order Quantity: $ROQ = \max(0, \text{Target Stock} - I_{current} - I_{incoming})$
   - Classifies every SKU into `Out of Stock`, `Critical Stock`, `Low Stock`, `Healthy Stock`, or `Overstocked` and generates actionable business insights.

4. **MLOps & Monitoring Layer (`ml/monitoring`, MLflow, Prometheus, Grafana)**
   - **MLflow** tracks experiments, parameters, validation/test metrics, feature schemas, and model artifacts, registering the winning model in the MLflow Model Registry.
   - **Evidently AI** computes data drift, target/prediction drift, and data quality reports comparing reference training windows against incoming production windows.
   - **Prometheus & Grafana** collect API latency, request throughput, forecast volume, and model error metrics.

5. **Backend API & Relational Database (`backend/`, `database/`)**
   - **FastAPI** exposes versioned REST endpoints (`/api/v1/*`) with Pydantic v2 validation, SQLAlchemy 2.0 dependency injection, structured logging, and Prometheus `/metrics`.
   - **PostgreSQL** (managed via **Alembic** migrations) stores `categories`, `suppliers`, `products`, `sales_transactions`, `daily_product_sales`, `inventory`, `model_versions`, `forecasts`, `prediction_history`, and `reorder_recommendations`.

6. **SaaS Analytics Frontend (`frontend/`)**
   - **React + TypeScript + Vite + Recharts** single-page dashboard served by Nginx in production, featuring six live API-backed pages:
     1. Overview
     2. Sales Analytics
     3. Demand Forecasting
     4. Inventory Management
     5. Model Performance
     6. Monitoring

## 2. Data & Control Flow

```text
[UCI Online Retail + Supplier/Inventory Feed]
        │
        ▼
[Ingestion & Cleaning] ──► [Pandera Validation] ──► [Daily Product-Date Series]
                                                            │
                                                            ▼
[PostgreSQL Database] ◄──── [Seed / ETL Loader] ──── [Feature Engineering (Leak-Free)]
        │                                                   │
        │                                                   ▼
        │                                       [Chronological Split: Train / Val / Test]
        │                                                   │
        │                                                   ▼
        │                                       [Model Training & Tuning] ──► [MLflow Registry]
        │                                                   │                        │
        ▼                                                   ▼                        │
[FastAPI Backend] ◄───────────────────────────── [Model Loader & Inference Service] ◄┘
   │        │
   │        ├──► [Inventory Optimization Engine] ──► [Reorder Recommendations]
   │        └──► [Evidently Drift & Prometheus Metrics] ──► [Grafana]
   ▼
[React + TypeScript Dashboard (Nginx)]
```
