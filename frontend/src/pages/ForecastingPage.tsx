import React, { useEffect, useMemo, useState } from "react";
import {
  Area,
  CartesianGrid,
  ComposedChart,
  Line,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { KpiCard } from "../components/KpiCard";
import { apiClient } from "../services/api";
import type { ForecastResponse, Product, ProductSalesResponse } from "../types/api";

export const ForecastingPage: React.FC = () => {
  const [products, setProducts] = useState<Product[]>([]);
  const [selectedSku, setSelectedSku] = useState<string>("");
  const [horizon, setHorizon] = useState<number>(14);
  const [modelName, setModelName] = useState<string>("");
  const [discountPct, setDiscountPct] = useState<number>(0);
  const [isPromo, setIsPromo] = useState<boolean>(false);

  const [history, setHistory] = useState<ProductSalesResponse | null>(null);
  const [forecast, setForecast] = useState<ForecastResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    apiClient
      .getProducts()
      .then((prods) => {
        setProducts(prods);
        if (prods.length > 0) setSelectedSku(prods[0].stock_code);
      })
      .catch((err: Error) => setError(err.message));
  }, []);

  const runForecast = async (sku: string) => {
    if (!sku) return;
    setLoading(true);
    setError(null);
    try {
      const [histRes, fcRes] = await Promise.all([
        apiClient.getProductSales(sku, 45),
        apiClient.generateForecast({
          stock_code: sku,
          horizon_days: horizon,
          model_name: modelName || undefined,
          discount_pct: discountPct,
          is_promotion: isPromo,
        }),
      ]);
      setHistory(histRes);
      setForecast(fcRes);
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    if (selectedSku) runForecast(selectedSku);
  }, [selectedSku]);

  const combinedSeries = useMemo(() => {
    const rows: Array<{
      date: string;
      actual?: number;
      predicted?: number;
      interval?: [number, number];
    }> = [];
    if (history?.history) {
      for (const h of history.history) {
        rows.push({ date: h.sales_date, actual: h.quantity_sold });
      }
    }
    if (forecast?.points) {
      for (const p of forecast.points) {
        rows.push({
          date: p.forecast_date,
          predicted: p.predicted_demand,
          interval: [p.lower_bound, p.upper_bound],
        });
      }
    }
    return rows;
  }, [history, forecast]);

  return (
    <div>
      <div className="page-header">
        <div>
          <h1>Demand Forecasting Studio</h1>
          <p>Run recursive multi-horizon SKU forecasts with empirical prediction intervals and promo simulation.</p>
        </div>
      </div>

      <div className="controls-bar">
        <div className="control-group" style={{ minWidth: 260 }}>
          <label htmlFor="sku-select">Product SKU</label>
          <select
            id="sku-select"
            className="control-select"
            value={selectedSku}
            onChange={(e) => setSelectedSku(e.target.value)}
          >
            {products.map((p) => (
              <option key={p.stock_code} value={p.stock_code}>
                {p.stock_code} — {p.product_name}
              </option>
            ))}
          </select>
        </div>

        <div className="control-group">
          <label htmlFor="horizon-select">Forecast Horizon</label>
          <select
            id="horizon-select"
            className="control-select"
            value={horizon}
            onChange={(e) => setHorizon(Number(e.target.value))}
          >
            <option value={7}>7 Days</option>
            <option value={14}>14 Days</option>
            <option value={30}>30 Days</option>
            <option value={45}>45 Days</option>
          </select>
        </div>

        <div className="control-group">
          <label htmlFor="model-select">Forecasting Model</label>
          <select
            id="model-select"
            className="control-select"
            value={modelName}
            onChange={(e) => setModelName(e.target.value)}
          >
            <option value="">Champion (Auto)</option>
            <option value="xgboost">XGBoost</option>
            <option value="lightgbm">LightGBM</option>
            <option value="random_forest">Random Forest</option>
            <option value="linear_regression">Linear Regression (Ridge)</option>
          </select>
        </div>

        <div className="control-group">
          <label htmlFor="discount-input">Promo Discount (%)</label>
          <input
            id="discount-input"
            type="number"
            min={0}
            max={50}
            className="control-input"
            style={{ width: 110 }}
            value={Math.round(discountPct * 100)}
            onChange={(e) => setDiscountPct(Math.min(0.5, Math.max(0, Number(e.target.value) / 100)))}
          />
        </div>

        <div className="control-group">
          <label htmlFor="promo-toggle">Promotion Active</label>
          <select
            id="promo-toggle"
            className="control-select"
            value={isPromo ? "yes" : "no"}
            onChange={(e) => setIsPromo(e.target.value === "yes")}
          >
            <option value="no">No</option>
            <option value="yes">Yes</option>
          </select>
        </div>

        <button
          type="button"
          className="btn-primary"
          onClick={() => runForecast(selectedSku)}
          disabled={loading || !selectedSku}
        >
          {loading ? "Forecasting..." : "Generate Forecast"}
        </button>
      </div>

      {error && <div className="error-banner">{error}</div>}

      {forecast && (
        <>
          <div className="kpi-grid">
            <KpiCard label="Active Model" value={`${forecast.model_name} (${forecast.model_version})`} accentColor="#38bdf8" />
            <KpiCard label={`Total ${forecast.horizon_days}d Demand`} value={`${forecast.total_forecasted_demand} units`} />
            <KpiCard label="Avg Daily Forecast" value={`${forecast.avg_daily_forecast} units/day`} accentColor="#818cf8" />
            <KpiCard
              label="Current Stock on Hand"
              value={`${history?.product.current_stock ?? 0} units`}
              subtitle={`Lead time: ${history?.product.lead_time_days ?? 7} days`}
            />
          </div>

          <div className="card">
            <h3 className="card-title">
              Historical vs. Predicted Demand — {forecast.product_name} ({forecast.stock_code})
            </h3>
            <p className="card-subtitle">
              Shaded band shows horizon-adjusted 80% empirical prediction interval derived from validation residuals
            </p>
            <div style={{ width: "100%", height: 340 }}>
              <ResponsiveContainer>
                <ComposedChart data={combinedSeries}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1f2937" />
                  <XAxis dataKey="date" stroke="#64748b" tick={{ fontSize: 11 }} minTickGap={15} />
                  <YAxis stroke="#64748b" tick={{ fontSize: 11 }} />
                  <Tooltip contentStyle={{ background: "#0f172a", border: "1px solid #334155" }} />
                  <Area type="monotone" dataKey="interval" stroke="none" fill="#818cf8" fillOpacity={0.22} />
                  <Line type="monotone" dataKey="actual" stroke="#38bdf8" strokeWidth={2} dot={false} name="Historical Actual" />
                  <Line type="monotone" dataKey="predicted" stroke="#f59e0b" strokeWidth={2.5} dot={{ r: 2 }} name="ML Forecast" />
                </ComposedChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="card">
            <h3 className="card-title">Daily Forecast Schedule</h3>
            <div className="table-wrapper">
              <table>
                <thead>
                  <tr>
                    <th>Forecast Date</th>
                    <th>Predicted Demand</th>
                    <th>Lower Bound (P10)</th>
                    <th>Upper Bound (P90)</th>
                  </tr>
                </thead>
                <tbody>
                  {forecast.points.map((pt) => (
                    <tr key={pt.forecast_date}>
                      <td>{pt.forecast_date}</td>
                      <td><strong>{pt.predicted_demand}</strong></td>
                      <td>{pt.lower_bound}</td>
                      <td>{pt.upper_bound}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </>
      )}
    </div>
  );
};
