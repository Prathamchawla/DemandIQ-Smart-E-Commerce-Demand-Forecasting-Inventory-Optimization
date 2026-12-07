import React, { useEffect, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { apiClient } from "../services/api";
import type { Product, ProductSalesResponse, SalesAnalyticsResponse } from "../types/api";

export const SalesAnalyticsPage: React.FC = () => {
  const [analytics, setAnalytics] = useState<SalesAnalyticsResponse | null>(null);
  const [products, setProducts] = useState<Product[]>([]);
  const [selectedSku, setSelectedSku] = useState<string>("");
  const [skuSales, setSkuSales] = useState<ProductSalesResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    Promise.all([apiClient.getSalesAnalytics(), apiClient.getProducts()])
      .then(([a, prods]) => {
        setAnalytics(a);
        setProducts(prods);
        if (prods.length > 0) setSelectedSku(prods[0].stock_code);
      })
      .catch((err: Error) => setError(err.message));
  }, []);

  useEffect(() => {
    if (!selectedSku) return;
    apiClient
      .getProductSales(selectedSku, 90)
      .then(setSkuSales)
      .catch((err: Error) => setError(err.message));
  }, [selectedSku]);

  if (error) return <div className="error-banner">{error}</div>;
  if (!analytics) return <div className="card">Loading sales analytics...</div>;

  return (
    <div>
      <div className="page-header">
        <div>
          <h1>Historical Sales Analytics</h1>
          <p>Explore daily sales trajectories, category performance, weekday patterns, and SKU-level demand.</p>
        </div>
      </div>

      <div className="card">
        <h3 className="card-title">Daily Portfolio Units Sold</h3>
        <p className="card-subtitle">Full chronological demand trajectory showing seasonal acceleration</p>
        <div style={{ width: "100%", height: 280 }}>
          <ResponsiveContainer>
            <LineChart data={analytics.daily_series}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1f2937" />
              <XAxis dataKey="date" stroke="#64748b" tick={{ fontSize: 11 }} minTickGap={30} />
              <YAxis stroke="#64748b" tick={{ fontSize: 11 }} />
              <Tooltip contentStyle={{ background: "#0f172a", border: "1px solid #334155" }} />
              <Line type="monotone" dataKey="units" stroke="#38bdf8" dot={false} strokeWidth={2} />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </div>

      <div className="panel-grid-2">
        <div className="card">
          <h3 className="card-title">Category Revenue Breakdown</h3>
          <p className="card-subtitle">Total revenue across derived product categories</p>
          <div style={{ width: "100%", height: 280 }}>
            <ResponsiveContainer>
              <BarChart data={analytics.by_category} layout="vertical">
                <CartesianGrid strokeDasharray="3 3" stroke="#1f2937" />
                <XAxis type="number" stroke="#64748b" tick={{ fontSize: 11 }} />
                <YAxis dataKey="category" type="category" width={145} stroke="#94a3b8" tick={{ fontSize: 11 }} />
                <Tooltip contentStyle={{ background: "#0f172a", border: "1px solid #334155" }} />
                <Bar dataKey="revenue" fill="#10b981" radius={[0, 4, 4, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="card">
          <h3 className="card-title">Weekday vs Weekend Demand Pattern</h3>
          <p className="card-subtitle">Average daily units sold by day of week</p>
          <div style={{ width: "100%", height: 280 }}>
            <ResponsiveContainer>
              <BarChart data={analytics.day_of_week_pattern}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1f2937" />
                <XAxis dataKey="day" stroke="#64748b" />
                <YAxis stroke="#64748b" />
                <Tooltip contentStyle={{ background: "#0f172a", border: "1px solid #334155" }} />
                <Bar dataKey="avg_units" fill="#818cf8" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      <div className="card">
        <div style={{ display: "flex", justifyContent: "space-between", flexWrap: "wrap", gap: "1rem", marginBottom: "1rem" }}>
          <div>
            <h3 className="card-title">Product-Wise Demand Drilldown</h3>
            <p className="card-subtitle">
              {skuSales
                ? `Mean ${skuSales.avg_daily_demand} units/day | Std Dev ${skuSales.demand_std} | 90d Revenue £${skuSales.total_revenue.toLocaleString()}`
                : "Select a SKU to inspect 90-day demand history"}
            </p>
          </div>
          <select
            className="control-select"
            value={selectedSku}
            onChange={(e) => setSelectedSku(e.target.value)}
            aria-label="Select product for drilldown"
          >
            {products.map((p) => (
              <option key={p.stock_code} value={p.stock_code}>
                {p.stock_code} — {p.product_name}
              </option>
            ))}
          </select>
        </div>

        {skuSales && (
          <div style={{ width: "100%", height: 250 }}>
            <ResponsiveContainer>
              <BarChart data={skuSales.history}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1f2937" />
                <XAxis dataKey="sales_date" stroke="#64748b" tick={{ fontSize: 11 }} minTickGap={20} />
                <YAxis stroke="#64748b" tick={{ fontSize: 11 }} />
                <Tooltip contentStyle={{ background: "#0f172a", border: "1px solid #334155" }} />
                <Bar dataKey="quantity_sold" fill="#38bdf8" radius={[2, 2, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        )}
      </div>
    </div>
  );
};
