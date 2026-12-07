import React, { useEffect, useState } from "react";
import {
  Area,
  AreaChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { KpiCard } from "../components/KpiCard";
import { StatusBadge } from "../components/StatusBadge";
import { apiClient } from "../services/api";
import type { OverviewResponse } from "../types/api";

export const OverviewPage: React.FC = () => {
  const [data, setData] = useState<OverviewResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    apiClient
      .getOverview()
      .then(setData)
      .catch((err: Error) => setError(err.message));
  }, []);

  if (error) return <div className="error-banner">{error}</div>;
  if (!data) return <div className="card">Loading business overview...</div>;

  return (
    <div>
      <div className="page-header">
        <div>
          <h1>Executive Overview</h1>
          <p>Portfolio revenue, 14-day demand projection, and automated inventory health alerts.</p>
        </div>
        <div className="badge badge-healthy">
          Champion: {data.champion_model} (Test WAPE {data.champion_test_wape}%)
        </div>
      </div>

      <div className="kpi-grid">
        <KpiCard
          label="Total Revenue"
          value={`£${data.total_revenue.toLocaleString()}`}
          subtitle={`${data.total_units_sold.toLocaleString()} total units sold`}
          accentColor="#38bdf8"
        />
        <KpiCard
          label="Active Modeled SKUs"
          value={data.total_products}
          subtitle={`${data.healthy_count} Healthy | ${data.overstocked_count} Overstocked`}
        />
        <KpiCard
          label="Forecasted 14d Demand"
          value={`${Math.round(data.forecasted_14d_demand).toLocaleString()} units`}
          subtitle="Portfolio projected demand"
          accentColor="#818cf8"
        />
        <KpiCard
          label="Low Stock SKUs"
          value={data.low_stock_count}
          subtitle="Below Reorder Point"
          accentColor="#fbbf24"
        />
        <KpiCard
          label="Critical / Out of Stock"
          value={data.critical_or_out_count}
          subtitle="Immediate replenishment required"
          accentColor="#f87171"
        />
      </div>

      <div className="panel-grid-2">
        <div className="card">
          <h3 className="card-title">Recent 60-Day Revenue Trend</h3>
          <p className="card-subtitle">Daily aggregated revenue across modeled e-commerce catalog</p>
          <div style={{ width: "100%", height: 280 }}>
            <ResponsiveContainer>
              <AreaChart data={data.recent_daily_trend}>
                <defs>
                  <linearGradient id="revFill" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#38bdf8" stopOpacity={0.45} />
                    <stop offset="95%" stopColor="#38bdf8" stopOpacity={0.02} />
                  </linearGradient>
                </defs>
                <CartesianGrid strokeDasharray="3 3" stroke="#1f2937" />
                <XAxis dataKey="date" stroke="#64748b" tick={{ fontSize: 11 }} minTickGap={25} />
                <YAxis stroke="#64748b" tick={{ fontSize: 11 }} />
                <Tooltip contentStyle={{ background: "#0f172a", border: "1px solid #334155" }} />
                <Area type="monotone" dataKey="revenue" stroke="#38bdf8" fill="url(#revFill)" strokeWidth={2} />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="card">
          <h3 className="card-title">Top Revenue Products</h3>
          <p className="card-subtitle">Highest-contributing SKUs in historical transactional sales</p>
          <div className="table-wrapper">
            <table>
              <thead>
                <tr>
                  <th>SKU</th>
                  <th>Product</th>
                  <th>Category</th>
                  <th>Units</th>
                  <th>Revenue</th>
                </tr>
              </thead>
              <tbody>
                {data.top_products.map((p) => (
                  <tr key={p.stock_code}>
                    <td><strong>{p.stock_code}</strong></td>
                    <td>{p.product_name}</td>
                    <td>{p.category}</td>
                    <td>{p.total_units.toLocaleString()}</td>
                    <td>£{p.total_revenue.toLocaleString()}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      <div className="card">
        <h3 className="card-title">Priority Inventory Alerts</h3>
        <p className="card-subtitle">Products at immediate risk of stockout based on forecast demand &amp; lead time</p>
        <div className="table-wrapper">
          <table>
            <thead>
              <tr>
                <th>SKU</th>
                <th>Product</th>
                <th>Status</th>
                <th>On Hand</th>
                <th>Reorder Point</th>
                <th>Order Qty</th>
                <th>Actionable Insight</th>
              </tr>
            </thead>
            <tbody>
              {data.critical_alerts.map((item) => (
                <tr key={item.stock_code}>
                  <td><strong>{item.stock_code}</strong></td>
                  <td>{item.product_name}</td>
                  <td><StatusBadge status={item.inventory_status} /></td>
                  <td>{item.current_stock}</td>
                  <td>{item.reorder_point}</td>
                  <td><strong>{item.recommended_order_qty}</strong></td>
                  <td style={{ color: "#cbd5e1", fontSize: "0.8rem" }}>{item.insight}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
