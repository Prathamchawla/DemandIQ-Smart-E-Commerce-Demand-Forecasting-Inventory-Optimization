import React, { useEffect, useState } from "react";
import { KpiCard } from "../components/KpiCard";
import { StatusBadge } from "../components/StatusBadge";
import { apiClient } from "../services/api";
import type { InventoryStatusResponse } from "../types/api";

export const InventoryPage: React.FC = () => {
  const [serviceZ, setServiceZ] = useState<number>(1.65);
  const [coverageDays, setCoverageDays] = useState<number>(21);
  const [statusFilter, setStatusFilter] = useState<string>("ALL");
  const [data, setData] = useState<InventoryStatusResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  const loadInventory = () => {
    apiClient
      .getInventoryStatus(serviceZ, coverageDays)
      .then(setData)
      .catch((err: Error) => setError(err.message));
  };

  useEffect(() => {
    loadInventory();
  }, [serviceZ, coverageDays]);

  if (error) return <div className="error-banner">{error}</div>;
  if (!data) return <div className="card">Computing safety stock &amp; reorder policies...</div>;

  const filtered =
    statusFilter === "ALL"
      ? data.items
      : data.items.filter((i) => i.inventory_status === statusFilter);

  return (
    <div>
      <div className="page-header">
        <div>
          <h1>Inventory Optimization &amp; Replenishment</h1>
          <p>
            Safety Stock = Z &times; &sigma;<sub>d</sub> &times; &radic;LeadTime | Reorder Point = Avg Demand &times; LeadTime + Safety Stock
          </p>
        </div>
      </div>

      <div className="controls-bar">
        <div className="control-group">
          <label htmlFor="service-z">Service Level (Z-Score)</label>
          <select
            id="service-z"
            className="control-select"
            value={serviceZ}
            onChange={(e) => setServiceZ(Number(e.target.value))}
          >
            <option value={1.28}>90% Service Level (Z = 1.28)</option>
            <option value={1.65}>95% Service Level (Z = 1.65)</option>
            <option value={2.33}>99% Service Level (Z = 2.33)</option>
          </select>
        </div>

        <div className="control-group">
          <label htmlFor="coverage-days">Target Coverage (Days)</label>
          <select
            id="coverage-days"
            className="control-select"
            value={coverageDays}
            onChange={(e) => setCoverageDays(Number(e.target.value))}
          >
            <option value={14}>14 Days</option>
            <option value={21}>21 Days</option>
            <option value={30}>30 Days</option>
          </select>
        </div>

        <div className="control-group">
          <label htmlFor="status-filter">Filter by Health Status</label>
          <select
            id="status-filter"
            className="control-select"
            value={statusFilter}
            onChange={(e) => setStatusFilter(e.target.value)}
          >
            <option value="ALL">All SKUs ({data.items.length})</option>
            <option value="Out of Stock">Out of Stock ({data.summary["Out of Stock"] ?? 0})</option>
            <option value="Critical Stock">Critical Stock ({data.summary["Critical Stock"] ?? 0})</option>
            <option value="Low Stock">Low Stock ({data.summary["Low Stock"] ?? 0})</option>
            <option value="Healthy Stock">Healthy Stock ({data.summary["Healthy Stock"] ?? 0})</option>
            <option value="Overstocked">Overstocked ({data.summary["Overstocked"] ?? 0})</option>
          </select>
        </div>
      </div>

      <div className="kpi-grid">
        <KpiCard label="Total SKUs Monitored" value={data.summary.total_skus ?? 0} />
        <KpiCard
          label="Out / Critical Stock"
          value={(data.summary["Out of Stock"] ?? 0) + (data.summary["Critical Stock"] ?? 0)}
          accentColor="#f87171"
        />
        <KpiCard label="Low Stock" value={data.summary["Low Stock"] ?? 0} accentColor="#fbbf24" />
        <KpiCard label="Overstocked" value={data.summary["Overstocked"] ?? 0} accentColor="#c084fc" />
        <KpiCard
          label="Total Replenishment Budget"
          value={`£${data.total_recommended_order_cost.toLocaleString()}`}
          subtitle="Recommended order value"
          accentColor="#38bdf8"
        />
      </div>

      <div className="card">
        <h3 className="card-title">SKU Replenishment Schedule</h3>
        <p className="card-subtitle">Sorted by operational priority score</p>
        <div className="table-wrapper">
          <table>
            <thead>
              <tr>
                <th>SKU</th>
                <th>Product</th>
                <th>Status</th>
                <th>On Hand</th>
                <th>Incoming</th>
                <th>Avg Daily</th>
                <th>Safety Stock</th>
                <th>Reorder Pt</th>
                <th>Rec. Order</th>
                <th>Est. Cost</th>
                <th>Insight</th>
              </tr>
            </thead>
            <tbody>
              {filtered.map((item) => (
                <tr key={item.stock_code}>
                  <td><strong>{item.stock_code}</strong></td>
                  <td>{item.product_name}</td>
                  <td><StatusBadge status={item.inventory_status} /></td>
                  <td>{item.current_stock}</td>
                  <td>{item.incoming_stock}</td>
                  <td>{item.avg_daily_demand}</td>
                  <td>{item.safety_stock}</td>
                  <td>{item.reorder_point}</td>
                  <td><strong style={{ color: item.recommended_order_qty > 0 ? "#38bdf8" : "#64748b" }}>{item.recommended_order_qty}</strong></td>
                  <td>£{item.estimated_order_cost.toLocaleString()}</td>
                  <td style={{ fontSize: "0.78rem", color: "#cbd5e1", maxWidth: 300 }}>{item.insight}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
