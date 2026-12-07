import React, { useEffect, useMemo, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { KpiCard } from "../components/KpiCard";
import { apiClient } from "../services/api";
import type { ModelPerformanceResponse } from "../types/api";

export const ModelPerformancePage: React.FC = () => {
  const [data, setData] = useState<ModelPerformanceResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    apiClient
      .getModelPerformance()
      .then(setData)
      .catch((err: Error) => setError(err.message));
  }, []);

  const topFeatures = useMemo(() => {
    if (!data?.feature_importances) return [];
    return Object.entries(data.feature_importances)
      .slice(0, 12)
      .map(([feature, importance]) => ({ feature, importance: Number((importance * 100).toFixed(2)) }));
  }, [data]);

  if (error) return <div className="error-banner">{error}</div>;
  if (!data) return <div className="card">Loading MLflow model evaluation &amp; comparison...</div>;

  const champRow = data.leaderboard.find((r) => r.model_name === data.champion_model);

  return (
    <div>
      <div className="page-header">
        <div>
          <h1>Model Performance &amp; MLflow Registry</h1>
          <p>Chronological holdout evaluation across 7 forecasting approaches benchmarked against Seasonal Naive.</p>
        </div>
        <div className="badge badge-healthy">
          MLflow: {data.registered_model_name} ({data.registry_version})
        </div>
      </div>

      <div className="kpi-grid">
        <KpiCard label="Champion Model" value={data.champion_model} subtitle={`Version ${data.registry_version}`} accentColor="#38bdf8" />
        <KpiCard label="Test WAPE" value={`${champRow?.test.wape ?? "-"}%`} subtitle={`${data.baseline_wape_improvement_pct}% vs Seasonal Naive`} accentColor="#10b981" />
        <KpiCard label="Test RMSE" value={champRow?.test.rmse ?? "-"} subtitle={`MAE: ${champRow?.test.mae ?? "-"}`} />
        <KpiCard label="MLflow Registry" value={data.mlflow_registry_status} subtitle={data.experiment_name} accentColor="#c084fc" />
      </div>

      <div className="alert-banner">
        <strong>Engineering Note:</strong> {data.business_caveat}
      </div>

      <div className="card">
        <h3 className="card-title">Model Comparison Leaderboard (Validation &amp; Held-Out Test)</h3>
        <p className="card-subtitle">
          Ensemble weights optimized strictly on validation data:{" "}
          {Object.entries(data.ensemble_weights ?? {})
            .map(([k, v]) => `${k}=${v}`)
            .join(", ")}
        </p>
        <div className="table-wrapper">
          <table>
            <thead>
              <tr>
                <th>Model</th>
                <th>Val MAE</th>
                <th>Val RMSE</th>
                <th>Val WAPE</th>
                <th>Test MAE</th>
                <th>Test RMSE</th>
                <th>Test WAPE</th>
                <th>Test sMAPE</th>
              </tr>
            </thead>
            <tbody>
              {data.leaderboard.map((row) => (
                <tr key={row.model_name}>
                  <td>
                    <strong>{row.model_name}</strong>{" "}
                    {row.model_name === data.champion_model && <span className="badge badge-healthy">Champion</span>}
                  </td>
                  <td>{row.val.mae}</td>
                  <td>{row.val.rmse}</td>
                  <td>{row.val.wape}%</td>
                  <td>{row.test.mae}</td>
                  <td>{row.test.rmse}</td>
                  <td><strong>{row.test.wape}%</strong></td>
                  <td>{row.test.smape}%</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <div className="panel-grid-2">
        <div className="card">
          <h3 className="card-title">Portfolio Actual vs. Predicted Demand (Test Window)</h3>
          <p className="card-subtitle">Daily sum across all modeled SKUs on the unseen test horizon</p>
          <div style={{ width: "100%", height: 280 }}>
            <ResponsiveContainer>
              <LineChart data={data.actual_vs_predicted_series}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1f2937" />
                <XAxis dataKey="date" stroke="#64748b" tick={{ fontSize: 11 }} minTickGap={15} />
                <YAxis stroke="#64748b" tick={{ fontSize: 11 }} />
                <Tooltip contentStyle={{ background: "#0f172a", border: "1px solid #334155" }} />
                <Legend />
                <Line type="monotone" dataKey="actual" stroke="#38bdf8" strokeWidth={2} dot={false} name="Actual Units" />
                <Line type="monotone" dataKey="predicted" stroke="#f59e0b" strokeWidth={2} dot={false} name="Predicted Units" />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="card">
          <h3 className="card-title">Top Feature Importances (%)</h3>
          <p className="card-subtitle">Relative predictive contribution of engineered lag, rolling, and business features</p>
          <div style={{ width: "100%", height: 280 }}>
            <ResponsiveContainer>
              <BarChart data={topFeatures} layout="vertical">
                <CartesianGrid strokeDasharray="3 3" stroke="#1f2937" />
                <XAxis type="number" stroke="#64748b" tick={{ fontSize: 11 }} />
                <YAxis dataKey="feature" type="category" width={145} stroke="#94a3b8" tick={{ fontSize: 11 }} />
                <Tooltip contentStyle={{ background: "#0f172a", border: "1px solid #334155" }} />
                <Bar dataKey="importance" fill="#818cf8" radius={[0, 4, 4, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>
    </div>
  );
};
