import React, { useEffect, useState } from "react";
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { KpiCard } from "../components/KpiCard";
import { StatusBadge } from "../components/StatusBadge";
import { apiClient } from "../services/api";
import type { MonitoringReportResponse, PredictionHistoryItem } from "../types/api";

export const MonitoringPage: React.FC = () => {
  const [report, setReport] = useState<MonitoringReportResponse | null>(null);
  const [history, setHistory] = useState<PredictionHistoryItem[]>([]);
  const [refreshing, setRefreshing] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadData = (refresh = false) => {
    setRefreshing(true);
    Promise.all([apiClient.getMonitoringDrift(refresh), apiClient.getPredictionHistory()])
      .then(([rep, hist]) => {
        setReport(rep);
        setHistory(hist);
      })
      .catch((err: Error) => setError(err.message))
      .finally(() => setRefreshing(false));
  };

  useEffect(() => {
    loadData(false);
  }, []);

  if (error) return <div className="error-banner">{error}</div>;
  if (!report) return <div className="card">Running Evidently AI drift &amp; quality diagnostics...</div>;

  return (
    <div>
      <div className="page-header">
        <div>
          <h1>Model Monitoring &amp; Data Drift</h1>
          <p>Evidently AI feature distribution shift, data quality checks, and realized forecast accuracy tracking.</p>
        </div>
        <button type="button" className="btn-primary" onClick={() => loadData(true)} disabled={refreshing}>
          {refreshing ? "Refreshing..." : "Recompute Drift Report"}
        </button>
      </div>

      <div className="kpi-grid">
        <KpiCard
          label="Dataset Drift"
          value={report.dataset_drift?.dataset_drift_detected ? "Detected" : "Stable"}
          subtitle={`${report.dataset_drift?.number_of_drifted_columns ?? 0} / ${report.dataset_drift?.number_of_columns ?? 0} features shifted`}
          accentColor={report.dataset_drift?.dataset_drift_detected ? "#fbbf24" : "#10b981"}
        />
        <KpiCard
          label="Data Quality"
          value={report.data_quality?.status ?? "Healthy"}
          subtitle={`${report.data_quality?.missing_values_total ?? 0} missing values in current window`}
          accentColor="#10b981"
        />
        <KpiCard
          label="Realized Test WAPE"
          value={`${report.accuracy_monitoring?.overall?.wape ?? "-"}%`}
          subtitle={`Recent MAE: ${report.accuracy_monitoring?.recent_window?.mae ?? "-"}`}
          accentColor="#38bdf8"
        />
        <KpiCard
          label="Auto-Retrain Trigger"
          value={report.retraining_workflow?.retraining_recommended ? "Review Recommended" : "Nominal"}
          subtitle={report.retraining_workflow?.auto_promote_disabled ? "Manual validation gate enabled" : ""}
        />
      </div>

      <div className="alert-banner">
        <strong>Drift vs. Accuracy Governance:</strong>{" "}
        {(report.retraining_workflow?.reasons ?? []).join(" ")} {report.retraining_workflow?.policy}
      </div>

      <div className="panel-grid-2">
        <div className="card">
          <h3 className="card-title">Feature Distribution Drift (Evidently + PSI)</h3>
          <p className="card-subtitle">Reference training window vs. current evaluation window</p>
          <div className="table-wrapper">
            <table>
              <thead>
                <tr>
                  <th>Feature</th>
                  <th>Status</th>
                  <th>PSI</th>
                  <th>Ref Mean</th>
                  <th>Cur Mean</th>
                </tr>
              </thead>
              <tbody>
                {(report.feature_drift ?? []).map((f) => (
                  <tr key={f.feature}>
                    <td><strong>{f.feature}</strong></td>
                    <td><StatusBadge status={f.drift_detected ? "Drift Detected" : "Stable"} /></td>
                    <td>{f.psi}</td>
                    <td>{f.ref_mean}</td>
                    <td>{f.cur_mean}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div className="card">
          <h3 className="card-title">Weekly Realized WAPE Trajectory (%)</h3>
          <p className="card-subtitle">Tracks error stability as actual sales outcomes arrive</p>
          <div style={{ width: "100%", height: 280 }}>
            <ResponsiveContainer>
              <LineChart data={report.accuracy_monitoring?.weekly_trend ?? []}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1f2937" />
                <XAxis dataKey="week" stroke="#64748b" tick={{ fontSize: 10 }} />
                <YAxis stroke="#64748b" tick={{ fontSize: 11 }} />
                <Tooltip contentStyle={{ background: "#0f172a", border: "1px solid #334155" }} />
                <Line type="monotone" dataKey="wape" stroke="#f59e0b" strokeWidth={2.2} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      <div className="card">
        <h3 className="card-title">Historical Forecasts vs. Actual Outcomes</h3>
        <p className="card-subtitle">Sample of persisted predictions matched against actual daily sales</p>
        <div className="table-wrapper">
          <table>
            <thead>
              <tr>
                <th>Date</th>
                <th>SKU</th>
                <th>Model</th>
                <th>Predicted</th>
                <th>Actual</th>
                <th>Abs Error</th>
              </tr>
            </thead>
            <tbody>
              {history.slice(0, 20).map((row, idx) => (
                <tr key={`${row.stock_code}-${row.prediction_date}-${idx}`}>
                  <td>{row.prediction_date}</td>
                  <td><strong>{row.stock_code}</strong></td>
                  <td>{row.model_name}</td>
                  <td>{row.predicted_demand}</td>
                  <td>{row.actual_demand ?? "-"}</td>
                  <td>{row.absolute_error ?? "-"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
