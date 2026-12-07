import React from "react";
import {
  Activity,
  BarChart3,
  Boxes,
  Cpu,
  LayoutDashboard,
  TrendingUp,
} from "lucide-react";
import type { HealthStatus } from "../types/api";

export type NavTab =
  | "overview"
  | "analytics"
  | "forecasting"
  | "inventory"
  | "models"
  | "monitoring";

interface SidebarProps {
  activeTab: NavTab;
  onSelect: (tab: NavTab) => void;
  health: HealthStatus | null;
}

const NAV_ITEMS: Array<{ id: NavTab; label: string; icon: React.ReactNode }> = [
  { id: "overview", label: "Overview", icon: <LayoutDashboard size={17} /> },
  { id: "analytics", label: "Sales Analytics", icon: <BarChart3 size={17} /> },
  { id: "forecasting", label: "Demand Forecasting", icon: <TrendingUp size={17} /> },
  { id: "inventory", label: "Inventory Management", icon: <Boxes size={17} /> },
  { id: "models", label: "Model Performance", icon: <Cpu size={17} /> },
  { id: "monitoring", label: "Monitoring & Drift", icon: <Activity size={17} /> },
];

export const Sidebar: React.FC<SidebarProps> = ({ activeTab, onSelect, health }) => (
  <aside className="sidebar">
    <div>
      <div className="brand">
        <div className="brand-icon">
          <TrendingUp size={20} />
        </div>
        <div>
          <div className="brand-title">DemandPulse AI</div>
          <div className="brand-subtitle">ML Inventory Platform</div>
        </div>
      </div>

      <nav className="nav-list" aria-label="Primary navigation">
        {NAV_ITEMS.map((item) => (
          <button
            key={item.id}
            type="button"
            className={`nav-btn ${activeTab === item.id ? "active" : ""}`}
            onClick={() => onSelect(item.id)}
          >
            {item.icon}
            <span>{item.label}</span>
          </button>
        ))}
      </nav>
    </div>

    <div className="sidebar-footer">
      <div style={{ fontWeight: 600, color: "#f8fafc", marginBottom: "0.35rem" }}>
        System Status: {health?.status === "healthy" ? "Online" : health ? "Degraded" : "Connecting..."}
      </div>
      <div>Model: {health?.champion_model ?? "N/A"} ({health?.model_version ?? "-"})</div>
      <div>Catalog SKUs: {health?.total_products ?? 0}</div>
      <div>DB: {health?.database_connected ? "PostgreSQL Connected" : "Disconnected"}</div>
    </div>
  </aside>
);
