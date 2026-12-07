import React from "react";

interface KpiCardProps {
  label: string;
  value: string | number;
  subtitle?: string;
  accentColor?: string;
}

export const KpiCard: React.FC<KpiCardProps> = ({ label, value, subtitle, accentColor }) => (
  <div className="kpi-card">
    <div className="kpi-label">{label}</div>
    <div className="kpi-value" style={accentColor ? { color: accentColor } : undefined}>
      {value}
    </div>
    {subtitle && <div className="kpi-sub">{subtitle}</div>}
  </div>
);
