import React from "react";

export const StatusBadge: React.FC<{ status: string }> = ({ status }) => {
  const cls =
    status === "Healthy Stock" || status === "Healthy" || status === "Stable"
      ? "badge badge-healthy"
      : status === "Low Stock" || status === "Drift Detected"
      ? "badge badge-low"
      : status === "Overstocked"
      ? "badge badge-overstocked"
      : "badge badge-critical";

  return <span className={cls}>{status}</span>;
};
