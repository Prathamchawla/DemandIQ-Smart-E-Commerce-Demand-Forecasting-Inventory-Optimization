import React, { useEffect, useState } from "react";
import { Sidebar, type NavTab } from "./components/Sidebar";
import { ForecastingPage } from "./pages/ForecastingPage";
import { InventoryPage } from "./pages/InventoryPage";
import { ModelPerformancePage } from "./pages/ModelPerformancePage";
import { MonitoringPage } from "./pages/MonitoringPage";
import { OverviewPage } from "./pages/OverviewPage";
import { SalesAnalyticsPage } from "./pages/SalesAnalyticsPage";
import { apiClient } from "./services/api";
import type { HealthStatus } from "./types/api";

export const App: React.FC = () => {
  const [activeTab, setActiveTab] = useState<NavTab>("overview");
  const [health, setHealth] = useState<HealthStatus | null>(null);

  useEffect(() => {
    apiClient
      .getHealth()
      .then(setHealth)
      .catch(() => setHealth(null));
  }, []);

  const renderPage = () => {
    switch (activeTab) {
      case "overview":
        return <OverviewPage />;
      case "analytics":
        return <SalesAnalyticsPage />;
      case "forecasting":
        return <ForecastingPage />;
      case "inventory":
        return <InventoryPage />;
      case "models":
        return <ModelPerformancePage />;
      case "monitoring":
        return <MonitoringPage />;
    }
  };

  return (
    <div className="app-shell">
      <Sidebar activeTab={activeTab} onSelect={setActiveTab} health={health} />
      <main className="main-content">{renderPage()}</main>
    </div>
  );
};

export default App;
