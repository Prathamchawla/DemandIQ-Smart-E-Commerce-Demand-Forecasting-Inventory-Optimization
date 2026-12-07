import type {
  ForecastResponse,
  HealthStatus,
  InventoryStatusResponse,
  ModelPerformanceResponse,
  MonitoringReportResponse,
  OverviewResponse,
  PredictionHistoryItem,
  Product,
  ProductSalesResponse,
  SalesAnalyticsResponse,
} from "../types/api";

const API_BASE = import.meta.env.VITE_API_BASE_URL ?? "";

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const url = `${API_BASE}${path}`;
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) },
    ...init,
  });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`API ${res.status} (${path}): ${text}`);
  }
  return (await res.json()) as T;
}

export const apiClient = {
  getHealth: () => requestJson<HealthStatus>("/health"),
  getOverview: () => requestJson<OverviewResponse>("/api/v1/overview"),
  getProducts: (params?: { search?: string; category?: string; status?: string }) => {
    const qs = new URLSearchParams();
    if (params?.search) qs.set("search", params.search);
    if (params?.category) qs.set("category", params.category);
    if (params?.status) qs.set("status", params.status);
    const suffix = qs.toString() ? `?${qs.toString()}` : "";
    return requestJson<Product[]>(`/api/v1/products${suffix}`);
  },
  getProductSales: (stockCode: string, days = 120) =>
    requestJson<ProductSalesResponse>(`/api/v1/products/${encodeURIComponent(stockCode)}/sales?days=${days}`),
  getSalesAnalytics: () => requestJson<SalesAnalyticsResponse>("/api/v1/analytics/sales"),
  generateForecast: (payload: {
    stock_code: string;
    horizon_days: number;
    model_name?: string;
    discount_pct?: number;
    is_promotion?: boolean;
  }) =>
    requestJson<ForecastResponse>("/api/v1/forecast", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  getInventoryStatus: (serviceLevelZ = 1.65, coverageDays = 21) =>
    requestJson<InventoryStatusResponse>(
      `/api/v1/inventory/status?service_level_z=${serviceLevelZ}&target_coverage_days=${coverageDays}`
    ),
  getModelPerformance: () => requestJson<ModelPerformanceResponse>("/api/v1/models/performance"),
  getMonitoringDrift: (refresh = false) =>
    requestJson<MonitoringReportResponse>(`/api/v1/monitoring/drift?refresh=${refresh}`),
  getPredictionHistory: (stockCode?: string) => {
    const qs = stockCode ? `?stock_code=${encodeURIComponent(stockCode)}` : "";
    return requestJson<PredictionHistoryItem[]>(`/api/v1/predictions/history${qs}`);
  },
};
