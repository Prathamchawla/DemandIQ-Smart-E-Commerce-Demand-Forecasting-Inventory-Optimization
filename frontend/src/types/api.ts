export interface HealthStatus {
  status: string;
  database_connected: boolean;
  model_loaded: boolean;
  champion_model: string | null;
  model_version: string | null;
  total_products: number;
}

export interface Product {
  id: number;
  stock_code: string;
  product_name: string;
  category: string;
  supplier_name: string;
  unit_price: number;
  unit_cost: number;
  lead_time_days: number;
  current_stock: number;
  incoming_stock: number;
  inventory_status: string;
}

export interface DailySalePoint {
  sales_date: string;
  quantity_sold: number;
  revenue: number;
  unit_price: number;
  transaction_count: number;
  discount_pct: number;
  is_promotion: boolean;
}

export interface ProductSalesResponse {
  product: Product;
  total_units: number;
  total_revenue: number;
  avg_daily_demand: number;
  demand_std: number;
  history: DailySalePoint[];
}

export interface InventoryItem {
  stock_code: string;
  product_name: string;
  category: string;
  supplier_name: string;
  current_stock: number;
  incoming_stock: number;
  effective_stock: number;
  lead_time_days: number;
  avg_daily_demand: number;
  demand_std: number;
  demand_cv: number;
  safety_stock: number;
  reorder_point: number;
  target_stock_level: number;
  recommended_order_qty: number;
  days_of_supply: number;
  estimated_order_cost: number;
  inventory_status: string;
  priority_score: number;
  insight: string;
}

export interface InventoryStatusResponse {
  summary: Record<string, number>;
  total_recommended_order_cost: number;
  items: InventoryItem[];
}

export interface OverviewResponse {
  total_revenue: number;
  total_units_sold: number;
  total_products: number;
  forecasted_14d_demand: number;
  low_stock_count: number;
  critical_or_out_count: number;
  overstocked_count: number;
  healthy_count: number;
  champion_model: string;
  champion_test_wape: number;
  recent_daily_trend: Array<{ date: string; units: number; revenue: number }>;
  critical_alerts: InventoryItem[];
  top_products: Array<{
    stock_code: string;
    product_name: string;
    category: string;
    total_units: number;
    total_revenue: number;
  }>;
}

export interface SalesAnalyticsResponse {
  daily_series: Array<{ date: string; units: number; revenue: number; orders: number }>;
  by_category: Array<{ category: string; sku_count: number; units: number; revenue: number }>;
  day_of_week_pattern: Array<{ day: string; avg_units: number; avg_revenue: number }>;
  top_products: Array<{
    stock_code: string;
    product_name: string;
    category: string;
    units: number;
    revenue: number;
  }>;
}

export interface ForecastPoint {
  forecast_date: string;
  predicted_demand: number;
  lower_bound: number;
  upper_bound: number;
}

export interface ForecastResponse {
  stock_code: string;
  product_name: string;
  category: string;
  model_name: string;
  model_version: string;
  horizon_days: number;
  total_forecasted_demand: number;
  avg_daily_forecast: number;
  points: ForecastPoint[];
}

export interface MetricSet {
  mae: number;
  mse: number;
  rmse: number;
  mape_nonzero: number;
  wape: number;
  smape: number;
  bias: number;
}

export interface ModelLeaderboardRow {
  model_name: string;
  params: Record<string, unknown>;
  val: MetricSet;
  test: MetricSet;
}

export interface ModelPerformanceResponse {
  trained_at: string;
  mlflow_tracking_uri: string;
  experiment_name: string;
  registered_model_name: string;
  registry_version: string;
  champion_model: string;
  baseline_wape_improvement_pct: number;
  split_info: Record<string, unknown>;
  ensemble_comparison: Record<string, number>;
  ensemble_weights: Record<string, number>;
  leaderboard: ModelLeaderboardRow[];
  feature_importances: Record<string, number>;
  demand_pattern_breakdown: Array<{
    demand_pattern: string;
    sku_count: number;
    mean_mae: number;
    mean_rmse: number;
    mean_wape: number;
  }>;
  actual_vs_predicted_series: Array<{ date: string; actual: number; predicted: number }>;
  mlflow_registry_status: string;
  business_caveat: string;
}

export interface MonitoringReportResponse {
  generated_at: string;
  dataset_drift: {
    dataset_drift_detected?: boolean;
    drift_share?: number;
    number_of_drifted_columns?: number;
    number_of_columns?: number;
  };
  feature_drift: Array<{
    feature: string;
    drift_detected: boolean;
    stattest_name: string;
    p_value_or_score: number;
    psi: number;
    ref_mean: number;
    cur_mean: number;
  }>;
  data_quality: {
    reference_rows: number;
    current_rows: number;
    missing_values_total: number;
    status: string;
  };
  accuracy_monitoring: {
    overall?: MetricSet;
    early_window?: MetricSet;
    recent_window?: MetricSet;
    weekly_trend?: Array<{ week: string; mae: number; rmse: number; wape: number; bias: number }>;
  };
  retraining_workflow: {
    retraining_recommended: boolean;
    auto_promote_disabled: boolean;
    reasons: string[];
    policy: string;
  };
}

export interface PredictionHistoryItem {
  stock_code: string;
  prediction_date: string;
  model_name: string;
  predicted_demand: number;
  actual_demand: number | null;
  absolute_error: number | null;
}
