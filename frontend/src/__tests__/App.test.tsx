import { render, screen, waitFor, fireEvent } from "@testing-library/react";
import { describe, it, expect, vi, beforeEach } from "vitest";
import App from "../App";

const mockOverview = {
  total_revenue: 125000,
  total_units_sold: 42000,
  total_products: 60,
  forecasted_14d_demand: 9800,
  low_stock_count: 8,
  critical_or_out_count: 6,
  overstocked_count: 5,
  healthy_count: 41,
  champion_model: "lightgbm",
  champion_test_wape: 28.4,
  recent_daily_trend: [{ date: "2011-12-01", units: 450, revenue: 1400 }],
  critical_alerts: [
    {
      stock_code: "85123A",
      product_name: "WHITE HANGING HEART T-LIGHT HOLDER",
      category: "Lighting & Lanterns",
      supplier_name: "Lumina Homeware Ltd",
      current_stock: 0,
      incoming_stock: 50,
      effective_stock: 50,
      lead_time_days: 7,
      avg_daily_demand: 25,
      demand_std: 8,
      demand_cv: 0.32,
      safety_stock: 35,
      reorder_point: 210,
      target_stock_level: 735,
      recommended_order_qty: 685,
      days_of_supply: 0,
      estimated_order_cost: 950,
      inventory_status: "Out of Stock",
      priority_score: 120,
      insight: "WHITE HANGING HEART T-LIGHT HOLDER is OUT OF STOCK.",
    },
  ],
  top_products: [
    {
      stock_code: "85123A",
      product_name: "WHITE HANGING HEART T-LIGHT HOLDER",
      category: "Lighting & Lanterns",
      total_units: 3500,
      total_revenue: 9800,
    },
  ],
};

describe("DemandPulse AI Dashboard", () => {
  beforeEach(() => {
    vi.stubGlobal(
      "fetch",
      vi.fn((input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes("/health")) {
          return Promise.resolve(
            new Response(
              JSON.stringify({
                status: "healthy",
                database_connected: true,
                model_loaded: true,
                champion_model: "lightgbm",
                model_version: "v1",
                total_products: 60,
              }),
              { status: 200 }
            )
          );
        }
        if (url.includes("/api/v1/overview")) {
          return Promise.resolve(new Response(JSON.stringify(mockOverview), { status: 200 }));
        }
        if (url.includes("/api/v1/inventory/status")) {
          return Promise.resolve(
            new Response(
              JSON.stringify({
                summary: { total_skus: 1, "Out of Stock": 1, "Critical Stock": 0, "Low Stock": 0, "Healthy Stock": 0, Overstocked: 0 },
                total_recommended_order_cost: 950,
                items: mockOverview.critical_alerts,
              }),
              { status: 200 }
            )
          );
        }
        if (url.includes("/sales")) {
          return Promise.resolve(
            new Response(
              JSON.stringify({
                product: {
                  id: 1,
                  stock_code: "85123A",
                  product_name: "WHITE HANGING HEART T-LIGHT HOLDER",
                  category: "Lighting & Lanterns",
                  supplier_name: "Lumina Homeware Ltd",
                  unit_price: 2.95,
                  unit_cost: 1.5,
                  lead_time_days: 7,
                  current_stock: 0,
                  incoming_stock: 50,
                  inventory_status: "Out of Stock",
                },
                total_units: 100,
                total_revenue: 295,
                avg_daily_demand: 10,
                demand_std: 3,
                history: [{ sales_date: "2011-12-01", quantity_sold: 10, revenue: 29.5, unit_price: 2.95, transaction_count: 2, discount_pct: 0, is_promotion: false }],
              }),
              { status: 200 }
            )
          );
        }
        if (url.includes("/api/v1/products")) {
          return Promise.resolve(
            new Response(
              JSON.stringify([
                {
                  id: 1,
                  stock_code: "85123A",
                  product_name: "WHITE HANGING HEART T-LIGHT HOLDER",
                  category: "Lighting & Lanterns",
                  supplier_name: "Lumina Homeware Ltd",
                  unit_price: 2.95,
                  unit_cost: 1.5,
                  lead_time_days: 7,
                  current_stock: 0,
                  incoming_stock: 50,
                  inventory_status: "Out of Stock",
                },
              ]),
              { status: 200 }
            )
          );
        }
        if (url.includes("/api/v1/forecast")) {
          return Promise.resolve(
            new Response(
              JSON.stringify({
                stock_code: "85123A",
                product_name: "WHITE HANGING HEART T-LIGHT HOLDER",
                category: "Lighting & Lanterns",
                model_name: "lightgbm",
                model_version: "v1",
                horizon_days: 14,
                total_forecasted_demand: 210,
                avg_daily_forecast: 15,
                points: [{ forecast_date: "2011-12-10", predicted_demand: 15, lower_bound: 10, upper_bound: 20 }],
              }),
              { status: 200 }
            )
          );
        }
        return Promise.resolve(new Response(JSON.stringify({}), { status: 200 }));
      })
    );
  });

  it("renders Executive Overview KPIs and navigates to Inventory and Forecasting", async () => {
    render(<App />);
    await waitFor(() => expect(screen.getByText("Executive Overview")).toBeInTheDocument());
    expect(screen.getByText("£125,000")).toBeInTheDocument();

    fireEvent.click(screen.getByText("Inventory Management"));
    await waitFor(() => expect(screen.getByText("Inventory Optimization & Replenishment")).toBeInTheDocument());
    expect(screen.getAllByText("£950").length).toBeGreaterThanOrEqual(1);

    fireEvent.click(screen.getByText("Demand Forecasting"));
    await waitFor(() => expect(screen.getByText("Demand Forecasting Studio")).toBeInTheDocument());
    await waitFor(() => expect(screen.getByText("210 units")).toBeInTheDocument());
  });
});
