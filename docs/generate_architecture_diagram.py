"""Generate a clean system architecture diagram (architecture.png) using Matplotlib."""

from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as patches


def draw_box(ax, x, y, w, h, title, subtitle, facecolor="#1e293b", edgecolor="#38bdf8", textcolor="#f8fafc"):
    box = patches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.12,rounding_size=0.18",
        linewidth=1.8,
        edgecolor=edgecolor,
        facecolor=facecolor,
    )
    ax.add_patch(box)
    ax.text(x + w / 2, y + h * 0.65, title, ha="center", va="center", fontsize=10.5, fontweight="bold", color=textcolor)
    ax.text(x + w / 2, y + h * 0.30, subtitle, ha="center", va="center", fontsize=8.2, color="#cbd5e1")


def draw_arrow(ax, x1, y1, x2, y2, label="", color="#94a3b8"):
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>,head_width=0.25,head_length=0.45", lw=1.6, color=color),
    )
    if label:
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        ax.text(mx, my + 0.14, label, ha="center", va="bottom", fontsize=7.8, color="#e2e8f0",
                bbox=dict(boxstyle="round,pad=0.15", facecolor="#0f172a", edgecolor="none", alpha=0.85))


def main() -> None:
    fig, ax = plt.subplots(figsize=(15, 9), dpi=180)
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#0f172a")
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 10)
    ax.axis("off")

    ax.text(
        8.0, 9.45,
        "Smart E-Commerce Demand Forecasting & Inventory Optimization Platform",
        ha="center", va="center", fontsize=15, fontweight="bold", color="#f8fafc",
    )
    ax.text(
        8.0, 9.05,
        "End-to-End Production Architecture: Data Engineering -> ML & MLOps -> FastAPI & PostgreSQL -> React SaaS -> Docker",
        ha="center", va="center", fontsize=9.8, color="#94a3b8",
    )

    # Row 1: Data & Feature Engineering
    draw_box(ax, 0.5, 7.2, 3.2, 1.25, "1. Raw Data Sources", "UCI Online Retail + Simulated\nInventory / Lead Time / Promos", "#1e293b", "#38bdf8")
    draw_box(ax, 4.4, 7.2, 3.3, 1.25, "2. Ingestion & Cleaning", "Pandera Validation, Dedupe,\nDaily SKU-Date Aggregation", "#1e293b", "#38bdf8")
    draw_box(ax, 8.4, 7.2, 3.4, 1.25, "3. Feature Engineering", "Leak-Free Lags (1,7,14,28)\nRolling Stats & Calendar", "#1e293b", "#38bdf8")
    draw_box(ax, 12.5, 7.2, 3.0, 1.25, "4. Chronological Split", "Train / Validation / Test\nZero Leakage Pipeline", "#1e293b", "#38bdf8")

    draw_arrow(ax, 3.82, 7.82, 4.28, 7.82)
    draw_arrow(ax, 7.82, 7.82, 8.28, 7.82)
    draw_arrow(ax, 11.92, 7.82, 12.38, 7.82)

    # Row 2: ML Training, MLOps, Inventory Engine
    draw_box(ax, 0.5, 4.6, 3.8, 1.5, "5. Multi-Model Training", "Linear Reg, Random Forest,\nXGBoost, LightGBM, SARIMA,\nValidation-Weighted Ensemble", "#172554", "#60a5fa")
    draw_box(ax, 5.1, 4.6, 3.3, 1.5, "6. MLflow MLOps", "Experiment Tracking, Metrics,\nArtifacts & Model Registry\n(Production Alias)", "#311042", "#c084fc")
    draw_box(ax, 9.2, 4.6, 3.0, 1.5, "7. Inventory Engine", "Safety Stock, Reorder Point,\nRecommended Order Qty,\nSKU Health Classification", "#064e3b", "#34d399")
    draw_box(ax, 12.8, 4.6, 2.7, 1.5, "8. Drift & Quality", "Evidently AI Data Drift,\nPrediction Error Tracking,\nRetraining Triggers", "#451a03", "#fbbf24")

    draw_arrow(ax, 14.0, 7.08, 2.4, 6.22, "Feature Matrix")
    draw_arrow(ax, 4.42, 5.35, 4.98, 5.35, "Log & Register")
    draw_arrow(ax, 8.52, 5.35, 9.08, 5.35, "Forecasts")
    draw_arrow(ax, 12.32, 5.35, 12.68, 5.35)

    # Row 3: Backend, DB, Monitoring
    draw_box(ax, 1.0, 2.0, 4.0, 1.45, "9. PostgreSQL 16 + Alembic", "Products, Categories, Suppliers,\nDaily Sales, Inventory, Forecasts,\nPrediction History, Reorders", "#1e293b", "#22d3ee")
    draw_box(ax, 6.0, 2.0, 4.2, 1.45, "10. FastAPI Inference & API", "REST /api/v1/*, Pydantic v2,\nSQLAlchemy ORM, Model Loader,\n/metrics Prometheus Endpoint", "#1e293b", "#22d3ee")
    draw_box(ax, 11.2, 2.0, 4.0, 1.45, "11. Prometheus & Grafana", "API Latency, Throughput,\nForecast Volume, Model MAE/RMSE\n& System Health Dashboards", "#1e293b", "#fb923c")

    draw_arrow(ax, 6.75, 4.48, 7.6, 3.57, "Load Production Model")
    draw_arrow(ax, 10.7, 4.48, 9.2, 3.57, "Replenishment")
    draw_arrow(ax, 5.88, 2.72, 5.12, 2.72, "SQL / ORM")
    draw_arrow(ax, 5.12, 2.52, 5.88, 2.52)
    draw_arrow(ax, 10.32, 2.72, 11.08, 2.72, "/metrics")
    draw_arrow(ax, 14.15, 4.48, 13.2, 3.57, "Drift Alerts")

    # Row 4: Frontend & Docker Compose boundary
    draw_box(ax, 3.2, 0.25, 9.6, 1.05, "12. React + TypeScript + Recharts SaaS Dashboard (Served via Nginx)", "Overview | Sales Analytics | Demand Forecasting | Inventory Management | Model Performance | Monitoring", "#0f172a", "#38bdf8")
    draw_arrow(ax, 8.1, 1.88, 8.1, 1.42, "JSON / HTTPS REST")

    out_path = Path(__file__).resolve().parent.parent / "architecture.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved architecture diagram to {out_path}")


if __name__ == "__main__":
    main()
