"""FastAPI application entry point with lifespan model loading, Prometheus metrics, and CORS."""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from sqlalchemy import text

from backend.app.api.v1.routes import router as v1_router
from backend.app.core.config import get_settings
from backend.app.core.logging_config import setup_logging
from backend.app.core.metrics import API_REQUESTS_TOTAL, API_REQUEST_LATENCY
from backend.app.database.session import Base, SessionLocal, engine
from backend.app.schemas.api_schemas import HealthResponse
from backend.app.services.model_service import model_service
from backend.app.models.entities import Product

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    setup_logging(settings.log_level)
    logger.info("Starting %s (%s)", settings.app_name, settings.app_env)
    Base.metadata.create_all(bind=engine)
    model_service.load()
    yield
    logger.info("Shutting down %s", settings.app_name)


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        version="1.0.0",
        description="Production ML platform for e-commerce demand forecasting and inventory optimization.",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def prometheus_middleware(request: Request, call_next):
        start = time.perf_counter()
        response = await call_next(request)
        elapsed = time.perf_counter() - start
        endpoint = request.url.path
        API_REQUEST_LATENCY.labels(endpoint=endpoint).observe(elapsed)
        API_REQUESTS_TOTAL.labels(
            method=request.method,
            endpoint=endpoint,
            status_code=str(response.status_code),
        ).inc()
        return response

    @app.get("/health", response_model=HealthResponse, tags=["health"])
    def health_check() -> HealthResponse:
        db_ok = False
        total_products = 0
        try:
            with SessionLocal() as db:
                db.execute(text("SELECT 1"))
                total_products = db.query(Product).count()
                db_ok = True
        except Exception as exc:
            logger.error("Health check DB error: %s", exc)

        champ_name = model_service.bundle.get("model_name") if model_service.bundle else None
        champ_ver = model_service.bundle.get("model_version") if model_service.bundle else None
        status = "healthy" if (db_ok and model_service.is_loaded) else "degraded"
        return HealthResponse(
            status=status,
            database_connected=db_ok,
            model_loaded=model_service.is_loaded,
            champion_model=champ_name,
            model_version=champ_ver,
            total_products=total_products,
        )

    @app.get("/metrics", tags=["monitoring"])
    def prometheus_metrics() -> Response:
        return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

    app.include_router(v1_router)
    return app


app = create_app()
