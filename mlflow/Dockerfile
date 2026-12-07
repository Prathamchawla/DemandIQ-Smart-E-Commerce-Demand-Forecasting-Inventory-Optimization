FROM python:3.11-slim

RUN pip install --no-cache-dir mlflow==2.17.2 sqlalchemy==2.0.36 alembic==1.14.0 && \
    mkdir -p /mlflow_store/artifacts

EXPOSE 5000

CMD ["mlflow", "server", "--host", "0.0.0.0", "--port", "5000", "--backend-store-uri", "sqlite:////mlflow_store/mlflow.db", "--default-artifact-root", "/mlflow_store/artifacts"]
