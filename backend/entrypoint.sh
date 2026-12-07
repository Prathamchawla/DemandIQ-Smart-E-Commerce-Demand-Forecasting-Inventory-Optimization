#!/bin/sh
set -e

echo "Running Alembic database migrations..."
alembic -c /app/database/alembic.ini upgrade head

echo "Seeding database if empty..."
python -m backend.app.database.seed

echo "Starting FastAPI uvicorn server..."
exec uvicorn backend.app.main:app --host 0.0.0.0 --port 8000
