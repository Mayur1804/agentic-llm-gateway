# ==============================================================================
# Production-Ready Dockerfile for Agentic LLM Gateway (FastAPI + Streamlit)
# ==============================================================================
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Install minimal system dependencies (curl for container healthchecks)
RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

# Install pinned Python dependencies first to leverage Docker layer caching
COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

# Copy application source & configuration (secrets are injected at runtime via env)
COPY config.yaml pyproject.toml ./
COPY app/ ./app/
COPY agent_demo/ ./agent_demo/
COPY dashboard/ ./dashboard/
COPY scripts/ ./scripts/

# Run as a non-root user for production container security (AWS ECS / GCP Cloud Run)
RUN useradd -m -u 10001 appuser && mkdir -p /data && chown -R appuser:appuser /app /data
USER appuser

EXPOSE 8000 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -fsS http://localhost:8000/health || exit 1

# Default entrypoint runs the FastAPI LLM Gateway API
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
