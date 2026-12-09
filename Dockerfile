FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    GESTUREOPS_MODEL_PATH=/app/artifacts/best_model.pt \
    GESTUREOPS_TRACKING_URI=sqlite:///mlflow.db

WORKDIR /app

# libgomp1 is required by scikit-learn; everything else is pip-only.
RUN apt-get update && \
    apt-get install -y --no-install-recommends libgomp1 && \
    rm -rf /var/lib/apt/lists/*

# CPU-only PyTorch keeps the image small enough for local inference.
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

# Serving + the full automated lifecycle (retraining, MLflow registry, Evidently reports).
RUN pip install --no-cache-dir \
    fastapi "uvicorn[standard]" pydantic numpy "pandas>=2.2.0,<3.0" pyyaml \
    scikit-learn mlflow matplotlib "evidently>=0.7.0,<0.8.0" prometheus-client

COPY api/ ./api/
COPY src/ ./src/
COPY scripts/ ./scripts/
COPY configs/ ./configs/
COPY params.yaml ./params.yaml
COPY artifacts/ ./artifacts/

RUN useradd --create-home --shell /bin/bash appuser && \
    chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')" || exit 1

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
