FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    GESTUREOPS_MODEL_PATH=/app/artifacts/best_model.pt

WORKDIR /app

# Install CPU-only PyTorch and lightweight serving dependencies
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir fastapi "uvicorn[standard]" pydantic numpy pandas pyyaml

COPY api/ ./api/
COPY src/__init__.py ./src/__init__.py
COPY src/vision/__init__.py ./src/vision/__init__.py
COPY src/vision/landmarks.py ./src/vision/landmarks.py
COPY src/data/__init__.py ./src/data/__init__.py
COPY src/data/collect.py ./src/data/collect.py
COPY src/data/validate.py ./src/data/validate.py
COPY src/models/__init__.py ./src/models/__init__.py
COPY src/models/classifier.py ./src/models/classifier.py
COPY src/pipelines/ ./src/pipelines/
COPY src/monitoring/ ./src/monitoring/
COPY src/serving/ ./src/serving/
COPY configs/ ./configs/
COPY artifacts/ ./artifacts/

RUN useradd --create-home --shell /bin/bash appuser && \
    chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')" || exit 1

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
