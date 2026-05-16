# Stage 1: build dependencies
FROM python:3.11-slim AS builder

WORKDIR /app
COPY pyproject.toml .

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir \
        "fastapi>=0.110" \
        "uvicorn[standard]>=0.29" \
        "httpx>=0.27" \
        "xgboost>=2.0" \
        "scikit-learn>=1.4" \
        "sentence-transformers>=2.7" \
        "numpy>=1.26" \
        "pandas>=2.1" \
        "scipy>=1.12" \
        "joblib>=1.3" \
        "pydantic>=2.6" \
        "pyyaml>=6.0" \
        "python-dotenv>=1.0"

# Stage 2: runtime image
FROM python:3.11-slim AS runtime

WORKDIR /app

COPY --from=builder /usr/local/lib/python3.11 /usr/local/lib/python3.11
COPY --from=builder /usr/local/bin /usr/local/bin

COPY src/ ./src/
COPY configs/ ./configs/

EXPOSE 8000

ENV PYTHONPATH=/app
ENV MODEL_ARTIFACTS_DIR=/app/artifacts

CMD ["uvicorn", "src.serving.app:app", "--host", "0.0.0.0", "--port", "8000"]
