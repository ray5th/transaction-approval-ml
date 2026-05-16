.PHONY: data nlp etl train evaluate serve drift test lint clean

# ── Data ──────────────────────────────────────────────────────────────────────
data:
	python scripts/generate_data.py --n-samples 500000 --seed 42

# ── NLP Artifacts ─────────────────────────────────────────────────────────────
nlp:
	python scripts/fit_nlp_artifacts.py

# ── ETL Pipeline ──────────────────────────────────────────────────────────────
etl:
	python scripts/run_etl.py

# ── Model Training ────────────────────────────────────────────────────────────
train:
	python scripts/run_training.py

# ── Evaluation ────────────────────────────────────────────────────────────────
evaluate:
	python scripts/run_evaluation.py

# ── FastAPI Server ────────────────────────────────────────────────────────────
serve:
	uvicorn src.serving.app:app --host 0.0.0.0 --port 8000 --reload

# ── Drift Detection ───────────────────────────────────────────────────────────
drift:
	python scripts/run_drift_check.py

# ── Tests ─────────────────────────────────────────────────────────────────────
test:
	pytest tests/ -v --tb=short

test-unit:
	pytest tests/unit/ -v --tb=short

test-integration:
	pytest tests/integration/ -v --tb=short

test-cov:
	pytest tests/ --cov=src --cov-report=term-missing

# ── Code Quality ──────────────────────────────────────────────────────────────
lint:
	ruff check src/ tests/

# ── Full Pipeline ─────────────────────────────────────────────────────────────
pipeline: data nlp etl train evaluate

# ── Docker ────────────────────────────────────────────────────────────────────
docker-up:
	docker-compose up --build -d

docker-down:
	docker-compose down

# ── Clean ─────────────────────────────────────────────────────────────────────
clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete 2>/dev/null || true
