.PHONY: run test lint format check clean

run:
	bash -lc 'mkdir -p logs; set -o pipefail; ./.venv/bin/uvicorn src.main:app --reload --host 0.0.0.0 --port 8000 2>&1 | tee logs/backend.log'

test:
	pytest tests/ -v --cov=src --cov-fail-under=60

lint:
	ruff check src/ tests/

format:
	ruff format src/ tests/

check: lint format test

clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type d -name .pytest_cache -exec rm -rf {} +
	find . -type d -name .ruff_cache -exec rm -rf {} +
