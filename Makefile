.PHONY: install lint format test check requirements up down

install:
	uv sync --frozen
	uv run pre-commit install

lint:
	uv run --frozen ruff check src dags tests
	uv run --frozen ruff format --check src dags tests
	uv run --frozen mypy src

format:
	uv run --frozen ruff check --fix src dags tests
	uv run --frozen ruff format src dags tests

test:
	uv run --frozen pytest

check: lint test

requirements:
	uv export --frozen --no-dev --no-emit-project --no-header -o requirements.txt

up:
	docker compose up --build -d

down:
	docker compose down
