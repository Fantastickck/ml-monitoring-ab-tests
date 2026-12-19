FROM python:3.11-slim-bookworm

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir uv==0.12.23
WORKDIR /app

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    UV_PYTHON_DOWNLOADS=never UV_NO_CACHE=1 \
    AIRFLOW_HOME=/app/airflow \
    ML_WORK_DIR=/app/work \
    PYCARET_CUSTOM_LOGGING_PATH=/app/work/pycaret.log \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1


COPY pyproject.toml uv.lock ./
COPY src ./src
COPY dags ./dags

RUN uv sync --frozen --no-dev --no-editable \
    && groupadd -g 10001 app && useradd -m -u 10001 -g app app \
    && mkdir -p /app/work /app/airflow /app/mlflow \
    && chown -R app:app /app/work /app/airflow /app/mlflow

USER app
