# Переобучение модели и A/B-тестирование

Python 3.11, uv, Airflow, PyCaret, MLflow, Flask, SQLite.
Классификация чётности цифр на sklearn digits.

```mermaid
flowchart LR
    D[Reference / current] --> K{PSI > 0.2?}
    K -->|Да| T[PyCaret AutoML]
    K -->|Нет| S[Пропуск]
    T --> M[MLflow Staging]
    M --> R[Flask A/B]
    P[MLflow Production] --> R
    H[Holdout] --> R
    R --> L[SQLite: прогнозы и исходы]
    L --> E{Accuracy, recall, p-value}
    E -->|Успех| P
```

## Запуск

```bash
cp -n .env.example .env
docker compose up --build -d
```

- Airflow: http://localhost:8080, `admin`, пароль из `.env`.
- MLflow: http://localhost:5000.
- Flask: http://localhost:8000.

В Airflow включить `retraining_pipeline` и нажать Trigger DAG.
[Пошаговая проверка](docs/verification.md), [план эксперимента](docs/experiment.md),
[результаты контрольного прогона](docs/results.md).

```bash
docker compose down
```

Для разработки: `uv sync --frozen`, `uv run pre-commit install`, `make check`.
