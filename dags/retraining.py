from datetime import datetime, timedelta
from typing import Any

from airflow.decorators import dag, task


@dag(
    schedule=None,
    start_date=datetime(2025, 1, 1),
    catchup=False,
    max_active_runs=1,
    tags=['ml'],
)
def retraining_pipeline() -> None:
    # PyCaret и MLflow загружаются в задачах, а не при чтении DAG.
    @task
    def check_drift() -> bool:
        from retraining.config import Settings
        from retraining.pipeline import drift

        return bool(drift(Settings())['detected'])

    @task.short_circuit
    def drift_exceeded(detected: bool) -> bool:
        return detected

    @task
    def automl() -> dict[str, float | str]:
        from retraining.automl import train
        from retraining.config import Settings

        return train(Settings())

    @task
    def register_model(result: dict[str, float | str]) -> str:
        from retraining.automl import register_candidate
        from retraining.config import Settings

        return register_candidate(Settings(), result)

    @task
    def start_ab(candidate: str) -> str:
        from retraining.ab import start
        from retraining.config import Settings

        return start(Settings(), candidate)

    @task(retries=2, retry_delay=timedelta(seconds=10))
    def replay_holdout(experiment_id: str) -> str:
        from retraining.config import Settings
        from retraining.pipeline import replay

        replay(Settings(), experiment_id)
        return experiment_id

    @task
    def evaluate_ab(experiment_id: str) -> dict[str, Any]:
        from retraining.ab import finish
        from retraining.config import Settings

        return finish(Settings(), experiment_id)

    gate = drift_exceeded(check_drift())
    trained = automl()
    gate >> trained

    candidate = register_model(trained)
    experiment_id = start_ab(candidate)
    completed = replay_holdout(experiment_id)
    evaluate_ab(completed)


retraining_pipeline()
