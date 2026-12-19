from pathlib import Path

from airflow.models import DagBag


def test_dag_import_and_drift_gate() -> None:
    folder = Path(__file__).parents[1] / 'dags'
    bag = DagBag(dag_folder=str(folder), include_examples=False)
    assert not bag.import_errors
    dag = bag.dags['retraining_pipeline']
    assert dag.get_task('automl').upstream_task_ids == {'drift_exceeded'}
    assert dag.get_task('evaluate_ab').upstream_task_ids == {'replay_holdout'}
