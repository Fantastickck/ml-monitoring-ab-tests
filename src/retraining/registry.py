import shutil
from typing import Any

import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from retraining.config import Settings
from retraining.data import FEATURES, TARGET, read_data


def client(settings: Settings) -> MlflowClient:
    mlflow.set_tracking_uri(settings.tracking_uri)
    return MlflowClient(tracking_uri=settings.tracking_uri)


def stage_version(settings: Settings, stage: str) -> str | None:
    registry = client(settings)
    versions = registry.search_model_versions(
        f'name = {settings.model_name!r}'
    )
    matching_versions = [
        version.version
        for version in versions
        if version.current_stage == stage
    ]
    if len(matching_versions) > 1:
        raise RuntimeError(f'Multiple versions in {stage}')

    return str(matching_versions[0]) if matching_versions else None


def register(
    settings: Settings,
    model: Any,
    source: str,
    metrics: dict[str, float],
    stage: str,
) -> str:
    registry = client(settings)
    mlflow.end_run()
    mlflow.set_experiment('model-registry')

    with mlflow.start_run() as run:
        mlflow.log_metrics(metrics)
        mlflow.log_param('training_window', source)

        if source == 'current':
            mlflow.log_artifact(
                str(settings.work_dir / 'models' / 'leaderboard.csv')
            )

        mlflow.sklearn.log_model(model, 'model')
        uri = f'runs:/{run.info.run_id}/model'

    version = str(mlflow.register_model(uri, settings.model_name).version)

    # PSI сравнивается с выборкой, на которой обучена версия модели.
    path = settings.data_dir / f'reference-{version}.csv'
    shutil.copyfile(settings.data_dir / f'{source}.csv', path)

    registry.transition_model_version_stage(
        settings.model_name, version, stage, archive_existing_versions=True
    )

    return version


def bootstrap(settings: Settings) -> str:
    production = stage_version(settings, 'Production')
    if production is not None:
        return production

    reference = read_data(settings, 'reference')
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    model.fit(reference[FEATURES], reference[TARGET])

    return register(settings, model, 'reference', {}, 'Production')


def load(settings: Settings, version: str) -> Any:
    client(settings)
    return mlflow.sklearn.load_model(
        f'models:/{settings.model_name}/{version}'
    )


def promote(settings: Settings, version: str) -> None:
    client(settings).transition_model_version_stage(
        settings.model_name,
        version,
        'Production',
        archive_existing_versions=True,
    )
