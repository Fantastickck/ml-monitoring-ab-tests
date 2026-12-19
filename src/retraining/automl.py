from pathlib import Path

import joblib
import mlflow
import pandas as pd
from pycaret.classification import ClassificationExperiment
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from retraining.config import Settings
from retraining.data import FEATURES, TARGET, read_data
from retraining.registry import register


def train(settings: Settings) -> dict[str, float | str]:
    mlflow.set_tracking_uri(settings.tracking_uri)
    current = read_data(settings, 'current')
    output = settings.work_dir / 'models'
    output.mkdir(parents=True, exist_ok=True)

    experiment = ClassificationExperiment()
    experiment.setup(
        data=current[FEATURES + [TARGET]],
        target=TARGET,
        session_id=settings.seed,
        fold=5,
        train_size=0.8,
        log_experiment=True,
        experiment_name='automl',
        log_plots=False,
        log_data=False,
        log_profile=False,
        system_log=str(output / 'pycaret.log'),
        n_jobs=1,
        html=False,
        verbose=False,
    )

    best_model = experiment.compare_models(
        include=['lr', 'rf', 'et', 'lightgbm'], sort='F1', errors='raise'
    )
    experiment.pull().to_csv(output / 'leaderboard.csv', index=True)

    validation = experiment.predict_model(
        best_model, raw_score=True, round=10, verbose=False
    )
    metrics = _validation_metrics(validation)

    # После проверки дообучаем победителя на всей current-выборке.
    final_model = experiment.finalize_model(best_model)
    path = output / 'best_model'
    experiment.save_model(final_model, str(path), verbose=False)

    return {'path': str(path.with_suffix('.pkl')), **metrics}


def _validation_metrics(validation: pd.DataFrame) -> dict[str, float]:
    truth = validation[TARGET]
    prediction = validation['prediction_label']

    return {
        'validation_accuracy': float(accuracy_score(truth, prediction)),
        'validation_f1': float(f1_score(truth, prediction)),
        'validation_precision': float(
            precision_score(truth, prediction, zero_division=0)
        ),
        'validation_recall': float(recall_score(truth, prediction)),
        'validation_roc_auc': float(
            roc_auc_score(truth, validation['prediction_score_1'])
        ),
    }


def register_candidate(
    settings: Settings, result: dict[str, float | str]
) -> str:
    f1 = float(result['validation_f1'])
    if f1 < settings.min_validation_f1:
        raise ValueError(f'Validation F1 {f1:.3f} is below threshold')

    # Загружаем локальный артефакт, созданный в train.
    model = joblib.load(Path(str(result['path'])))  # noqa: S301
    metrics = {
        key: float(value)
        for key, value in result.items()
        if key.startswith('validation_')
    }

    return register(settings, model, 'current', metrics, 'Staging')
