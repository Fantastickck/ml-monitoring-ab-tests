import json
import logging
from typing import Any

import requests

from retraining.ab import active
from retraining.config import Settings
from retraining.data import FEATURES, TARGET, prepare, psi, read_data
from retraining.registry import bootstrap

LOGGER = logging.getLogger(__name__)


def drift(settings: Settings) -> dict[str, Any]:
    if active(settings):
        raise ValueError('Finish the active experiment before retraining')

    prepare(settings)
    current = read_data(settings, 'current')
    holdout = read_data(settings, 'holdout')

    holdout_ids = set(holdout['record_id'])
    initial = read_data(settings, 'reference')
    if holdout_ids & (set(current['record_id']) | set(initial['record_id'])):
        raise ValueError('Training data overlaps A/B holdout')

    version = bootstrap(settings)
    reference = read_data(settings, f'reference-{version}')
    if holdout_ids & set(reference['record_id']):
        raise ValueError('Production training data overlaps A/B holdout')

    score = psi(reference['brightness'], current['brightness'])
    result = {
        'version': version,
        'psi': score,
        'threshold': settings.psi_threshold,
        'detected': score > settings.psi_threshold,
    }

    LOGGER.info(
        'PSI=%.6f, threshold=%.6f, version=%s, drift=%s',
        score,
        settings.psi_threshold,
        version,
        result['detected'],
    )

    settings.work_dir.mkdir(parents=True, exist_ok=True)
    (settings.work_dir / 'drift.json').write_text(json.dumps(result, indent=2))

    return result


def replay(settings: Settings, experiment_id: str) -> int:
    experiment = active(settings)
    if experiment is None or experiment['id'] != experiment_id:
        raise ValueError('Experiment is not active')

    holdout = read_data(settings, 'holdout')

    with requests.Session() as session:
        for row in holdout.to_dict(orient='records'):
            response = session.post(
                f'{settings.router_url}/predict',
                timeout=(5, 120),
                json={
                    'user_id': str(row['record_id']),
                    'features': {name: row[name] for name in FEATURES},
                },
            )
            response.raise_for_status()

            outcome = session.post(
                f'{settings.router_url}/outcome',
                timeout=30,
                json={
                    'request_id': response.json()['request_id'],
                    'target': int(row[TARGET]),
                },
            )
            outcome.raise_for_status()

    return len(holdout)
