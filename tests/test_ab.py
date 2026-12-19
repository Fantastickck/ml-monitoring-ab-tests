from pathlib import Path

import numpy as np
import pytest

from retraining.ab import choose_arm, evaluate, finish, start
from retraining.app import create_app
from retraining.config import Settings
from retraining.data import FEATURES
from retraining.storage import connect


def test_traffic_assignment() -> None:
    users = [str(i) for i in range(1000)]
    assert all(choose_arm('experiment', user, 0) == 'A' for user in users)
    assert all(choose_arm('experiment', user, 100) == 'B' for user in users)
    count = sum(choose_arm('experiment', user, 30) == 'B' for user in users)
    assert 250 < count < 350


def test_router_pins_version_and_records_outcome(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:

    class Model:
        def predict(self, frame):
            return np.ones(len(frame))

        def predict_proba(self, frame):
            return np.tile([0.1, 0.9], (len(frame), 1))

    monkeypatch.setattr(
        'retraining.ab.stage_version',
        lambda _, stage: '1' if stage == 'Production' else '2',
    )
    monkeypatch.setattr('retraining.app.load', lambda *_: Model())
    settings = Settings(_env_file=None, work_dir=tmp_path, traffic_b=100)
    experiment = start(settings, '2')

    with create_app(settings).test_client() as client:
        payload = {'user_id': 'user-1', 'features': dict.fromkeys(FEATURES, 0)}
        first = client.post('/predict', json=payload).get_json()
        assert first['arm'] == 'B' and first['version'] == '2'
        assert (
            client.post('/traffic', json={'traffic_b': 0}).status_code == 200
        )
        assert client.post('/predict', json=payload).get_json() == first

        new_payload = {**payload, 'user_id': 'user-2'}
        second = client.post('/predict', json=new_payload).get_json()
        assert second['arm'] == 'A' and second['version'] == '1'

        details = client.get(f'/experiments/{experiment}').get_json()
        assert details['traffic_b'] == 0
        assert {group['arm'] for group in details['groups']} == {'A', 'B'}

        first_id = first['request_id']
        logged = client.get(f'/requests/{first_id}').get_json()
        assert logged['version'] == '2'
        assert logged['features'] == payload['features']

        assert (
            client.post(
                '/outcome',
                json={'request_id': first['request_id'], 'target': 1},
            ).status_code
            == 200
        )
        assert (
            client.post(
                '/outcome',
                json={'request_id': first['request_id'], 'target': 0},
            ).status_code
            == 409
        )

    report = evaluate(settings, experiment)
    assert report['requests'] == 2
    assert report['groups']['B']['accuracy'] == 1
    assert not report['approved']
    with create_app(settings).test_client() as client:
        saved = client.get(f'/experiments/{experiment}/report').get_json()
        assert saved == report


@pytest.mark.parametrize(
    ('scenario', 'expected'),
    [
        ('better', 'promoted'),
        ('equal', 'rejected'),
        ('recall_loss', 'rejected'),
    ],
)
def test_promotion_requires_significance_and_recall(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
    expected: str,
) -> None:
    monkeypatch.setattr(
        'retraining.ab.stage_version',
        lambda _, stage: '1' if stage == 'Production' else '2',
    )
    promoted = []
    monkeypatch.setattr(
        'retraining.ab.promote', lambda _, version: promoted.append(version)
    )
    settings = Settings(_env_file=None, work_dir=tmp_path, min_arm_size=30)
    experiment = start(settings, '2')

    with connect(settings) as db:
        for arm in ('A', 'B'):
            for i in range(100):
                target = i % 2
                if scenario == 'recall_loss':
                    prediction = 1 if arm == 'A' else (0 if i < 20 else target)
                else:
                    correct = i < 50 or (arm == 'B' and scenario == 'better')
                    prediction = target if correct else 1 - target
                db.execute(
                    """
                    INSERT INTO predictions
                    VALUES (?, ?, ?, ?, ?, '{}', ?, ?, 'now', ?)
                """,
                    (
                        f'{arm}-{i}',
                        experiment,
                        f'{arm}-{i}',
                        arm,
                        '1' if arm == 'A' else '2',
                        prediction,
                        float(prediction),
                        target,
                    ),
                )

    report = finish(settings, experiment)
    assert report['status'] == expected
    assert promoted == (['2'] if expected == 'promoted' else [])
    if scenario == 'equal':
        assert report['p_value'] >= settings.alpha
    else:
        assert report['p_value'] < settings.alpha
