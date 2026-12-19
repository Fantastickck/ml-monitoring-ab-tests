import hashlib
import json
import sqlite3
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from retraining.config import Settings
from retraining.registry import promote, stage_version
from retraining.storage import active_experiment, connect


def start(settings: Settings, candidate: str) -> str:
    production = stage_version(settings, 'Production')
    if production is None or candidate != stage_version(settings, 'Staging'):
        raise ValueError('Production or Staging version is unavailable')

    with connect(settings) as db:
        db.execute('BEGIN IMMEDIATE')
        existing = active_experiment(db)

        if existing is not None:
            if existing['version_b'] == candidate:
                return str(existing['id'])
            raise ValueError('An experiment is already active')

        experiment_id = uuid4().hex
        db.execute(
            """
            INSERT INTO experiments (
                id, version_a, version_b, traffic_b, status, started_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                experiment_id,
                production,
                candidate,
                settings.traffic_b,
                'active',
                datetime.now(UTC).isoformat(),
            ),
        )

    return experiment_id


def active(settings: Settings) -> dict[str, Any] | None:
    with connect(settings) as db:
        row = active_experiment(db)

    return dict(row) if row is not None else None


def choose_arm(experiment_id: str, user_id: str, traffic_b: int) -> str:
    digest = hashlib.sha256(f'{experiment_id}:{user_id}'.encode()).digest()
    bucket = int.from_bytes(digest[:8], 'big') % 100
    return 'B' if bucket < traffic_b else 'A'


def change_traffic(settings: Settings, traffic_b: int) -> None:
    if not 0 <= traffic_b <= 100:
        raise ValueError('Traffic must be between 0 and 100')

    with connect(settings) as db:
        updated = db.execute(
            'UPDATE experiments SET traffic_b = ? WHERE status = ?',
            (traffic_b, 'active'),
        )
        if updated.rowcount != 1:
            raise ValueError('No active experiment')


def _metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {'n': 0}

    truth = np.array([row['target'] for row in rows])
    prediction = np.array([row['prediction'] for row in rows])
    scores = np.array([row['probability'] for row in rows])

    return {
        'n': len(rows),
        'accuracy': float(accuracy_score(truth, prediction)),
        'precision': float(
            precision_score(truth, prediction, zero_division=0)
        ),
        'recall': float(recall_score(truth, prediction, zero_division=0)),
        'f1': float(f1_score(truth, prediction, zero_division=0)),
        'roc_auc': float(roc_auc_score(truth, scores))
        if len(np.unique(truth)) == 2
        else None,
        'confusion_matrix': confusion_matrix(
            truth, prediction, labels=[0, 1]
        ).tolist(),
        'correct': int((truth == prediction).sum()),
        'positives': int((truth == 1).sum()),
    }


def _report(
    db: sqlite3.Connection, settings: Settings, experiment_id: str
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    experiment = db.execute(
        'SELECT * FROM experiments WHERE id = ?', (experiment_id,)
    ).fetchone()
    if experiment is None:
        raise ValueError('Unknown experiment')

    rows = [
        dict(row)
        for row in db.execute(
            'SELECT * FROM predictions WHERE experiment_id = ?',
            (experiment_id,),
        )
    ]
    groups = {}

    for arm in ('A', 'B'):
        labeled = [
            row
            for row in rows
            if row['arm'] == arm and row['target'] is not None
        ]
        groups[arm] = _metrics(labeled)

    group_a = groups['A']
    group_b = groups['B']
    all_labeled = all(row['target'] is not None for row in rows)
    enough_data = all_labeled and all(
        group['n'] >= settings.min_arm_size
        and 0 < group['positives'] < group['n']
        for group in groups.values()
    )

    p_value = None
    approved = False

    if enough_data:
        table = [
            [group_b['correct'], group_b['n'] - group_b['correct']],
            [group_a['correct'], group_a['n'] - group_a['correct']],
        ]
        p_value = float(fisher_exact(table, alternative='greater').pvalue)
        min_recall = group_a['recall'] - settings.recall_tolerance
        approved = (
            group_b['accuracy'] > group_a['accuracy']
            and p_value < settings.alpha
            and group_b['recall'] >= min_recall
        )

    result = {
        'experiment_id': experiment_id,
        'version_a': experiment['version_a'],
        'version_b': experiment['version_b'],
        'groups': groups,
        'p_value': p_value,
        'approved': approved,
        'enough_data': enough_data,
        'requests': len(rows),
        'status': experiment['status'],
    }
    return result, rows


def _save_report(
    settings: Settings, result: dict[str, Any], rows: list[dict[str, Any]]
) -> None:
    experiment_id = result['experiment_id']
    output = settings.work_dir / 'reports'
    output.mkdir(parents=True, exist_ok=True)

    (output / f'{experiment_id}.json').write_text(json.dumps(result, indent=2))
    pd.DataFrame(rows).to_csv(output / f'{experiment_id}.csv', index=False)


def evaluate(settings: Settings, experiment_id: str) -> dict[str, Any]:
    with connect(settings) as db:
        result, rows = _report(db, settings, experiment_id)
    _save_report(settings, result, rows)

    return result


def finish(settings: Settings, experiment_id: str) -> dict[str, Any]:
    with connect(settings) as db:
        # Блокируем новые заявки до фиксации решения A/B.
        db.execute('BEGIN IMMEDIATE')
        result, rows = _report(db, settings, experiment_id)

        if result['status'] == 'active' and result['enough_data']:
            if result['approved']:
                _promote_candidate(settings, result)

            status = 'promoted' if result['approved'] else 'rejected'
            db.execute(
                'UPDATE experiments SET status = ? WHERE id = ?',
                (status, experiment_id),
            )
            result['status'] = status

    _save_report(settings, result, rows)

    return result


def _promote_candidate(settings: Settings, result: dict[str, Any]) -> None:
    candidate = result['version_b']
    production = stage_version(settings, 'Production')

    if production == candidate:
        return
    if production != result['version_a']:
        raise RuntimeError('Production version changed during experiment')
    if stage_version(settings, 'Staging') != candidate:
        raise RuntimeError('Staging version changed during experiment')

    promote(settings, candidate)
