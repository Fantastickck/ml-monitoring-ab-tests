import json
import math
from collections.abc import Callable
from datetime import UTC, datetime
from functools import lru_cache
from typing import Any
from uuid import uuid4

import pandas as pd
from flask import Flask, jsonify, request
from werkzeug.wrappers import Response

from retraining.ab import active, change_traffic, choose_arm
from retraining.config import Settings
from retraining.data import FEATURES
from retraining.registry import load, stage_version
from retraining.storage import active_experiment, connect

PredictionResponse = tuple[dict[str, Any], int]


def _valid_pixels(features: dict[str, Any]) -> bool:
    return all(
        type(value) in (int, float)
        and 0 <= value <= 16
        and math.isfinite(value)
        for value in features.values()
    )


def _route_prediction(
    settings: Settings,
    get_model: Callable[[str], Any],
    user_id: str,
    features: dict[str, Any],
) -> PredictionResponse:
    serialized = json.dumps(features, sort_keys=True)

    with connect(settings) as db:
        # Смена доли трафика и завершение теста ждут фиксации прогноза.
        db.execute('BEGIN IMMEDIATE')
        experiment = active_experiment(db)
        experiment_id = experiment['id'] if experiment is not None else None

        if experiment is not None:
            existing = db.execute(
                'SELECT * FROM predictions '
                'WHERE experiment_id = ? AND user_id = ?',
                (experiment_id, user_id),
            ).fetchone()

            if existing is not None:
                if existing['features'] != serialized:
                    return {'error': 'user_id already used'}, 409

                result = {
                    key: existing[key]
                    for key in (
                        'request_id',
                        'arm',
                        'version',
                        'prediction',
                        'probability',
                    )
                }
                return result, 200

            arm = choose_arm(
                str(experiment['id']), user_id, experiment['traffic_b']
            )
            version = experiment[f'version_{arm.lower()}']
        else:
            arm = 'A'
            version = stage_version(settings, 'Production')

        if version is None:
            return {'error': 'No deployed model'}, 503

        frame = pd.DataFrame([features], columns=FEATURES)
        model = get_model(version)
        prediction = int(model.predict(frame)[0])
        probability = float(model.predict_proba(frame)[0, 1])
        request_id = uuid4().hex

        db.execute(
            """
            INSERT INTO predictions (
                request_id, experiment_id, user_id, arm, version,
                features, prediction, probability, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                request_id,
                experiment_id,
                user_id,
                arm,
                version,
                serialized,
                prediction,
                probability,
                datetime.now(UTC).isoformat(),
            ),
        )

    return {
        'request_id': request_id,
        'arm': arm,
        'version': version,
        'prediction': prediction,
        'probability': probability,
    }, 200


def create_app(settings: Settings | None = None) -> Flask:
    config = settings or Settings()
    app = Flask(__name__)

    @lru_cache(maxsize=4)
    def get_model(version: str) -> Any:
        return load(config, version)

    @app.get('/health')
    def health() -> dict[str, str]:
        return {'status': 'ok'}

    @app.get('/experiment')
    def experiment() -> Response:
        return jsonify(active(config))

    @app.get('/experiments/<experiment_id>')
    def experiment_details(
        experiment_id: str,
    ) -> Response | tuple[Response, int]:
        with connect(config) as db:
            record = db.execute(
                'SELECT * FROM experiments WHERE id = ?', (experiment_id,)
            ).fetchone()
            if record is None:
                return jsonify(error='Unknown experiment'), 404

            counts = db.execute(
                'SELECT arm, COUNT(*) AS requests, COUNT(target) AS labeled '
                'FROM predictions WHERE experiment_id = ? GROUP BY arm',
                (experiment_id,),
            ).fetchall()

        return jsonify(
            {**dict(record), 'groups': [dict(row) for row in counts]}
        )

    @app.get('/experiments/<experiment_id>/report')
    def report(experiment_id: str) -> Response | tuple[Response, int]:
        with connect(config) as db:
            record = db.execute(
                'SELECT id FROM experiments WHERE id = ?', (experiment_id,)
            ).fetchone()
        if record is None:
            return jsonify(error='Unknown experiment'), 404

        path = config.work_dir / 'reports' / f'{record["id"]}.json'
        if not path.is_file():
            return jsonify(error='Report is not available yet'), 404

        return jsonify(json.loads(path.read_text(encoding='utf-8')))

    @app.get('/requests/<request_id>')
    def request_details(request_id: str) -> Response | tuple[Response, int]:
        with connect(config) as db:
            row = db.execute(
                'SELECT * FROM predictions WHERE request_id = ?', (request_id,)
            ).fetchone()
        if row is None:
            return jsonify(error='Unknown request'), 404

        result = dict(row)
        result['features'] = json.loads(result.pop('features'))
        return Response(json.dumps(result), mimetype='application/json')

    @app.post('/traffic')
    def traffic() -> tuple[Response, int] | Response:
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify(error='Expected a JSON object'), 400

        weight = data.get('traffic_b')
        if type(weight) is not int or not 0 <= weight <= 100:
            return jsonify(
                error='traffic_b must be an integer from 0 to 100'
            ), 400

        try:
            change_traffic(config, weight)
        except ValueError as error:
            return jsonify(error=str(error)), 409

        return jsonify(traffic_b=weight)

    @app.post('/predict')
    def predict() -> tuple[Response, int]:
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify(error='Expected a JSON object'), 400

        user_id = data.get('user_id')
        if not isinstance(user_id, str) or not user_id or len(user_id) > 128:
            return jsonify(error='Invalid user_id'), 400

        features = data.get('features')
        if not isinstance(features, dict) or set(features) != set(FEATURES):
            return jsonify(error='Expected 64 pixel features'), 400
        if not _valid_pixels(features):
            return jsonify(
                error='Pixel values must be finite numbers in [0, 16]'
            ), 400

        result, status = _route_prediction(
            config, get_model, user_id, features
        )
        return jsonify(result), status

    @app.post('/outcome')
    def outcome() -> tuple[Response, int] | Response:
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify(error='Expected a JSON object'), 400

        request_id = data.get('request_id')
        if not isinstance(request_id, str) or not request_id:
            return jsonify(error='Invalid request_id'), 400

        target = data.get('target')
        if type(target) is not int or target not in (0, 1):
            return jsonify(error='target must be 0 or 1'), 400

        with connect(config) as db:
            result = db.execute(
                """
                UPDATE predictions
                SET target = ?
                WHERE request_id = ? AND (target IS NULL OR target = ?)
                """,
                (target, request_id, target),
            )
            if result.rowcount != 1:
                return jsonify(
                    error='Unknown request or conflicting outcome'
                ), 409

        return jsonify(status='ok')

    return app
