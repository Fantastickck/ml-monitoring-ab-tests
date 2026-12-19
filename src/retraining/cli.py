import argparse
import json

from retraining.ab import active, evaluate, finish
from retraining.config import Settings
from retraining.pipeline import drift, replay


def main() -> None:
    parser = argparse.ArgumentParser(description='Проверка дрифта и A/B-теста')
    parser.add_argument(
        'command', choices=['drift', 'replay', 'report', 'finish']
    )
    parser.add_argument('--experiment')
    args = parser.parse_args()
    settings = Settings()

    if args.command == 'drift':
        result = drift(settings)
    else:
        current = active(settings)
        experiment_id = args.experiment or (current['id'] if current else None)
        if experiment_id is None:
            parser.error('Specify --experiment or start an experiment')

        if args.command == 'replay':
            result = {'requests': replay(settings, experiment_id)}
        elif args.command == 'finish':
            result = finish(settings, experiment_id)
        else:
            result = evaluate(settings, experiment_id)

    print(json.dumps(result, indent=2, ensure_ascii=False))
