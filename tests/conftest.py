import os
from pathlib import Path

os.environ.setdefault(
    'AIRFLOW_HOME', str(Path(__file__).parents[1] / 'work' / 'airflow-tests')
)
