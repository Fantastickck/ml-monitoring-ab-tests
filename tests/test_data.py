from pathlib import Path

import pandas as pd
import pytest

from retraining.config import Settings
from retraining.data import prepare, psi, read_data


def test_data_split_and_drift(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, work_dir=tmp_path)
    prepare(settings)

    reference, current, holdout = (
        read_data(settings, name)
        for name in ('reference', 'current', 'holdout')
    )
    ids = [set(frame.record_id) for frame in (reference, current, holdout)]
    assert sum(map(len, ids)) == len(set.union(*ids)) == 1797
    assert (
        psi(reference.brightness, current.brightness) > settings.psi_threshold
    )
    assert psi(reference.brightness, reference.brightness) == pytest.approx(0)


def test_psi_handles_constant_reference() -> None:
    original = pd.Series([1.0] * 100)
    assert psi(original, original) == pytest.approx(0)
    assert psi(original, original + 10) > 0.2


def test_reject_duplicate_records(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, work_dir=tmp_path)
    prepare(settings)

    current = read_data(settings, 'current')
    duplicate = pd.concat([current, current.iloc[:1]])
    duplicate.to_csv(settings.data_dir / 'current.csv', index=False)

    with pytest.raises(ValueError, match='Invalid record IDs'):
        read_data(settings, 'current')
