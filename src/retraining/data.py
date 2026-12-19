from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

from retraining.config import Settings

FEATURES = [f'pixel_{index}' for index in range(64)]
TARGET = 'target'


def prepare(settings: Settings) -> None:
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        name: settings.data_dir / f'{name}.csv'
        for name in ('reference', 'current', 'holdout')
    }
    if all(path.exists() for path in paths.values()):
        return

    digits = load_digits()
    frame = pd.DataFrame(digits.data, columns=FEATURES)
    frame[TARGET] = (digits.target % 2).astype(int)
    frame['record_id'] = frame.index.astype(str)
    frame['brightness'] = frame[FEATURES].mean(axis=1)

    reference_parts = []
    shifted_parts = []

    # Разделение внутри класса сохраняет метки и создаёт сдвиг яркости.
    for _, group in frame.groupby(TARGET):
        ordered = group.sort_values('brightness', kind='stable')
        middle = len(ordered) // 2
        reference_parts.append(ordered.iloc[:middle])
        shifted_parts.append(ordered.iloc[middle:])

    reference = pd.concat(reference_parts)
    shifted = pd.concat(shifted_parts)
    current, holdout = train_test_split(
        shifted,
        test_size=0.4,
        stratify=shifted[TARGET],
        random_state=settings.seed,
    )

    splits = {'reference': reference, 'current': current, 'holdout': holdout}
    for name, split in splits.items():
        split.to_csv(paths[name], index=False)


def read_data(settings: Settings, name: str) -> pd.DataFrame:
    frame = pd.read_csv(
        settings.data_dir / f'{name}.csv', dtype={'record_id': str}
    )

    required = {'record_id', TARGET, *FEATURES}
    if frame.empty or not required.issubset(frame.columns):
        raise ValueError(f'Invalid dataset: {name}')

    identifiers = frame['record_id']
    if identifiers.isna().any() or identifiers.duplicated().any():
        raise ValueError(f'Invalid record IDs: {name}')

    pixels = frame[FEATURES].to_numpy(dtype=float)
    if (
        not np.isfinite(pixels).all()
        or (pixels < 0).any()
        or (pixels > 16).any()
    ):
        raise ValueError(f'Invalid pixels: {name}')
    if not frame[TARGET].isin([0, 1]).all():
        raise ValueError(f'Invalid target: {name}')

    frame[FEATURES] = pixels
    frame['brightness'] = pixels.mean(axis=1)
    return frame


def psi(reference: pd.Series[float], current: pd.Series[float]) -> float:
    """PSI по интервалам эталона со сглаживанием нулевых частот."""
    quantiles = np.unique(np.quantile(reference, np.arange(0.1, 1, 0.1)))
    if len(quantiles) == 1:
        # Отдельный интервал для постоянного значения в эталоне.
        quantiles = np.r_[quantiles, np.nextafter(quantiles[0], np.inf)]
    edges = np.r_[-np.inf, quantiles, np.inf]
    reference_share = np.maximum(
        np.histogram(reference, edges)[0] / len(reference), 1e-6
    )
    current_share = np.maximum(
        np.histogram(current, edges)[0] / len(current), 1e-6
    )
    reference_share /= reference_share.sum()
    current_share /= current_share.sum()

    return float(
        np.sum(
            (current_share - reference_share)
            * np.log(current_share / reference_share)
        )
    )
