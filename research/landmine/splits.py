"""Expanding walk-forward folds by nowcast year, with the label horizon purged.

A row's label is known only after its nowcast quarter ends. Every TimePoint A falls
inside its own nowcast quarter, so a training row is allowed for test year ``Y`` only
when its nowcast quarter is earlier than ``Y`` Q1. Its horizon then ended before the
first test row's TimePoint A.
"""

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import pandas as pd

from research.landmine import config


@dataclass(frozen=True)
class Fold:
    test_year: int
    test_start_q: int
    train_idx: np.ndarray
    test_idx: np.ndarray
    fit_idx: np.ndarray
    calib_idx: np.ndarray


def walk_forward(
    now_q: pd.Series,
    test_years: tuple[int, ...],
    first_train_year: int = config.FIRST_TRAIN_YEAR,
    calibration_quarters: int = config.CALIBRATION_QUARTERS,
) -> Iterator[Fold]:
    """Yield one fold per test year, as positional indices into ``now_q``.

    ``fit_idx`` and ``calib_idx`` split the training rows: the last
    ``calibration_quarters`` training quarters fit the probability calibration, and the
    quarters before them fit the model whose predictions it calibrates.
    """
    q = now_q.to_numpy()
    for year in test_years:
        start = year * 4
        train = (q >= first_train_year * 4) & (q < start)
        test = (q >= start) & (q < start + 4)
        calib = train & (q >= start - calibration_quarters)
        fold = Fold(
            test_year=year,
            test_start_q=start,
            train_idx=np.flatnonzero(train),
            test_idx=np.flatnonzero(test),
            fit_idx=np.flatnonzero(train & ~calib),
            calib_idx=np.flatnonzero(calib),
        )
        assert_purged(fold, now_q)
        yield fold


def assert_purged(fold: Fold, now_q: pd.Series) -> None:
    """Raise if any training row's horizon could end on or after the first test quarter."""
    q = now_q.to_numpy()
    if len(fold.train_idx) and q[fold.train_idx].max() >= fold.test_start_q:
        raise AssertionError(f"training row in or after test quarter for {fold.test_year}")
    if len(fold.test_idx) and q[fold.test_idx].min() < fold.test_start_q:
        raise AssertionError(f"test row before the test window for {fold.test_year}")
