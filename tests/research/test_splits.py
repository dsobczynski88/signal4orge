import numpy as np
import pandas as pd
import pytest

from research.landmine import models
from research.landmine.splits import Fold, assert_purged, walk_forward


def _quarters(first_year: int, last_year: int, per_quarter: int = 3) -> pd.Series:
    q = np.repeat(np.arange(first_year * 4, (last_year + 1) * 4), per_quarter)
    return pd.Series(q)


def test_training_rows_end_before_the_test_year():
    now_q = _quarters(2010, 2016)
    for fold in walk_forward(now_q, (2013, 2014, 2015)):
        start = fold.test_year * 4
        assert now_q.iloc[fold.train_idx].max() == start - 1
        assert now_q.iloc[fold.test_idx].between(start, start + 3).all()
        assert set(fold.fit_idx) | set(fold.calib_idx) == set(fold.train_idx)
        assert not set(fold.fit_idx) & set(fold.calib_idx)
        assert set(now_q.iloc[fold.calib_idx]) == set(range(start - 4, start))


def test_first_train_year_is_respected():
    now_q = _quarters(2008, 2014)
    fold = next(walk_forward(now_q, (2013,), first_train_year=2010))
    assert now_q.iloc[fold.train_idx].min() == 2010 * 4


def test_assert_purged_rejects_a_leaky_fold():
    now_q = _quarters(2010, 2014)
    leaky = Fold(
        test_year=2013,
        test_start_q=2013 * 4,
        train_idx=np.flatnonzero(now_q.to_numpy() <= 2013 * 4),
        test_idx=np.flatnonzero(now_q.to_numpy() >= 2013 * 4),
        fit_idx=np.array([], dtype=int),
        calib_idx=np.array([], dtype=int),
    )
    with pytest.raises(AssertionError):
        assert_purged(leaky, now_q)


def _toy_data(rng: np.random.Generator) -> pd.DataFrame:
    now_q = _quarters(2010, 2015, per_quarter=60)
    n = len(now_q)
    x = rng.normal(size=n)
    return pd.DataFrame(
        {
            "cik": [f"{i:010d}" for i in range(n)],
            "ticker": "T",
            "now_q": now_q,
            "now_year": now_q // 4,
            "era": "x",
            "vix_regime": "x",
            "forward_return": x / 10,
            "r_clipped": x / 10,
            "volatility_30d": x + rng.normal(scale=0.5, size=n),
            "y_bottom10": (x < -1.2).astype(float),
        }
    )


@pytest.mark.parametrize("calibrated", [False, True])
def test_walk_forward_predict_never_fits_on_test_rows(monkeypatch, calibrated):
    data = _toy_data(np.random.default_rng(0))
    seen: list[int] = []
    real_fit = models._fit

    def spy(spec, frame, target):
        seen.append(int(frame["now_q"].max()))
        return real_fit(spec, frame, target)

    monkeypatch.setattr(models, "_fit", spy)
    spec = models.ModelSpec("B0", ("volatility_30d",), "logit", missing_flags=False)
    if calibrated:
        spec = models.calibrated_spec(spec)
    pred = models.walk_forward_predict(spec, data, (2013, 2014))
    fits_per_fold = 2 if calibrated else 1
    assert len(seen) == 2 * fits_per_fold
    for i, year in enumerate((2013, 2014)):
        fold_fits = seen[i * fits_per_fold : (i + 1) * fits_per_fold]
        assert max(fold_fits) < year * 4
        if calibrated:
            assert fold_fits[1] < year * 4 - 4
    assert set(pred["test_year"]) == {2013, 2014}
    assert pred["p"].between(0, 1).all()
