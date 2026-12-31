"""Goldmine logistic model: L1 logistic regression after clip, fill, and scale.

The feature list is the 39 goldmine inputs. Training adds one-hot Yahoo sector.
Clip bounds, medians, and scales are fit on the training rows only. This module
does not read files and does not import the study.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from signal4orge.exceptions import Signal4orgeError

PANEL_FEATURES = (
    "dist_52w_high_pct",
    "price_sma200_ratio",
    "rel_volume_30d",
    "price_3m_change_pct",
    "beta",
    "volatility_30d",
    "vix_level",
    "ret_1m",
    "mom_12_1",
    "idio_vol",
    "filing_return",
    "net_profit_margin",
    "net_profit_margin_post",
    "rev_accel_pct",
    "gross_margin",
    "operating_margin",
    "yoy_revenue_growth",
    "yoy_ni_growth",
    "roa",
    "accruals",
    "debt_to_assets",
    "book_to_market",
    "earnings_yield",
    "filing_delay_days",
    "n_gaap_tags_present",
    "filing_form_10q",
    "filing_form_10k",
    "filing_form_20f",
    "filing_form_40f",
)
SIZE_FEATURES = (
    "log_dollar_volume_30d",
    "log_dollar_volume_60d",
    "log_dollar_volume_120d",
    "log_amihud_60d",
    "zero_volume_share_60d",
    "dollar_volume_trend_60d",
    "log_market_cap",
    "log_price",
    "price_under_5",
    "turnover_60d",
)
SPLIT_DEPENDENT_SIZE_FEATURES = ("log_market_cap", "log_price", "price_under_5", "turnover_60d")

TARGET = "y_goldmine"
METRIC_KEYS = ("auc", "flag_hit", "median_gap")
LOGIT_PARAMS = {
    "C": 0.2,
    "l1_ratio": 1.0,
    "solver": "saga",
    "max_iter": 2000,
    "random_state": 0,
}


class ClipImputeScale(BaseEstimator, TransformerMixin):
    """Clip at the training 1st/99th percentiles, fill with the training median, standardize.

    With ``missing_flags`` the output also carries one 0/1 column per input saying the
    value was missing.
    """

    def __init__(self, missing_flags: bool = True) -> None:
        self.missing_flags = missing_flags

    def fit(self, X, y=None):
        x = np.asarray(X, dtype=float)
        self.lo_ = np.nanpercentile(x, 1, axis=0)
        self.hi_ = np.nanpercentile(x, 99, axis=0)
        clipped = np.clip(x, self.lo_, self.hi_)
        self.median_ = np.nanmedian(clipped, axis=0)
        self.median_ = np.where(np.isnan(self.median_), 0.0, self.median_)
        self.lo_ = np.where(np.isnan(self.lo_), 0.0, self.lo_)
        self.hi_ = np.where(np.isnan(self.hi_), 0.0, self.hi_)
        filled = np.where(np.isnan(clipped), self.median_, clipped)
        self.mean_ = filled.mean(axis=0)
        self.std_ = filled.std(axis=0)
        self.std_[self.std_ == 0] = 1.0
        return self

    def transform(self, X):
        x = np.asarray(X, dtype=float)
        missing = np.isnan(x)
        clipped = np.clip(x, self.lo_, self.hi_)
        filled = np.where(missing, self.median_, clipped)
        scaled = (filled - self.mean_) / self.std_
        if self.missing_flags:
            return np.hstack([scaled, missing.astype(float)])
        return scaled


@dataclass(frozen=True)
class ModelSpec:
    """The goldmine logistic model: its name and the columns it reads."""

    name: str
    features: tuple[str, ...]
    kind: str = "logit"
    calibrated: bool = False
    missing_flags: bool = True


def feature_columns(split_correction_validated: bool) -> tuple[str, ...]:
    """Panel features plus size features. Drop split-dependent size features when the correction failed."""
    if split_correction_validated:
        size = SIZE_FEATURES
    else:
        size = tuple(name for name in SIZE_FEATURES if name not in SPLIT_DEPENDENT_SIZE_FEATURES)
    return PANEL_FEATURES + size


def goldmine_logit_spec(features: tuple[str, ...]) -> ModelSpec:
    """L1 logistic regression on the goldmine inputs."""
    return ModelSpec(name="goldmine-logit-l1", features=tuple(features))


def quarter_index(label: str) -> int:
    """Turn ``2026Q3`` into the study's quarter index, ``year * 4 + (quarter - 1)``."""
    year, quarter = label.split("Q")
    return int(year) * 4 + (int(quarter) - 1)


def quarter_label(quarter_id: int) -> str:
    """Turn a quarter index back into ``2026Q3``."""
    return f"{quarter_id // 4}Q{quarter_id % 4 + 1}"


def flag_goldmine(scores: pd.Series) -> pd.Series:
    """True for the highest score tenth. A score sitting exactly on 0.90 stays unflagged."""
    return scores.rank(method="average", pct=True) > 0.9


def make_estimator(spec: ModelSpec) -> Pipeline:
    """Clip-impute-scale, then L1 logistic regression."""
    if spec.kind != "logit":
        raise Signal4orgeError(f"The goldmine model is logistic regression, not {spec.kind!r}.")
    return Pipeline(
        [
            ("prep", ClipImputeScale(missing_flags=spec.missing_flags)),
            ("logit", LogisticRegression(**LOGIT_PARAMS)),
        ]
    )


def fit_model(spec: ModelSpec, train: pd.DataFrame, target: str, test_start_q: int | None = None) -> Pipeline:
    """Fit the goldmine logistic pipeline on ``train``.

    ``test_start_q`` is accepted so walk-forward callers can keep the same signature.
    The logistic score is uncalibrated.
    """
    del test_start_q
    missing = [name for name in spec.features if name not in train.columns]
    if missing:
        raise Signal4orgeError(f"Training rows are missing {', '.join(missing)}.")
    model = make_estimator(spec)
    model.fit(train[list(spec.features)], train[target].astype(int))
    return model


def predict(model: Pipeline, spec: ModelSpec, frame: pd.DataFrame) -> np.ndarray:
    """Uncalibrated probability of a top-tenth goldmine finish."""
    missing = [name for name in spec.features if name not in frame.columns]
    if missing:
        raise Signal4orgeError(f"Score rows are missing {', '.join(missing)}.")
    return model.predict_proba(frame[list(spec.features)])[:, 1]
