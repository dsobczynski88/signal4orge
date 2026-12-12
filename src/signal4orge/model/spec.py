"""Frozen B4 model: gradient-boosted trees plus an isotonic map.

The feature list and tree settings are the ones the landmine study froze.
This module does not read files and does not import the study.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression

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

TARGET = "y_bottom10"
SCORE_QUARTER = "2026Q3"
CALIBRATION_QUARTERS = 4
METRIC_KEYS = ("rank_correlation", "precision", "median_gap")
HGB_PARAMS = {
    "max_iter": 300,
    "learning_rate": 0.05,
    "max_leaf_nodes": 31,
    "min_samples_leaf": 200,
    "l2_regularization": 1.0,
    "random_state": 0,
}


@dataclass(frozen=True)
class ModelSpec:
    """The frozen model: its name, the columns it reads, and that it is calibrated."""

    name: str
    features: tuple[str, ...]
    kind: str = "hgb"
    calibrated: bool = True


def feature_columns(split_correction_validated: bool) -> tuple[str, ...]:
    """Panel features plus size features. Drop split-dependent size features when the correction failed."""
    if split_correction_validated:
        size = SIZE_FEATURES
    else:
        size = tuple(name for name in SIZE_FEATURES if name not in SPLIT_DEPENDENT_SIZE_FEATURES)
    return PANEL_FEATURES + size


def b4_spec(split_correction_validated: bool) -> ModelSpec:
    """B4 on the feature columns selected by the split-correction flag."""
    return ModelSpec(name="B4", features=feature_columns(split_correction_validated))


def quarter_index(label: str) -> int:
    """Turn ``2026Q3`` into the study's quarter index, ``year * 4 + (quarter - 1)``."""
    year, quarter = label.split("Q")
    return int(year) * 4 + (int(quarter) - 1)


def quarter_label(quarter_id: int) -> str:
    """Turn a quarter index back into ``2026Q3``."""
    return f"{quarter_id // 4}Q{quarter_id % 4 + 1}"


def flag_riskiest_fifth(scores: pd.Series) -> pd.Series:
    """True for the highest fifth of scores in this set. A higher score is a weaker name."""
    return scores.rank(method="average", pct=True) > 0.8


def _fit(spec: ModelSpec, frame: pd.DataFrame, target: str) -> HistGradientBoostingClassifier:
    model = HistGradientBoostingClassifier(**HGB_PARAMS)
    model.fit(frame[list(spec.features)], frame[target].astype(int))
    return model


def _proba(model: HistGradientBoostingClassifier, spec: ModelSpec, frame: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(frame[list(spec.features)])[:, 1]


def fit_model(
    spec: ModelSpec, train: pd.DataFrame, target: str, test_start_q: int
) -> tuple[HistGradientBoostingClassifier, IsotonicRegression | None]:
    """Fit B4 on ``train``. A calibrated spec returns the refit model and an isotonic map.

    ``test_start_q`` is the first quarter being held out. The map is fit on the last
    four training quarters, using scores from a model that has not seen those quarters.
    The returned model is then refit on all of ``train``.
    """
    if spec.kind != "hgb":
        raise Signal4orgeError(f"B4 is a gradient-boosted tree model, not {spec.kind!r}.")
    model = _fit(spec, train, target)
    if not spec.calibrated:
        return model, None
    calib_mask = train["now_q"] >= test_start_q - CALIBRATION_QUARTERS
    if not bool(calib_mask.any()) or not bool((~calib_mask).any()):
        raise Signal4orgeError(
            "Calibration needs labeled rows both inside and before the last 4 training quarters."
        )
    early = _fit(spec, train.loc[~calib_mask], target)
    raw = _proba(early, spec, train.loc[calib_mask])
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    iso.fit(raw, train.loc[calib_mask, target].astype(int))
    return model, iso


def predict(
    model: HistGradientBoostingClassifier,
    iso: IsotonicRegression | None,
    spec: ModelSpec,
    frame: pd.DataFrame,
) -> np.ndarray:
    """Probability of landing in the worst 10% of the quarter. The isotonic map rescales it when present."""
    scores = _proba(model, spec, frame)
    if iso is None:
        return scores
    return iso.predict(scores)
