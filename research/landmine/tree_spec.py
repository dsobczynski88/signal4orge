"""Historical B4 tree fit: gradient-boosted trees plus an isotonic map.

Production training and scoring use the goldmine logistic model in
``signal4orge.model.spec``. This module keeps the frozen tree recipe for
landmine, high-mover, and other research studies.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression

from signal4orge.exceptions import Signal4orgeError
from signal4orge.model.spec import (
    PANEL_FEATURES,
    SIZE_FEATURES,
    SPLIT_DEPENDENT_SIZE_FEATURES,
    feature_columns,
    quarter_index,
    quarter_label,
)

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
    """The frozen tree model: its name, the columns it reads, and that it is calibrated."""

    name: str
    features: tuple[str, ...]
    kind: str = "hgb"
    calibrated: bool = True


def b4_spec(split_correction_validated: bool) -> ModelSpec:
    """B4 on the feature columns selected by the split-correction flag."""
    return ModelSpec(name="B4", features=feature_columns(split_correction_validated))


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
    """Fit B4 on ``train``. A calibrated spec returns the refit model and an isotonic map."""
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


__all__ = [
    "CALIBRATION_QUARTERS",
    "HGB_PARAMS",
    "METRIC_KEYS",
    "ModelSpec",
    "PANEL_FEATURES",
    "SCORE_QUARTER",
    "SIZE_FEATURES",
    "SPLIT_DEPENDENT_SIZE_FEATURES",
    "TARGET",
    "b4_spec",
    "feature_columns",
    "fit_model",
    "flag_riskiest_fifth",
    "predict",
    "quarter_index",
    "quarter_label",
]
