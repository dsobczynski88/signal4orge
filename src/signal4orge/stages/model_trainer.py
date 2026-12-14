"""Fit B4 on completed quarters and score the newest finished quarter as a holdout."""

import logging
import math

import pandas as pd
from scipy.stats import spearmanr

from signal4orge.data.frame import load_frame, split_correction_validated
from signal4orge.exceptions import Signal4orgeError
from signal4orge.model.spec import (
    METRIC_KEYS,
    SCORE_QUARTER,
    TARGET,
    b4_spec,
    fit_model,
    flag_riskiest_fifth,
    predict,
    quarter_index,
    quarter_label,
)

logger = logging.getLogger(__name__)


class ModelTrainer:
    """Fit B4 on completed quarters for the train job."""

    def __init__(self) -> None:
        """No model is fit until ``initiate_model_trainer`` runs."""
        self.artifact: dict[str, object] | None = None
        self.train_through_quarter: str | None = None
        self.holdout_quarter: str | None = None

    def initiate_model_trainer(self) -> dict[str, float]:
        """Fit on earlier completed quarters and return the newest quarter's holdout metrics.

        The returned keys are ``rank_correlation``, ``precision``, and ``median_gap``.
        The newest completed quarter is the holdout, so its mistakes stay out of the
        fit until a later run. ``2026Q3`` is never part of the fit. This stage does not
        promote a challenger and does not write ``prediction_log``.
        """
        frame = load_frame()
        train, holdout, holdout_q = completed_split(frame)
        spec = b4_spec(split_correction_validated())
        train_through = quarter_label(int(train["now_q"].max()))
        holdout_label = quarter_label(holdout_q)
        logger.info(
            "fitting B4 on %s rows through %s; holdout %s has %s rows",
            len(train),
            train_through,
            holdout_label,
            len(holdout),
        )
        model, iso = fit_model(spec, train, TARGET, holdout_q)
        scores = pd.Series(predict(model, iso, spec, holdout), index=holdout.index)
        metrics = holdout_metrics(scores, holdout)
        self.train_through_quarter = train_through
        self.holdout_quarter = holdout_label
        self.artifact = {
            "model": model,
            "iso": iso,
            "features": spec.features,
            "record": {"train_through_quarter": train_through, "holdout_quarter": holdout_label, **metrics},
        }
        logger.info("holdout %s metrics %s", holdout_label, metrics)
        return metrics

    def evaluate_models(
        self,
        holdout_metrics: dict[str, float],
        champion_metrics: dict[str, float],
    ) -> dict[str, float]:
        """Compare the holdout with the champion's recorded rank correlation and median gap.

        The result uses the same three keys as ``initiate_model_trainer``. Promotion
        remains on ``ModelRegistry``.
        """
        _require_metric_keys("holdout", holdout_metrics)
        _require_metric_keys("champion", champion_metrics)
        return {key: float(holdout_metrics[key]) for key in METRIC_KEYS}


def completed_split(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """Labeled quarters before ``2026Q3``. The newest is the holdout and the rest are the fit."""
    score_q = quarter_index(SCORE_QUARTER)
    eligible = frame["eligible"].fillna(False).astype(bool)
    labeled = frame[TARGET].notna() & frame["forward_return"].notna()
    completed = frame.loc[eligible & labeled & (frame["now_q"] < score_q)]
    if completed.empty:
        raise Signal4orgeError(f"No labeled quarters are available before {SCORE_QUARTER}.")
    holdout_q = int(completed["now_q"].max())
    holdout = completed.loc[completed["now_q"] == holdout_q].copy()
    train = completed.loc[completed["now_q"] < holdout_q].copy()
    if train.empty:
        raise Signal4orgeError(f"The only completed quarter before {SCORE_QUARTER} is the holdout, so there is nothing to fit.")
    return train, holdout, holdout_q


def holdout_metrics(scores: pd.Series, holdout: pd.DataFrame) -> dict[str, float]:
    """Three holdout numbers. Larger is a better model on that check."""
    flagged = flag_riskiest_fifth(scores).reindex(holdout.index).fillna(False).astype(bool)
    if not bool(flagged.any()) or bool(flagged.all()):
        raise Signal4orgeError("The holdout quarter could not be split into a riskiest fifth and the rest.")
    correlation = spearmanr(scores, -holdout["forward_return"]).statistic
    metrics = {
        "rank_correlation": float(correlation),
        "precision": float(holdout.loc[flagged, TARGET].astype(float).mean()),
        "median_gap": float(holdout.loc[~flagged, "forward_return"].median() - holdout.loc[flagged, "forward_return"].median()),
    }
    if not all(math.isfinite(value) for value in metrics.values()):
        raise Signal4orgeError(f"Holdout metrics are not finite: {metrics}.")
    return metrics


def _require_metric_keys(name: str, metrics: dict[str, float]) -> None:
    missing = [key for key in METRIC_KEYS if key not in metrics]
    if missing:
        raise Signal4orgeError(f"{name} metrics are missing {', '.join(missing)}.")
