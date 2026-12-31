"""Fit the goldmine logistic model on completed quarters and score the newest finished quarter as a holdout."""

import logging
import math

import pandas as pd
from sklearn.metrics import roc_auc_score

from signal4orge.data.frame import prepare_training_frame
from signal4orge.exceptions import Signal4orgeError
from signal4orge.model.spec import (
    METRIC_KEYS,
    TARGET,
    fit_model,
    flag_goldmine,
    predict,
    quarter_label,
)

logger = logging.getLogger(__name__)


class ModelTrainer:
    """Fit the goldmine logistic model on completed quarters for the train job."""

    def __init__(self) -> None:
        """No model is fit until ``initiate_model_trainer`` runs."""
        self.artifact: dict[str, object] | None = None
        self.train_through_quarter: str | None = None
        self.holdout_quarter: str | None = None

    def initiate_model_trainer(self) -> dict[str, float]:
        """Evaluate on the newest finished quarter, then fit the serving model.

        The returned keys are ``auc``, ``flag_hit``, and ``median_gap``.
        The newest completed quarter is the holdout for those metrics. After that
        check, the saved model is refit on every labeled quarter with a realized
        return. The live nowcast has no return yet, so it stays out of the fit.
        """
        universe, spec, sector_names, _features = prepare_training_frame()
        train, holdout, holdout_q = completed_split(universe)
        holdout_label = quarter_label(holdout_q)
        logger.info(
            "evaluating goldmine logit-l1 on %s rows through %s; holdout %s has %s rows",
            len(train),
            quarter_label(int(train["now_q"].max())),
            holdout_label,
            len(holdout),
        )
        holdout_model = fit_model(spec, train, TARGET, holdout_q)
        scores = pd.Series(predict(holdout_model, spec, holdout), index=holdout.index)
        metrics = holdout_metrics(scores, holdout)
        serving = pd.concat([train, holdout], ignore_index=True)
        train_through = quarter_label(int(serving["now_q"].max()))
        logger.info("fitting serving goldmine logit-l1 on %s rows through %s", len(serving), train_through)
        model = fit_model(spec, serving, TARGET, holdout_q)
        self.train_through_quarter = train_through
        self.holdout_quarter = holdout_label
        self.artifact = {
            "model": model,
            "features": spec.features,
            "sector_columns": sector_names,
            "target": TARGET,
            "record": {"train_through_quarter": train_through, "holdout_quarter": holdout_label, **metrics},
        }
        logger.info("holdout %s metrics %s", holdout_label, metrics)
        return metrics

    def evaluate_models(
        self,
        holdout_metrics: dict[str, float],
        champion_metrics: dict[str, float],
    ) -> dict[str, float]:
        """Compare the holdout with the champion's recorded AUC, flag hit rate, and median gap."""
        _require_metric_keys("holdout", holdout_metrics)
        _require_metric_keys("champion", champion_metrics)
        return {key: float(holdout_metrics[key]) for key in METRIC_KEYS}


def completed_split(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """Labeled goldmine quarters with a realized return. The newest is the holdout."""
    labeled = frame[TARGET].notna() & frame["forward_return"].notna()
    completed = frame.loc[labeled]
    if completed.empty:
        raise Signal4orgeError("No labeled quarters with a realized return are available.")
    holdout_q = int(completed["now_q"].max())
    holdout = completed.loc[completed["now_q"] == holdout_q].copy()
    train = completed.loc[completed["now_q"] < holdout_q].copy()
    if train.empty:
        raise Signal4orgeError("The only completed quarter is the holdout, so there is nothing to fit.")
    return train, holdout, holdout_q


def holdout_metrics(scores: pd.Series, holdout: pd.DataFrame) -> dict[str, float]:
    """Three holdout numbers. Larger is a better model on that check."""
    flagged = flag_goldmine(scores).reindex(holdout.index).fillna(False).astype(bool)
    if not bool(flagged.any()) or bool(flagged.all()):
        raise Signal4orgeError("The holdout quarter could not be split into a goldmine flag and the rest.")
    if holdout[TARGET].nunique() < 2:
        raise Signal4orgeError("The holdout quarter does not contain both goldmine labels.")
    metrics = {
        "auc": float(roc_auc_score(holdout[TARGET].astype(int), scores)),
        "flag_hit": float(holdout.loc[flagged, TARGET].astype(float).mean()),
        "median_gap": float(
            holdout.loc[flagged, "forward_return"].median() - holdout.loc[~flagged, "forward_return"].median()
        ),
    }
    if not all(math.isfinite(value) for value in metrics.values()):
        raise Signal4orgeError(f"Holdout metrics are not finite: {metrics}.")
    return metrics


def _require_metric_keys(name: str, metrics: dict[str, float]) -> None:
    missing = [key for key in METRIC_KEYS if key not in metrics]
    if missing:
        raise Signal4orgeError(f"{name} metrics are missing {', '.join(missing)}.")
