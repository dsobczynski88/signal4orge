import logging
from pathlib import Path

from signal4orge.data.frame import REPO_ROOT
from signal4orge.exceptions import Signal4orgeError
from signal4orge.logging_config import configure_logging
from signal4orge.registry import ModelRegistry
from signal4orge.serialization import save_object
from signal4orge.stages.model_trainer import ModelTrainer

logger = logging.getLogger(__name__)


class TrainPipeline:
    """Fit a challenger on completed quarters and ask the registry about promotion."""

    def __init__(self, challenger_dir: Path | None = None, champion_dir: Path | None = None) -> None:
        """Write the challenger and the champion under ``models/`` unless a test passes other directories."""
        self.challenger_dir = REPO_ROOT / "models" / "challenger" if challenger_dir is None else challenger_dir
        self.champion_dir = REPO_ROOT / "models" / "champion" if champion_dir is None else champion_dir

    def run(self) -> None:
        """Run the trainer, then the registry.

        Startup calls ``configure_logging``. ``ModelTrainer.initiate_model_trainer``
        returns the newest quarter's holdout metrics and a serving fit on every
        completed quarter, and ``save_object`` writes the challenger.
        ``ModelRegistry.promote_if_clears`` is the only following call.
        The caller runs this after maturity. This runner does not extract, score,
        mature, or call the read API.
        """
        configure_logging()
        trainer = ModelTrainer()
        holdout_metrics = trainer.initiate_model_trainer()
        registry = ModelRegistry(self.champion_dir)
        champion_metrics = registry.recorded_metrics()
        if champion_metrics is not None:
            holdout_metrics = trainer.evaluate_models(holdout_metrics, champion_metrics)
        if trainer.artifact is None or trainer.train_through_quarter is None:
            raise Signal4orgeError("The trainer finished without a challenger.")
        artifact_path = self.challenger_dir / f"{trainer.train_through_quarter}.joblib"
        save_object(artifact_path, trainer.artifact)
        promoted = registry.promote_if_clears(
            trainer.train_through_quarter,
            artifact_path,
            holdout_metrics["auc"],
            holdout_metrics["flag_hit"],
            holdout_metrics["median_gap"],
        )
        logger.info(
            "train through %s holdout %s promoted=%s metrics=%s",
            trainer.train_through_quarter,
            trainer.holdout_quarter,
            promoted,
            holdout_metrics,
        )
