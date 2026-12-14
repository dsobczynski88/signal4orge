import json
import math
import shutil
from datetime import datetime, timezone
from pathlib import Path

from signal4orge.data.frame import REPO_ROOT
from signal4orge.exceptions import Signal4orgeError
from signal4orge.model.spec import METRIC_KEYS


class ModelRegistry:
    """Decides whether a challenger replaces the promoted weights in ``models/champion/``."""

    def __init__(self, champion_dir: Path | None = None) -> None:
        """Remember the directory that holds the promoted weights."""
        self.champion_dir = Path("models/champion") if champion_dir is None else champion_dir

    def recorded_metrics(self) -> dict[str, float] | None:
        """The champion's three recorded numbers, or ``None`` when nothing has been promoted."""
        record_path = self.champion_dir / "record.json"
        if not record_path.is_file():
            return None
        payload = json.loads(record_path.read_text(encoding="utf-8"))
        missing = [key for key in METRIC_KEYS if key not in payload]
        if missing:
            raise Signal4orgeError(f"{record_path} is missing {', '.join(missing)}.")
        return {key: float(payload[key]) for key in METRIC_KEYS}

    def promote_if_clears(
        self,
        train_through_quarter: str,
        artifact_path: Path,
        rank_correlation: float,
        precision: float,
        median_gap: float,
    ) -> bool:
        """Return whether the challenger replaced the champion.

        The bar is the champion's recorded rank correlation, precision, and median-return
        gap. Rank correlation near +0.067 and precision near 30.8% describe that record,
        and this module does not store them as constants. A promotion records the
        train-through quarter, artifact path, those three metrics, and the promoted time.
        """
        challenger = {
            "rank_correlation": float(rank_correlation),
            "precision": float(precision),
            "median_gap": float(median_gap),
        }
        if not all(math.isfinite(value) for value in challenger.values()):
            raise Signal4orgeError(f"Challenger metrics are not finite: {challenger}.")
        current = self.recorded_metrics()
        if current is not None and not all(challenger[key] > current[key] for key in METRIC_KEYS):
            return False
        source = Path(artifact_path)
        if not source.is_file():
            raise Signal4orgeError(f"Challenger artifact does not exist: {source}.")
        self.champion_dir.mkdir(parents=True, exist_ok=True)
        destination = self.champion_dir / "model.joblib"
        shutil.copy2(source, destination)
        record = {
            "train_through_quarter": train_through_quarter,
            "artifact_path": _record_path(destination),
            **challenger,
            "promoted_time": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        }
        (self.champion_dir / "record.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
        return True


def _record_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return resolved.as_posix()
