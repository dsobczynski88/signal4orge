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
            return None
        return {key: float(payload[key]) for key in METRIC_KEYS}

    def _recorded_train_through(self) -> str | None:
        """The champion's train-through quarter, or ``None`` when none is recorded."""
        record_path = self.champion_dir / "record.json"
        if not record_path.is_file():
            return None
        payload = json.loads(record_path.read_text(encoding="utf-8"))
        value = payload.get("train_through_quarter")
        return None if value is None else str(value)

    def promote_if_clears(
        self,
        train_through_quarter: str,
        artifact_path: Path,
        auc: float,
        flag_hit: float,
        median_gap: float,
    ) -> bool:
        """Return whether the challenger replaced the champion.

        The bar is the champion's recorded AUC, flag hit rate, and median-return
        gap. A challenger is refused when any of those three is worse. It is
        promoted when every metric is at least as large and either one metric
        is strictly larger or the train-through quarter is later. A promotion
        records the train-through quarter, artifact path, those three metrics,
        and the promoted time.
        """
        challenger = {
            "auc": float(auc),
            "flag_hit": float(flag_hit),
            "median_gap": float(median_gap),
        }
        if not all(math.isfinite(value) for value in challenger.values()):
            raise Signal4orgeError(f"Challenger metrics are not finite: {challenger}.")
        current = self.recorded_metrics()
        if current is not None:
            if any(challenger[key] < current[key] for key in METRIC_KEYS):
                return False
            recorded_through = self._recorded_train_through()
            newer = recorded_through is None or train_through_quarter > recorded_through
            better = all(challenger[key] > current[key] for key in METRIC_KEYS)
            if not newer and not better:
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
