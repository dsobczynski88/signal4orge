"""Score fresh Q3 2026 names with the promoted model and write the ranking."""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from signal4orge.data.frame import REPO_ROOT, load_frame
from signal4orge.exceptions import Signal4orgeError
from signal4orge.logging_config import configure_logging
from signal4orge.model.spec import SCORE_QUARTER, ModelSpec, flag_riskiest_fifth, predict, quarter_index
from signal4orge.serialization import load_object

logger = logging.getLogger(__name__)


class PredictPipeline:
    """Score every fresh company in Q3 2026 with the promoted model and write the ranking."""

    def __init__(self, champion_dir: Path | None = None, scores_dir: Path | None = None) -> None:
        """Read ``models/champion`` and write ``data/scores`` unless a test passes other directories."""
        self.champion_dir = REPO_ROOT / "models" / "champion" if champion_dir is None else champion_dir
        self.scores_dir = REPO_ROOT / "data" / "scores" if scores_dir is None else scores_dir

    def run(self) -> None:
        """Load the champion, then write one prediction row per fresh Q3 2026 company.

        Startup calls ``configure_logging``. ``load_object`` reads ``models/champion/``.
        Each row stores the score, the weak flag, the model features as JSON, the
        model version, and the as-of time. Outcomes stay empty. This runner does not
        refit, and it does not call extract, mature, train, or the read API.
        """
        configure_logging()
        artifact = _load_champion(self.champion_dir / "model.joblib")
        spec = ModelSpec(name="B4", features=tuple(artifact["features"]))
        version = f"B4-{artifact['record']['train_through_quarter']}"
        frame = load_frame()
        rows = frame.loc[
            (frame["now_q"] == quarter_index(SCORE_QUARTER)) & frame["fresh_at_a"].fillna(False)
        ].copy()
        if rows.empty:
            raise Signal4orgeError(f"No fresh rows are available to score for {SCORE_QUARTER}.")
        rows["score"] = predict(artifact["model"], artifact["iso"], spec, rows)
        rows["weak_flag"] = flag_riskiest_fifth(rows["score"]).to_numpy()
        rows = rows.sort_values(["score", "ticker"], ascending=[False, True], kind="mergesort")
        log = _prediction_log(rows, spec.features, version)
        self.scores_dir.mkdir(parents=True, exist_ok=True)
        log_path = self.scores_dir / f"{SCORE_QUARTER}.parquet"
        ranking_path = self.scores_dir / f"{SCORE_QUARTER}.csv"
        log.to_parquet(log_path, index=False)
        _ranking(log).to_csv(ranking_path, index=False)
        logger.info("scored %s fresh %s names to %s", len(log), SCORE_QUARTER, ranking_path)


def _load_champion(path: Path) -> dict:
    if not path.is_file():
        raise Signal4orgeError(f"No champion at {path}. Run `uv run signal4orge train` before scoring.")
    artifact = load_object(path)
    missing = [key for key in ("model", "iso", "features", "record") if key not in artifact]
    if missing or "train_through_quarter" not in artifact["record"]:
        raise Signal4orgeError(f"Champion at {path} is missing the model, the calibration map, or the train-through quarter.")
    return artifact


def _prediction_log(rows: pd.DataFrame, features: tuple[str, ...], version: str) -> pd.DataFrame:
    as_of = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    company = rows["ticker"].where(rows["ticker"].notna(), rows["cik"]).astype(str)
    return pd.DataFrame(
        {
            "company": company.to_numpy(),
            "quarter": SCORE_QUARTER,
            "score": rows["score"].to_numpy(dtype=float),
            "weak_flag": rows["weak_flag"].to_numpy(dtype=bool),
            "feature_snapshot": [_snapshot(row, features) for row in rows[list(features)].itertuples(index=False, name=None)],
            "model_version": version,
            "as_of": as_of,
            "forward_return": pd.Series([pd.NA] * len(rows), dtype="Float64"),
            "actual_weak": pd.Series([pd.NA] * len(rows), dtype="boolean"),
        }
    )


def _snapshot(values: tuple, features: tuple[str, ...]) -> str:
    payload = {}
    for name, value in zip(features, values, strict=True):
        number = float(value)
        payload[name] = None if pd.isna(number) else number
    return json.dumps(payload)


def _ranking(log: pd.DataFrame) -> pd.DataFrame:
    ranking = pd.DataFrame(
        {
            "rank": range(1, len(log) + 1),
            "ticker": log["company"].to_numpy(),
            "score": log["score"].to_numpy(),
            "weak_flag": log["weak_flag"].to_numpy(),
        }
    )
    return ranking
