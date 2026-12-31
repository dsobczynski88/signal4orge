"""Score fresh goldmine names with the promoted model and write the ranking."""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from signal4orge.data.frame import REPO_ROOT, add_sector, attach_listings, load_live_features, midlarge_mask
from signal4orge.exceptions import Signal4orgeError
from signal4orge.extract.features.timepoint import next_quarter
from signal4orge.extract.run import parse_quarter
from signal4orge.goldmine_store import SCORE_COLUMNS, scores_dir as default_scores_dir, write_csv, write_parquet
from signal4orge.logging_config import configure_logging
from signal4orge.model.spec import ModelSpec, flag_goldmine, predict
from signal4orge.serialization import load_object

logger = logging.getLogger(__name__)


class PredictPipeline:
    """Score every fresh NYSE and Nasdaq $2 billion name in the live nowcast."""

    def __init__(self, champion_dir: Path | None = None, scores_dir: Path | None = None) -> None:
        """Read ``models/champion`` and write ``data/goldmine/scores`` unless a test passes other directories."""
        self.champion_dir = REPO_ROOT / "models" / "champion" if champion_dir is None else champion_dir
        self.scores_dir = default_scores_dir() if scores_dir is None else scores_dir

    def run(self, quarter: str) -> None:
        """Load the champion, then write one prediction row per ready live name.

        ``quarter`` is the post quarter, the same token ``extract`` uses.
        Startup calls ``configure_logging``. ``load_object`` reads ``models/champion/``.
        Each row stores ticker, TimePoint A, score, rank, flag, band, the model
        features as JSON, the model version, and the as-of time. Outcomes stay
        empty. This runner does not refit, and it does not call extract, mature,
        train, or the read API.
        """
        configure_logging()
        try:
            post = parse_quarter(quarter)
        except ValueError as exc:
            raise Signal4orgeError(str(exc)) from exc
        now = next_quarter(post.quarter, post.year)
        nowcast = f"{now.year}Q{now.quarter}"
        post_token = f"{post.year}Q{post.quarter}"
        artifact = _load_champion(self.champion_dir / "model.joblib")
        spec = ModelSpec(name="goldmine-logit-l1", features=tuple(artifact["features"]))
        version = f"logit-l1-{artifact['record']['train_through_quarter']}"
        rows = _score_rows(artifact, post_token)
        if rows.empty:
            raise Signal4orgeError(f"No fresh NYSE or Nasdaq rows are available to score for {nowcast}.")
        rows["score"] = predict(artifact["model"], spec, rows)
        rows = rows.sort_values(["score", "ticker"], ascending=[False, True], kind="mergesort")
        rows = rows.drop_duplicates("ticker", keep="first")
        rows["rank"] = range(1, len(rows) + 1)
        rows["goldmine_flag"] = flag_goldmine(rows["score"]).to_numpy()
        rows["score_band"] = _score_bands(rows["score"])
        log = _prediction_log(rows, spec.features, version, nowcast)
        write_parquet(self.scores_dir / f"{nowcast}.parquet", log)
        write_csv(self.scores_dir / f"{nowcast}.csv", _ranking(log))
        logger.info("scored %s fresh %s names to %s", len(log), nowcast, self.scores_dir / f"{nowcast}.csv")


def _score_rows(artifact: dict, post_quarter: str) -> pd.DataFrame:
    from signal4orge.universe import load_listings

    live = load_live_features(post_quarter)
    if live.empty:
        return live
    listed = attach_listings(live, load_listings())
    kept = listed.loc[midlarge_mask(listed)].copy()
    if kept.empty:
        return kept
    prepared, _ = add_sector(kept, list(artifact["sector_columns"]))
    return prepared


def _load_champion(path: Path) -> dict:
    if not path.is_file():
        raise Signal4orgeError(f"No champion at {path}. Run `uv run signal4orge train` before scoring.")
    artifact = load_object(path)
    missing = [key for key in ("model", "features", "sector_columns", "record") if key not in artifact]
    if missing or "train_through_quarter" not in artifact["record"]:
        raise Signal4orgeError(f"Champion at {path} is missing the model, the sector columns, or the train-through quarter.")
    return artifact


def _score_bands(scores: pd.Series) -> pd.Series:
    """Equal-count score bands. Band 10 is the highest score. Fewer than 10 names stay empty."""
    if len(scores) < 10:
        return pd.Series([pd.NA] * len(scores), index=scores.index, dtype="Int64")
    from signal4orge.universe import assign_bands

    return assign_bands(scores).astype("Int64")


def _prediction_log(rows: pd.DataFrame, features: tuple[str, ...], version: str, quarter: str) -> pd.DataFrame:
    as_of = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    ticker = rows["ticker"].where(rows["ticker"].notna(), rows["cik"]).astype(str)
    timepoint = pd.to_datetime(rows["timepoint_a"]) if "timepoint_a" in rows.columns else pd.Series(pd.NaT, index=rows.index)
    log = pd.DataFrame(
        {
            "ticker": ticker.to_numpy(),
            "quarter": quarter,
            "timepoint_a": timepoint.to_numpy(),
            "score": rows["score"].to_numpy(dtype=float),
            "rank": rows["rank"].to_numpy(),
            "goldmine_flag": rows["goldmine_flag"].to_numpy(dtype=bool),
            "score_band": rows["score_band"].to_numpy(),
            "feature_snapshot": [_snapshot(row, features) for row in rows[list(features)].itertuples(index=False, name=None)],
            "model_version": version,
            "as_of": as_of,
            "forward_return": pd.Series([pd.NA] * len(rows), dtype="Float64"),
        }
    )
    return log[list(SCORE_COLUMNS)]


def _snapshot(values: tuple, features: tuple[str, ...]) -> str:
    payload = {}
    for name, value in zip(features, values, strict=True):
        number = float(value)
        payload[name] = None if pd.isna(number) else number
    return json.dumps(payload)


def _ranking(log: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "rank": log["rank"].to_numpy(),
            "ticker": log["ticker"].to_numpy(),
            "score": log["score"].to_numpy(),
            "goldmine_flag": log["goldmine_flag"].to_numpy(),
            "score_band": log["score_band"].to_numpy(),
        }
    )
