"""Read saved goldmine scores. These routes do not score."""

from pathlib import Path

import pandas as pd

from app.schemas import Score, TickerScore
from signal4orge.goldmine_store import load_score, load_scores


def scores_for_quarter(quarter: str, directory: Path | None = None) -> list[Score]:
    """Return every saved goldmine score for one nowcast quarter."""
    rows = load_scores(quarter, directory)
    return [_score_from_row(row) for _, row in rows.iterrows()]


def score_for_ticker(ticker: str, quarter: str, directory: Path | None = None) -> TickerScore:
    """Return the saved goldmine score for one ticker and quarter."""
    row = load_score(ticker, quarter, directory)
    score = _score_from_row(row)
    return TickerScore(**score.__dict__)


def _score_from_row(row: pd.Series) -> Score:
    timepoint = row.get("timepoint_a")
    band = row.get("score_band")
    pending = True if "forward_return" not in row.index else bool(pd.isna(row.get("forward_return")))
    return Score(
        ticker=str(row["ticker"]),
        quarter=str(row["quarter"]),
        timepoint_a=None if pd.isna(timepoint) else pd.Timestamp(timepoint).date().isoformat(),
        score=float(row["score"]),
        rank=int(row["rank"]),
        goldmine_flag=bool(row["goldmine_flag"]),
        score_band=None if pd.isna(band) else int(band),
        model_version=str(row["model_version"]),
        as_of=str(row["as_of"]),
        pending=pending,
    )
