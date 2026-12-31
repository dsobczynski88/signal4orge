"""Read saved Analyze notes. GET does not run Analyze."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from app.schemas import AnalyzeNote
from signal4orge.goldmine_store import load_note, load_notes


def notes_for_quarter(quarter: str, directory: Path | None = None) -> list[AnalyzeNote]:
    """Return every saved Analyze note for one nowcast quarter."""
    rows = load_notes(quarter, directory)
    return [_note_from_row(row) for _, row in rows.iterrows()]


def note_for_ticker(ticker: str, quarter: str, directory: Path | None = None) -> AnalyzeNote:
    """Return one saved Analyze note. Missing ticker raises ``KeyError``."""
    row = load_note(ticker, quarter, directory)
    if row is None:
        raise KeyError(ticker)
    return _note_from_row(row)


def _note_from_row(row: pd.Series) -> AnalyzeNote:
    sources = row["sources"]
    if isinstance(sources, str):
        parsed = json.loads(sources) if sources else []
    else:
        parsed = list(sources) if sources is not None else []
    score = row.get("score")
    flag = row.get("goldmine_flag")
    return AnalyzeNote(
        ticker=str(row["ticker"]),
        quarter=str(row["quarter"]),
        conclusion=str(row["conclusion"]),
        sources=parsed,
        analyzed_at=str(row["analyzed_at"]),
        score=None if pd.isna(score) else float(score),
        goldmine_flag=None if pd.isna(flag) else bool(flag),
    )
