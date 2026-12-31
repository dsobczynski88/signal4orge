"""Save and reuse goldmine Analyze notes.

The first successful Analyze for a ticker and quarter writes the note. Later
reads return that saved note and do not call Tavily or OpenAI.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path

import pandas as pd

from signal4orge.exceptions import Signal4orgeError
from signal4orge.goldmine_store import load_note, load_score, note_payload, upsert_note

_TICKER = re.compile(r"[A-Z][A-Z0-9.-]{0,9}")
_QUARTER = re.compile(r"\d{4}Q[1-4]")


def analyze_goldmine_saved(
    body: dict,
    *,
    analyze_directory: Path | None = None,
    scores_directory: Path | None = None,
    analyze_fn: Callable[[str, str], dict] | None = None,
) -> tuple[int, dict]:
    """Validate one Analyze call, then return a saved note or write a new one.

    Errors name the problem, not a secret. A failed search leaves the note file
    unchanged.
    """
    ticker = str(body.get("ticker", "")).upper().strip()
    quarter = str(body.get("quarter", "")).upper().strip()
    if not _TICKER.fullmatch(ticker):
        return 400, {"error": "Ticker is not a symbol."}
    if not _QUARTER.fullmatch(quarter):
        return 400, {"error": "Quarter must look like 2026Q3."}

    saved = load_note(ticker, quarter, analyze_directory)
    if saved is not None:
        return 200, note_payload(saved)

    score = None
    flag = None
    try:
        row = load_score(ticker, quarter, scores_directory)
        if not pd.isna(row.get("score")):
            score = float(row["score"])
        if not pd.isna(row.get("goldmine_flag")):
            flag = bool(row["goldmine_flag"])
    except (FileNotFoundError, KeyError, Signal4orgeError):
        pass

    runner = analyze_fn
    if runner is None:
        from signal4orge.analyze import analyze_goldmine

        runner = analyze_goldmine
    try:
        result = runner(ticker, quarter)
    except Exception as exc:
        from signal4orge.analyze import MissingCredentials

        if isinstance(exc, MissingCredentials):
            return 400, {"error": str(exc)}
        return 502, {"error": "The search did not finish. Check the keys in .env and try again."}

    payload = upsert_note(
        ticker=ticker,
        quarter=quarter,
        conclusion=str(result["conclusion"]),
        sources=list(result.get("sources") or []),
        score=score,
        goldmine_flag=flag,
        directory=analyze_directory,
    )
    return 200, payload
