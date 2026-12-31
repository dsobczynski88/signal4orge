"""File store for goldmine scores and Analyze notes.

Scores and notes live under ``data/goldmine/``. A reader never sees a partial
quarter file: writers finish a temp file, then replace the destination.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from signal4orge.data.frame import REPO_ROOT
from signal4orge.exceptions import Signal4orgeError

GOLDMINE_DIR = REPO_ROOT / "data" / "goldmine"
SCORES_DIR = GOLDMINE_DIR / "scores"
ANALYZE_DIR = GOLDMINE_DIR / "analyze"

SCORE_COLUMNS = (
    "ticker",
    "quarter",
    "timepoint_a",
    "score",
    "rank",
    "goldmine_flag",
    "score_band",
    "feature_snapshot",
    "model_version",
    "as_of",
    "forward_return",
)
NOTE_COLUMNS = (
    "ticker",
    "quarter",
    "conclusion",
    "sources",
    "analyzed_at",
    "score",
    "goldmine_flag",
)


def scores_dir(path: Path | None = None) -> Path:
    """Directory of saved goldmine score files."""
    return SCORES_DIR if path is None else path


def analyze_dir(path: Path | None = None) -> Path:
    """Directory of saved Analyze notes."""
    return ANALYZE_DIR if path is None else path


def quarter_token(quarter: str) -> str:
    """Normalize ``2026q4`` to ``2026Q4``."""
    token = quarter.strip().upper()
    if len(token) != 6 or token[4] != "Q" or token[5] not in "1234" or not token[:4].isdigit():
        raise Signal4orgeError(f"Quarter must look like 2026Q4, got {quarter!r}.")
    return token


def score_path(quarter: str, directory: Path | None = None) -> Path:
    """``data/goldmine/scores/2026Q4.parquet``."""
    return scores_dir(directory) / f"{quarter_token(quarter)}.parquet"


def note_path(quarter: str, directory: Path | None = None) -> Path:
    """``data/goldmine/analyze/2026Q4.parquet``."""
    return analyze_dir(directory) / f"{quarter_token(quarter)}.parquet"


def write_parquet(path: Path, frame: pd.DataFrame) -> None:
    """Write ``frame`` through a temp file, then replace ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    frame.to_parquet(tmp, index=False)
    tmp.replace(path)


def write_csv(path: Path, frame: pd.DataFrame) -> None:
    """Write ``frame`` through a temp file, then replace ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    frame.to_csv(tmp, index=False)
    tmp.replace(path)


def load_scores(quarter: str, directory: Path | None = None) -> pd.DataFrame:
    """Saved scores for one nowcast quarter. Missing file raises."""
    path = score_path(quarter, directory)
    if not path.is_file():
        raise FileNotFoundError(path)
    return pd.read_parquet(path)


def load_score(ticker: str, quarter: str, directory: Path | None = None) -> pd.Series:
    """One saved score row. Missing ticker raises ``KeyError``."""
    rows = load_scores(quarter, directory)
    match = rows.loc[rows["ticker"].astype(str).str.upper() == ticker.strip().upper()]
    if match.empty:
        raise KeyError(ticker)
    return match.iloc[0]


def load_notes(quarter: str, directory: Path | None = None) -> pd.DataFrame:
    """Saved Analyze notes for one nowcast quarter. Missing file raises."""
    path = note_path(quarter, directory)
    if not path.is_file():
        raise FileNotFoundError(path)
    return pd.read_parquet(path)


def load_note(ticker: str, quarter: str, directory: Path | None = None) -> pd.Series | None:
    """One saved note, or ``None`` when that ticker has not been analyzed."""
    path = note_path(quarter, directory)
    if not path.is_file():
        return None
    rows = pd.read_parquet(path)
    match = rows.loc[rows["ticker"].astype(str).str.upper() == ticker.strip().upper()]
    if match.empty:
        return None
    return match.iloc[0]


def note_payload(row: pd.Series) -> dict[str, object]:
    """Public Analyze response: conclusion and sources, never a key."""
    sources = row["sources"]
    if isinstance(sources, str):
        parsed = json.loads(sources) if sources else []
    else:
        parsed = list(sources) if sources is not None else []
    return {"conclusion": str(row["conclusion"]), "sources": parsed}


def upsert_note(
    *,
    ticker: str,
    quarter: str,
    conclusion: str,
    sources: list[dict[str, str]],
    score: float | None = None,
    goldmine_flag: bool | None = None,
    directory: Path | None = None,
) -> dict[str, object]:
    """Insert or replace one Analyze note and return the public payload."""
    token = quarter_token(quarter)
    symbol = ticker.strip().upper()
    path = note_path(token, directory)
    row = {
        "ticker": symbol,
        "quarter": token,
        "conclusion": conclusion,
        "sources": json.dumps(sources),
        "analyzed_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "score": score,
        "goldmine_flag": goldmine_flag,
    }
    if path.is_file():
        current = pd.read_parquet(path)
        current = current.loc[current["ticker"].astype(str).str.upper() != symbol]
        frame = pd.concat([current, pd.DataFrame([row])], ignore_index=True)
    else:
        frame = pd.DataFrame([row], columns=list(NOTE_COLUMNS))
    write_parquet(path, frame[list(NOTE_COLUMNS)])
    return {"conclusion": conclusion, "sources": sources}
