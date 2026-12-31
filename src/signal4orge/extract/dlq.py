"""Append one failed extract row so the next daily run can retry that CIK."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from signal4orge import paths as config

STATE_DIR = config.REPO_ROOT / "data" / "state"
FAILED_PATH = STATE_DIR / "failed_extractions.jsonl"


def record_failure(
    *,
    quarter: str,
    cik: str,
    ticker: str,
    error: str,
    path: Path | None = None,
) -> None:
    """Append one JSON line. A later extract retries the CIK because it has no panel row."""
    dest = FAILED_PATH if path is None else path
    dest.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "quarter": quarter,
        "cik": str(cik).zfill(10),
        "ticker": ticker,
        "error": error,
        "at": datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
    }
    with dest.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload) + "\n")
