"""Analyze notes are saved once and read back without searching again."""

import pandas as pd
import pytest

from signal4orge.analyze_notes import analyze_goldmine_saved
from signal4orge.goldmine_store import load_note, write_parquet


def test_analyze_writes_a_note_and_a_second_call_does_not_search(tmp_path):
    calls = {"n": 0}

    def fake_analyze(ticker: str, quarter: str) -> dict:
        calls["n"] += 1
        return {
            "conclusion": f"Gold. {ticker} {quarter} looks strong.",
            "sources": [{"title": "Filing", "url": "https://example.com/a"}],
        }

    scores = tmp_path / "scores"
    notes = tmp_path / "analyze"
    write_parquet(
        scores / "2026Q4.parquet",
        pd.DataFrame(
            [
                {
                    "ticker": "AAA",
                    "quarter": "2026Q4",
                    "score": 0.8,
                    "goldmine_flag": True,
                    "forward_return": pd.NA,
                }
            ]
        ),
    )
    status, payload = analyze_goldmine_saved(
        {"ticker": "aaa", "quarter": "2026q4"},
        analyze_directory=notes,
        scores_directory=scores,
        analyze_fn=fake_analyze,
    )
    assert status == 200
    assert payload["conclusion"].startswith("Gold")
    assert calls["n"] == 1
    saved = load_note("AAA", "2026Q4", notes)
    assert saved is not None
    assert float(saved["score"]) == pytest.approx(0.8)
    assert bool(saved["goldmine_flag"]) is True

    again, reused = analyze_goldmine_saved(
        {"ticker": "AAA", "quarter": "2026Q4"},
        analyze_directory=notes,
        scores_directory=scores,
        analyze_fn=fake_analyze,
    )
    assert again == 200
    assert reused["conclusion"] == payload["conclusion"]
    assert calls["n"] == 1


def test_failed_analyze_does_not_write_a_note(tmp_path):
    def fail_analyze(ticker: str, quarter: str) -> dict:
        raise RuntimeError("search failed")

    notes = tmp_path / "analyze"
    status, payload = analyze_goldmine_saved(
        {"ticker": "AAA", "quarter": "2026Q4"},
        analyze_directory=notes,
        scores_directory=tmp_path / "scores",
        analyze_fn=fail_analyze,
    )
    assert status == 502
    assert "search" in payload["error"].lower()
    assert not (notes / "2026Q4.parquet").exists()


def test_analyze_rejects_a_bad_ticker(tmp_path):
    status, payload = analyze_goldmine_saved(
        {"ticker": "not a ticker", "quarter": "2026Q4"},
        analyze_directory=tmp_path / "analyze",
        analyze_fn=lambda ticker, quarter: {"conclusion": "no", "sources": []},
    )
    assert status == 400
    assert "Ticker" in payload["error"]
