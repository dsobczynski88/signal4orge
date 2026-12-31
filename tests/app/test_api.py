"""The read API returns saved goldmine scores and Analyze notes."""

import pandas as pd
from fastapi.testclient import TestClient

from app.main import create_app
from signal4orge.goldmine_store import write_parquet


def _client(monkeypatch, scores, notes) -> TestClient:
    monkeypatch.setattr("signal4orge.goldmine_store.SCORES_DIR", scores)
    monkeypatch.setattr("signal4orge.goldmine_store.ANALYZE_DIR", notes)
    return TestClient(create_app())


def test_health_scores_and_analyze_reads(tmp_path, monkeypatch):
    scores = tmp_path / "scores"
    notes = tmp_path / "analyze"
    write_parquet(
        scores / "2026Q4.parquet",
        pd.DataFrame(
            [
                {
                    "ticker": "AAA",
                    "quarter": "2026Q4",
                    "timepoint_a": pd.Timestamp("2026-10-15"),
                    "score": 0.91,
                    "rank": 1,
                    "goldmine_flag": True,
                    "score_band": 10,
                    "feature_snapshot": "{}",
                    "model_version": "logit-l1-2026Q3",
                    "as_of": "2026-12-30T00:00:00+00:00",
                    "forward_return": pd.NA,
                }
            ]
        ),
    )
    write_parquet(
        notes / "2026Q4.parquet",
        pd.DataFrame(
            [
                {
                    "ticker": "AAA",
                    "quarter": "2026Q4",
                    "conclusion": "Gold. Growth is intact.",
                    "sources": '[{"title":"Filing","url":"https://example.com/a"}]',
                    "analyzed_at": "2026-12-30T00:00:00+00:00",
                    "score": 0.91,
                    "goldmine_flag": True,
                }
            ]
        ),
    )
    client = _client(monkeypatch, scores, notes)
    assert client.get("/health").json() == {"status": "ok"}
    listed = client.get("/goldmine/scores", params={"quarter": "2026Q4"})
    assert listed.status_code == 200
    assert listed.json()[0]["ticker"] == "AAA"
    assert listed.json()[0]["goldmine_flag"] is True
    one = client.get("/goldmine/scores/AAA", params={"quarter": "2026Q4"})
    assert one.status_code == 200
    assert one.json()["rank"] == 1
    missing_quarter = client.get("/goldmine/scores", params={"quarter": "2025Q1"})
    assert missing_quarter.status_code == 404
    missing_ticker = client.get("/goldmine/scores/ZZZ", params={"quarter": "2026Q4"})
    assert missing_ticker.status_code == 404
    notes_listed = client.get("/goldmine/analyze", params={"quarter": "2026Q4"})
    assert notes_listed.status_code == 200
    assert notes_listed.json()[0]["conclusion"].startswith("Gold")
    note = client.get("/goldmine/analyze/AAA", params={"quarter": "2026Q4"})
    assert note.status_code == 200
    missing_note = client.get("/goldmine/analyze/ZZZ", params={"quarter": "2026Q4"})
    assert missing_note.status_code == 404


def test_analyze_post_saves_and_reuses_the_note(tmp_path, monkeypatch):
    scores = tmp_path / "scores"
    notes = tmp_path / "analyze"
    write_parquet(
        scores / "2026Q4.parquet",
        pd.DataFrame([{"ticker": "AAA", "quarter": "2026Q4", "score": 0.7, "goldmine_flag": True}]),
    )
    calls = {"n": 0}

    def fake_saved(body, **_kwargs):
        from signal4orge.analyze_notes import analyze_goldmine_saved

        def fake_analyze(ticker, quarter):
            calls["n"] += 1
            return {"conclusion": "Landmine. The filing is thin.", "sources": []}

        return analyze_goldmine_saved(
            body,
            analyze_directory=notes,
            scores_directory=scores,
            analyze_fn=fake_analyze,
        )

    monkeypatch.setattr("app.main.analyze_goldmine_saved", fake_saved)
    client = TestClient(create_app())
    first = client.post("/goldmine/analyze", json={"ticker": "AAA", "quarter": "2026Q4"})
    assert first.status_code == 200
    assert first.json()["conclusion"].startswith("Landmine")
    second = client.post("/goldmine/analyze", json={"ticker": "AAA", "quarter": "2026Q4"})
    assert second.status_code == 200
    assert calls["n"] == 1
    bad = client.post("/goldmine/analyze", json={"ticker": "not a ticker", "quarter": "2026Q4"})
    assert bad.status_code == 400
