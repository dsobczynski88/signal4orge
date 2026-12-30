"""Mature merges a raw quarter into derived and then rebuilds labels and size."""

import pandas as pd

from research.landmine import config
from signal4orge.pipeline.mature_pipeline import MaturePipeline


def test_mature_appends_raw_files_and_rebuilds(monkeypatch, tmp_path):
    raw = tmp_path / "raw" / "2024Q2"
    raw.mkdir(parents=True)
    derived = tmp_path / "derived"
    derived.mkdir()
    pd.DataFrame(
        [{"cik": "0000001750", "ticker": "AIR", "end_year": 2020, "end_quarter": 1, "now_q": 8081}]
    ).to_parquet(derived / "panel.parquet", index=False)
    pd.DataFrame(
        [{"cik": "0000001750", "ticker": "AIR", "end_year": 2024, "end_quarter": 2, "now_q": 8098}]
    ).to_parquet(raw / "panel.parquet", index=False)
    pd.DataFrame(
        [{"ticker": "AIR", "trading_date": "2024-08-01", "close": 10.0, "volume": 1000, "fetched_at": "2024-08-01"}]
    ).to_parquet(raw / "bars.parquet", index=False)
    pd.DataFrame(
        [{"cik": "0000001750", "concept": "CommonStockSharesOutstanding", "period_end": "2024-06-30", "filed": "2024-08-01", "value": 1.0}]
    ).to_parquet(raw / "shares.parquet", index=False)
    pd.DataFrame(
        [{
            "cik": "0000001750",
            "ticker": "AIR",
            "concept": "Revenues",
            "unit": "USD",
            "value": 10.0,
            "period_start": "2024-04-01",
            "period_end": "2024-06-30",
            "filed": "2024-08-01",
            "form": "10-Q",
            "accession": "1",
        }]
    ).to_parquet(raw / "facts.parquet", index=False)

    monkeypatch.setattr(config, "PANEL_PARQUET", derived / "panel.parquet")
    monkeypatch.setattr(config, "BARS_PARQUET", derived / "bars.parquet")
    monkeypatch.setattr(config, "SHARES_PARQUET", derived / "shares_facts.parquet")
    monkeypatch.setattr(config, "FACTS_PARQUET", derived / "fundamentals_facts.parquet")
    monkeypatch.setattr("signal4orge.pipeline.mature_pipeline.quarter_dir", lambda quarter: raw)
    called = []
    monkeypatch.setattr("research.landmine.labels.main", lambda: called.append("labels"))
    monkeypatch.setattr("research.landmine.size_features.main", lambda: called.append("size"))

    MaturePipeline().run("2024Q2")
    panel = pd.read_parquet(derived / "panel.parquet")
    assert set(panel["end_year"]) == {2020, 2024}
    facts = pd.read_parquet(derived / "fundamentals_facts.parquet")
    assert "accession" not in facts.columns
    assert list(facts["concept"]) == ["Revenues"]
    assert called == ["labels", "size"]
