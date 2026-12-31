"""Quarter extract against a tiny panel. EDGAR and Yahoo are patched."""

from datetime import UTC, date, datetime

import pandas as pd

from signal4orge import paths as config
from signal4orge.extract import run as extract_run
from signal4orge.extract.feature_panel import nowcast_feature_panel_name
from signal4orge.extract.run import extract_quarter
from signal4orge.model.spec import feature_columns


def _panel(path, rows=None) -> None:
    pd.DataFrame(
        rows
        or [
            {
                "cik": "0000001750",
                "ticker": "AIR",
                "end_year": 2020,
                "end_quarter": 1,
            }
        ]
    ).to_parquet(path, index=False)


def _facts(form: str, cik: int = 1750, shares: float = 300_000_000) -> dict:
    return {
        "cik": cik,
        "facts": {
            "us-gaap": {
                "Revenues": {
                    "units": {
                        "USD": [
                            {
                                "val": 10,
                                "filed": "2024-08-01",
                                "start": "2024-04-01",
                                "end": "2024-06-30",
                                "form": form,
                                "accn": "1",
                            }
                        ]
                    }
                },
                "CommonStockSharesOutstanding": {
                    "units": {
                        "shares": [
                            {
                                "val": shares,
                                "filed": "2024-08-01",
                                "end": "2024-06-30",
                                "form": form,
                                "accn": "1",
                            }
                        ]
                    }
                },
            }
        },
    }


def _install(monkeypatch, tmp_path, facts):
    panel = tmp_path / "panel.parquet"
    bars = tmp_path / "bars.parquet"
    if not panel.is_file():
        _panel(panel)
    monkeypatch.setattr(config, "PANEL_PARQUET", panel)
    monkeypatch.setattr(config, "BARS_PARQUET", bars)
    monkeypatch.setattr(config, "SIZE_PARQUET", tmp_path / "size_features.parquet")
    monkeypatch.setattr(config, "SHARES_PARQUET", tmp_path / "shares_facts.parquet")
    monkeypatch.setattr(extract_run, "RAW_ROOT", tmp_path / "raw")
    calls = {"facts": 0, "bars": 0}

    def fake_facts(cik, **kwargs):
        calls["facts"] += 1
        return facts

    def fake_bars(ticker, start, end, **kwargs):
        calls["bars"] += 1
        return pd.DataFrame(
            {
                "ticker": [ticker],
                "trading_date": [date(2024, 8, 1)],
                "close": [10.0],
                "volume": [1000.0],
                "fetched_at": [datetime.now(UTC)],
            }
        )

    monkeypatch.setattr("signal4orge.extract.run.fetch_companyfacts", fake_facts)
    monkeypatch.setattr("signal4orge.extract.run.download_bars", fake_bars)
    return panel, calls


def _quarter_panel(tmp_path):
    return tmp_path / "raw" / "2024Q2" / "panel.parquet"


def test_extract_writes_the_quarter_folder_and_leaves_history(monkeypatch, tmp_path):
    history, calls = _install(monkeypatch, tmp_path, _facts("10-Q"))
    extract_quarter("2024Q2")
    written = pd.read_parquet(_quarter_panel(tmp_path))
    assert list(written["ticker"]) == ["AIR"]
    assert written["filing_form"].iloc[0] == "10-Q"
    assert written["filing_form_10q"].iloc[0] == 1.0
    assert written["stored_forward_return"].isna().all()
    assert (tmp_path / "raw" / "2024Q2" / "shares.parquet").is_file()
    assert (tmp_path / "raw" / "2024Q2" / "facts.parquet").is_file()
    assert (tmp_path / "raw" / "2024Q2" / "bars.parquet").is_file()
    facts = pd.read_parquet(tmp_path / "raw" / "2024Q2" / "facts.parquet")
    assert set(facts["concept"]) >= {"Revenues", "CommonStockSharesOutstanding"}
    features = pd.read_parquet(tmp_path / "raw" / "2024Q2" / nowcast_feature_panel_name(int(written["now_q"].iloc[0])))
    assert list(features["ticker"]) == ["AIR"]
    assert bool(features["fresh_at_a"].iloc[0])
    assert set(feature_columns(True)).issubset(features.columns)
    assert pd.read_parquet(history)["end_year"].tolist() == [2020]
    first_facts = calls["facts"]
    extract_quarter("2024Q2")
    assert calls["facts"] == first_facts
    assert len(pd.read_parquet(_quarter_panel(tmp_path))) == 1


def test_extract_skips_a_quarter_with_no_periodic_filing(monkeypatch, tmp_path):
    history, calls = _install(monkeypatch, tmp_path, _facts("8-K"))
    extract_quarter("2024Q2")
    assert calls["facts"] == 1
    assert not _quarter_panel(tmp_path).exists()
    assert not (tmp_path / "raw" / "2024Q2" / nowcast_feature_panel_name(2024 * 4 + 2)).exists()
    assert pd.read_parquet(history)["end_year"].tolist() == [2020]


def test_force_replaces_the_quarter_file(monkeypatch, tmp_path):
    _history, calls = _install(monkeypatch, tmp_path, _facts("10-Q"))
    extract_quarter("2024Q2")
    extract_quarter("2024Q2", force=True)
    assert calls["facts"] == 2
    written = pd.read_parquet(_quarter_panel(tmp_path))
    assert len(written) == 1
    assert not (tmp_path / "raw" / "2024Q3").exists()
    assert (tmp_path / "raw" / "2024Q2" / "facts.parquet").is_file()


def test_extract_keeps_a_three_billion_name_and_skips_a_small_name(monkeypatch, tmp_path):
    panel = tmp_path / "panel.parquet"
    _panel(
        panel,
        [
            {"cik": "0000001750", "ticker": "AIR", "end_year": 2020, "end_quarter": 1},
            {"cik": "0000000001", "ticker": "TINY", "end_year": 2020, "end_quarter": 1},
        ],
    )
    pd.DataFrame(
        [
            {"cik": "0000001750", "now_q": 8090, "market_cap": 3_000_000_000.0},
            {"cik": "0000000001", "now_q": 8090, "market_cap": 500_000_000.0},
        ]
    ).to_parquet(tmp_path / "size_features.parquet", index=False)
    pd.DataFrame(
        {
            "ticker": ["AIR", "TINY"],
            "trading_date": [date(2024, 7, 1), date(2024, 7, 1)],
            "close": [10.0, 10.0],
            "volume": [1000.0, 1000.0],
            "fetched_at": [datetime.now(UTC), datetime.now(UTC)],
        }
    ).to_parquet(tmp_path / "bars.parquet", index=False)
    pd.DataFrame(
        [
            {"cik": "0000001750", "filed": date(2024, 5, 1), "value": 300_000_000.0},
            {"cik": "0000000001", "filed": date(2024, 5, 1), "value": 50_000_000.0},
        ]
    ).to_parquet(tmp_path / "shares_facts.parquet", index=False)
    _install(monkeypatch, tmp_path, _facts("10-Q"))
    monkeypatch.setattr(config, "PANEL_PARQUET", panel)
    seen = []

    def fake_facts(cik, **kwargs):
        seen.append(str(cik).zfill(10))
        shares = 300_000_000 if str(cik).zfill(10) == "0000001750" else 50_000_000
        return _facts("10-Q", cik=int(cik), shares=shares)

    monkeypatch.setattr("signal4orge.extract.run.fetch_companyfacts", fake_facts)
    extract_quarter("2024Q2")
    assert seen == ["0000001750"]
    written = pd.read_parquet(_quarter_panel(tmp_path))
    assert list(written["ticker"]) == ["AIR"]


def test_extract_pulls_a_climber_whose_latest_close_implies_two_billion(monkeypatch, tmp_path):
    panel = tmp_path / "panel.parquet"
    _panel(panel, [{"cik": "0000001750", "ticker": "AIR", "end_year": 2020, "end_quarter": 1}])
    pd.DataFrame([{"cik": "0000001750", "now_q": 8090, "market_cap": 1_500_000_000.0}]).to_parquet(
        tmp_path / "size_features.parquet", index=False
    )
    pd.DataFrame(
        {
            "ticker": ["AIR"],
            "trading_date": [date(2024, 7, 1)],
            "close": [10.0],
            "volume": [1000.0],
            "fetched_at": [datetime.now(UTC)],
        }
    ).to_parquet(tmp_path / "bars.parquet", index=False)
    pd.DataFrame([{"cik": "0000001750", "filed": date(2024, 5, 1), "value": 250_000_000.0}]).to_parquet(
        tmp_path / "shares_facts.parquet", index=False
    )
    _install(monkeypatch, tmp_path, _facts("10-Q", shares=250_000_000))
    monkeypatch.setattr(config, "PANEL_PARQUET", panel)
    extract_quarter("2024Q2")
    written = pd.read_parquet(_quarter_panel(tmp_path))
    assert list(written["ticker"]) == ["AIR"]


def test_extract_omits_a_filed_name_below_two_billion_at_a(monkeypatch, tmp_path):
    _install(monkeypatch, tmp_path, _facts("10-Q", shares=180_000_000))
    extract_quarter("2024Q2")
    written = pd.read_parquet(_quarter_panel(tmp_path))
    assert list(written["ticker"]) == ["AIR"]
    features = pd.read_parquet(
        tmp_path / "raw" / "2024Q2" / nowcast_feature_panel_name(int(written["now_q"].iloc[0]))
    )
    assert features.empty


def test_one_failed_cik_does_not_stop_the_batch(monkeypatch, tmp_path):
    panel = tmp_path / "panel.parquet"
    _panel(
        panel,
        [
            {"cik": "0000001750", "ticker": "AIR", "end_year": 2020, "end_quarter": 1},
            {"cik": "0000000002", "ticker": "BAD", "end_year": 2020, "end_quarter": 1},
        ],
    )
    history, calls = _install(monkeypatch, tmp_path, _facts("10-Q"))
    monkeypatch.setattr(config, "PANEL_PARQUET", panel)

    def fake_facts(cik, **kwargs):
        calls["facts"] += 1
        if str(cik).zfill(10) == "0000000002":
            raise RuntimeError("yahoo down")
        return _facts("10-Q", cik=int(cik))

    monkeypatch.setattr("signal4orge.extract.run.fetch_companyfacts", fake_facts)
    extract_quarter("2024Q2")
    written = pd.read_parquet(_quarter_panel(tmp_path))
    assert list(written["ticker"]) == ["AIR"]
    log = (tmp_path / "state" / "failed_extractions.jsonl").read_text(encoding="utf-8")
    assert "0000000002" in log
    extract_quarter("2024Q2")
    assert calls["facts"] == 3


def test_a_cik_only_in_derived_is_still_extracted(monkeypatch, tmp_path):
    history, calls = _install(monkeypatch, tmp_path, _facts("10-Q"))
    derived = pd.read_parquet(history)
    derived = pd.concat(
        [
            derived,
            pd.DataFrame([{"cik": "0000001750", "ticker": "AIR", "end_year": 2024, "end_quarter": 2}]),
        ],
        ignore_index=True,
    )
    derived.to_parquet(history, index=False)
    extract_quarter("2024Q2")
    assert calls["facts"] == 1
    written = pd.read_parquet(_quarter_panel(tmp_path))
    assert list(written["ticker"]) == ["AIR"]
