"""Quarter extract against a tiny panel. EDGAR and Yahoo are patched."""

from datetime import UTC, date, datetime

import pandas as pd

from research.landmine import config
from signal4orge.extract import run as extract_run
from signal4orge.extract.feature_panel import nowcast_feature_panel_name
from signal4orge.extract.run import extract_quarter
from signal4orge.model.spec import feature_columns


def _panel(path) -> None:
    pd.DataFrame(
        [
            {
                "cik": "0000001750",
                "ticker": "AIR",
                "end_year": 2020,
                "end_quarter": 1,
            }
        ]
    ).to_parquet(path, index=False)


def _facts(form: str) -> dict:
    return {
        "cik": 1750,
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
                                "val": 100,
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
    _panel(panel)
    monkeypatch.setattr(config, "PANEL_PARQUET", panel)
    monkeypatch.setattr(config, "BARS_PARQUET", bars)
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
    assert (tmp_path / "raw" / "2024Q2" / "bars.parquet").is_file()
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
