"""The nowcast feature file is the 39-column goldmine input for that quarter."""

import json
from datetime import timedelta

import numpy as np
import pandas as pd

from signal4orge import paths as config
from signal4orge.extract.feature_panel import nowcast_feature_panel_name, write_quarterly_feature_panel
from signal4orge.model.spec import feature_columns

NOW_Q = 2024 * 4 + 2  # post quarter 2024Q2, nowcast 2024Q3
AS_OF = pd.Timestamp("2024-08-15")


def _folder(tmp_path, *, correction: bool) -> None:
    panel = pd.DataFrame(
        [
            {
                "cik": "0000001750",
                "ticker": "AIR",
                "now_q": NOW_Q,
                "now_year": 2024,
                "timepoint_a": AS_OF,
                "filing_form": "10-Q",
                "book_to_market": 2.0,
                "earnings_yield": 0.2,
            }
        ]
    )
    days = [AS_OF - timedelta(days=offset) for offset in range(29, -1, -1)]
    bars = pd.DataFrame(
        {
            "ticker": "AIR",
            "trading_date": days,
            "close": 10.0,
            "volume": 1000.0,
            "fetched_at": AS_OF,
        }
    )
    filed = [
        pd.Timestamp("2023-11-01"),
        pd.Timestamp("2024-02-01"),
        pd.Timestamp("2024-05-01"),
        pd.Timestamp("2024-08-01"),
        pd.Timestamp("2024-11-01"),
    ]
    ends = [
        pd.Timestamp("2023-09-30"),
        pd.Timestamp("2023-12-31"),
        pd.Timestamp("2024-03-31"),
        pd.Timestamp("2024-06-30"),
        pd.Timestamp("2024-09-30"),
    ]
    shares = pd.DataFrame(
        {
            "cik": "0000001750",
            "ticker": "AIR",
            "concept": "CommonStockSharesOutstanding",
            "value": [200_000_000.0, 200_000_000.0, 200_000_000.0, 200_000_000.0, 400_000_000.0],
            "period_start": [end - pd.Timedelta(days=90) for end in ends],
            "period_end": ends,
            "filed": filed,
            "form": "10-Q",
            "accession": "1",
        }
    )
    panel.to_parquet(tmp_path / "panel.parquet", index=False)
    bars.to_parquet(tmp_path / "bars.parquet", index=False)
    shares.to_parquet(tmp_path / "shares.parquet", index=False)
    validation = tmp_path / "size_validation.json"
    validation.write_text(json.dumps({"split_correction_validated": correction}), encoding="utf-8")


def test_feature_panel_has_the_39_columns_and_the_split_correction(monkeypatch, tmp_path):
    _folder(tmp_path, correction=True)
    monkeypatch.setattr(config, "BARS_PARQUET", tmp_path / "missing-bars.parquet")
    monkeypatch.setattr(config, "SIZE_VALIDATION_JSON", tmp_path / "size_validation.json")
    written = write_quarterly_feature_panel(tmp_path)
    assert written == [tmp_path / "quarterly_feature_panel_3_2024.parquet"]
    assert nowcast_feature_panel_name(NOW_Q) == "quarterly_feature_panel_3_2024.parquet"
    frame = pd.read_parquet(written[0])
    assert list(frame.columns) == ["cik", "ticker", "now_q", "now_year", "timepoint_a", "date_a", "fresh_at_a", "filing_form", *feature_columns(True)]
    assert frame["fresh_at_a"].tolist() == [True]
    assert frame["book_to_market"].iloc[0] == 1.0
    assert frame["earnings_yield"].iloc[0] == 0.1
    assert np.isclose(frame["log_market_cap"].iloc[0], np.log(4_000_000_000))
    assert np.isclose(frame["log_price"].iloc[0], np.log(20))
    assert np.isclose(frame["log_dollar_volume_60d"].iloc[0], np.log1p(10000))
    assert np.isclose(frame["turnover_60d"].iloc[0], 10000 / 4_000_000_000)
    assert frame["price_under_5"].iloc[0] == 0.0


def test_feature_panel_leaves_valuation_uncorrected_when_the_check_failed(monkeypatch, tmp_path):
    _folder(tmp_path, correction=False)
    monkeypatch.setattr(config, "BARS_PARQUET", tmp_path / "missing-bars.parquet")
    monkeypatch.setattr(config, "SIZE_VALIDATION_JSON", tmp_path / "size_validation.json")
    frame = pd.read_parquet(write_quarterly_feature_panel(tmp_path)[0])
    assert frame["book_to_market"].iloc[0] == 2.0
    assert frame["earnings_yield"].iloc[0] == 0.2
    assert np.isclose(frame["log_market_cap"].iloc[0], np.log(4_000_000_000))


def test_missing_panel_writes_nothing(tmp_path):
    assert write_quarterly_feature_panel(tmp_path) == []


def test_feature_panel_drops_a_name_below_two_billion(monkeypatch, tmp_path):
    _folder(tmp_path, correction=True)
    shares = pd.read_parquet(tmp_path / "shares.parquet")
    shares["value"] = shares["value"] / 10
    shares.to_parquet(tmp_path / "shares.parquet", index=False)
    monkeypatch.setattr(config, "BARS_PARQUET", tmp_path / "missing-bars.parquet")
    monkeypatch.setattr(config, "SIZE_VALIDATION_JSON", tmp_path / "size_validation.json")
    frame = pd.read_parquet(write_quarterly_feature_panel(tmp_path)[0])
    assert frame.empty
