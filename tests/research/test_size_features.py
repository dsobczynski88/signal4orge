from datetime import date

import duckdb
import numpy as np
import pandas as pd
import pytest

from research.landmine.size_features import (
    dollar_volume_features,
    infer_splits,
    market_cap_features,
    validate_known_splits,
)

AAPL = "0000320193"


def _series(cik: str, rows: list[tuple[str, str, float]]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "cik": cik,
            "concept": "CommonStockSharesOutstanding",
            "period_end": pd.to_datetime([r[0] for r in rows]),
            "filed": pd.to_datetime([r[1] for r in rows]),
            "value": [r[2] for r in rows],
        }
    )


def test_forward_and_reverse_splits_rebase_earlier_counts():
    s = _series(
        "0000000001",
        [
            ("2020-03-31", "2020-05-01", 1000.0),
            ("2020-06-30", "2020-08-01", 1010.0),
            ("2020-09-30", "2020-11-01", 4040.0),
            ("2020-12-31", "2021-02-01", 4050.0),
            ("2021-03-31", "2021-05-01", 405.0),
            ("2021-06-30", "2021-08-01", 410.0),
        ],
    )
    out, splits = infer_splits(s)
    assert list(splits["multiplier"]) == pytest.approx([4.0, 0.1])
    assert list(out["basis_factor"]) == pytest.approx([0.4, 0.4, 0.1, 0.1, 1.0, 1.0])
    first = splits.iloc[0]
    assert first["p1"] == pd.Timestamp("2020-06-30")
    assert first["p2"] == pd.Timestamp("2020-09-30")
    assert first["f2"] == pd.Timestamp("2020-11-01")


def test_issuance_off_a_split_ratio_is_not_a_split():
    s = _series(
        "0000000002",
        [
            ("2020-03-31", "2020-05-01", 1000.0),
            ("2020-06-30", "2020-08-01", 1700.0),
            ("2020-09-30", "2020-11-01", 1720.0),
        ],
    )
    out, splits = infer_splits(s)
    assert splits.empty
    assert (out["basis_factor"] == 1.0).all()


def test_apple_fixture_with_a_count_filed_in_thousands():
    s = _series(
        AAPL,
        [
            ("2013-12-28", "2014-01-28", 892_447_000.0),
            ("2014-03-29", "2014-04-24", 861_745.0),
            ("2014-06-28", "2014-07-23", 5_989_171_000.0),
            ("2014-09-27", "2014-10-27", 5_866_161_000.0),
            ("2020-06-27", "2020-07-31", 4_275_634_000.0),
            ("2020-09-26", "2020-10-30", 16_976_763_000.0),
        ],
    )
    out, splits = infer_splits(s)
    assert list(splits["multiplier"]) == pytest.approx([7.0, 4.0])
    assert out["basis_factor"].iloc[0] == pytest.approx(28.0)
    check = validate_known_splits(splits)
    assert check.loc[check["ticker"] == "AAPL", "found"].all()


def test_market_cap_and_price_use_only_splits_after_their_dates():
    s = _series(
        "0000000003",
        [
            ("2020-03-31", "2020-05-01", 1000.0),
            ("2020-06-30", "2020-08-01", 4000.0),
            ("2020-09-30", "2020-11-01", 4000.0),
        ],
    )
    series, splits = infer_splits(s)
    rows = pd.DataFrame(
        {
            "cik": "0000000003",
            "now_q": [1, 2],
            "timepoint_a": pd.to_datetime(["2020-05-15", "2020-11-15"]),
            "close_a": [25.0, 30.0],
        }
    )
    out = market_cap_features(duckdb.connect(), rows, series, splits).sort_values("now_q")
    before, after = out.iloc[0], out.iloc[1]
    assert before["market_cap"] == pytest.approx(25.0 * 1000 * 4)
    assert before["price_as_traded"] == pytest.approx(100.0)
    assert after["market_cap"] == pytest.approx(30.0 * 4000)
    assert after["price_as_traded"] == pytest.approx(30.0)
    assert not after["split_window_ambiguous"]


def _toy_bars(after_a_volume: int, after_a_close: float) -> pd.DataFrame:
    days = pd.bdate_range("2021-01-01", "2021-12-31")
    a = pd.Timestamp("2021-08-02")
    close = 50 + np.sin(np.arange(len(days)) / 5.0)
    volume = 1000 + (np.arange(len(days)) % 7) * 100
    df = pd.DataFrame({"ticker": "AAA", "trading_date": days.date, "close": close, "volume": volume})
    later = days > a
    df.loc[later, "volume"] = after_a_volume
    df.loc[later, "close"] = after_a_close
    return df


def test_liquidity_features_ignore_bars_after_timepoint_a():
    panel = pd.DataFrame({"cik": ["0000000004"], "now_q": [1], "ticker": ["AAA"], "timepoint_a": [date(2021, 8, 2)]})
    results = []
    for vol, px in ((1000, 50.0), (10**9, 999.0)):
        con = duckdb.connect()
        con.register("panel", panel)
        con.register("bars", _toy_bars(vol, px))
        results.append(dollar_volume_features(con).drop(columns=["cik", "now_q"]).iloc[0])
    pd.testing.assert_series_equal(results[0], results[1])

    bars = _toy_bars(1000, 50.0)
    upto = bars[bars["trading_date"] <= date(2021, 8, 2)].tail(30)
    expected = np.log1p(np.median(upto["close"] * upto["volume"]))
    assert results[0]["log_dollar_volume_30d"] == pytest.approx(expected)
