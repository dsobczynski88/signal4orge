from datetime import date

import duckdb
import numpy as np
import pandas as pd
import pytest

from research.landmine import config
from research.landmine.labels import (
    add_targets,
    find_split_breaks,
    nearest_split_ratio,
    rebuild_forward_returns,
)

NOW_Q = config.quarter_index(2021, 1)
FETCHED = pd.Timestamp("2026-09-01 12:00")


def _bars(ticker: str, start: str, end: str, step: float = 1.0, skip=None, fetched=FETCHED) -> pd.DataFrame:
    days = pd.bdate_range(start, end)
    if skip is not None:
        days = days[~((days >= skip[0]) & (days <= skip[1]))]
    close = 100 + step * np.arange(len(days))
    return pd.DataFrame(
        {"ticker": ticker, "trading_date": days.date, "close": close, "volume": 1000, "fetched_at": fetched}
    )


def _close(bars: pd.DataFrame, ticker: str, on: str) -> float:
    b = bars[(bars["ticker"] == ticker) & (bars["trading_date"] <= date.fromisoformat(on))]
    return float(b.sort_values("trading_date")["close"].iloc[-1])


@pytest.fixture()
def rebuilt():
    tenx = _bars("FFF", "2020-10-01", "2021-06-30")
    tenx.loc[tenx["trading_date"] >= date(2021, 2, 16), "close"] *= 10
    bars = pd.concat(
        [
            _bars("SPY", "2020-10-01", "2021-06-30", step=0.5),
            _bars("AAA", "2020-10-01", "2021-06-30"),
            _bars("BBB", "2020-10-01", "2021-02-26"),
            _bars("CCC", "2020-10-01", "2021-06-30", skip=("2021-03-01", "2021-04-15")),
            _bars("DDD", "2020-10-01", "2021-01-04"),
            _bars("EEE", "2020-10-01", "2021-03-10", fetched=pd.Timestamp("2021-03-11 09:00")),
            tenx,
        ],
        ignore_index=True,
    )
    tickers = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF", "ZZZ"]
    panel = pd.DataFrame(
        {
            "cik": [f"{i:010d}" for i in range(len(tickers))],
            "ticker": tickers,
            "now_q": NOW_Q,
            "now_year": 2021,
            "timepoint_a": date(2021, 1, 15),
            "stored_forward_return": np.nan,
        }
    )
    con = duckdb.connect()
    con.register("bars", bars)
    con.register("panel", panel)
    breaks = find_split_breaks(con)
    con.register("breaks", breaks[breaks["breaking"]][["ticker", "trading_date"]])
    out = rebuild_forward_returns(con).set_index("ticker")
    return bars, breaks, out


def test_return_matches_a_hand_calculation(rebuilt):
    bars, _, out = rebuilt
    expected = _close(bars, "AAA", "2021-03-31") / _close(bars, "AAA", "2021-01-15") - 1
    assert out.loc["AAA", "label_status"] == "ok"
    assert out.loc["AAA", "forward_return"] == pytest.approx(expected)
    spy = _close(bars, "SPY", "2021-03-31") / _close(bars, "SPY", "2021-01-15") - 1
    assert out.loc["AAA", "spy_return"] == pytest.approx(spy)


def test_delisting_inside_the_horizon_uses_the_last_close(rebuilt):
    bars, _, out = rebuilt
    expected = _close(bars, "BBB", "2021-02-26") / _close(bars, "BBB", "2021-01-15") - 1
    assert out.loc["BBB", "label_status"] == "ended_early"
    assert out.loc["BBB", "forward_return"] == pytest.approx(expected)


def test_unusable_rows_get_no_return(rebuilt):
    _, _, out = rebuilt
    expected = {"CCC": "gap", "DDD": "stale_at_a", "EEE": "fetch_boundary", "FFF": "split_break", "ZZZ": "no_bars"}
    for ticker, status in expected.items():
        assert out.loc[ticker, "label_status"] == status, ticker
        assert np.isnan(out.loc[ticker, "forward_return"]), ticker


def test_tenfold_jump_is_a_breaking_split(rebuilt):
    _, breaks, _ = rebuilt
    hit = breaks[breaks["ticker"] == "FFF"]
    assert len(hit) == 1
    assert hit["split_factor"].iloc[0] == 10
    assert bool(hit["breaking"].iloc[0])


def test_nearest_split_ratio():
    got = nearest_split_ratio(np.array([2.01, 0.249, 1.5, 6.71, 1.3, 2.2, 0.0]))
    assert list(got) == [2.0, -4.0, 1.5, 7.0, 0.0, 0.0, 0.0]


def test_bottom_tenth_is_within_quarter_and_needs_enough_names():
    big = pd.DataFrame({"now_q": 1, "forward_return": np.arange(100) / 100.0})
    small = pd.DataFrame({"now_q": 2, "forward_return": np.arange(20) / 100.0})
    df = pd.concat([big, small], ignore_index=True)
    df["label_status"] = "ok"
    df["excess_return"] = df["forward_return"]
    out = add_targets(df)
    q1 = out[out["now_q"] == 1]
    assert q1["eligible"].all()
    assert q1["y_bottom10"].sum() == 10
    assert set(q1.loc[q1["y_bottom10"] == 1, "forward_return"]) == set(np.arange(10) / 100.0)
    assert not out.loc[out["now_q"] == 2, "eligible"].any()
    assert out.loc[out["now_q"] == 2, "y_bottom10"].isna().all()
