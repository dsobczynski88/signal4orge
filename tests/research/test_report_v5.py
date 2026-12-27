"""The v5 goldmine report keeps the mid-large universe and last quarter's top-gainer distribution."""

from datetime import date

import pandas as pd

from research.reports.goldmine.report_v5 import (
    build_payload,
    gainer_distribution,
    goldmine_universe,
    history_status,
    quarter_has_returns,
    render_html,
)
from research.reports.goldmine.study import TARGET, add_goldmine_label

N = 60


def _scored() -> pd.DataFrame:
    rows = []
    for index in range(N):
        rows.append(
            {
                "ticker": f"T{index:02d}",
                "score": float(index),
                "market_cap": 3_000_000_000,
                "price_as_traded": 20.0 + index,
                "forward_return": (index - 30) / 40,
                "timepoint_a": pd.Timestamp("2026-07-01"),
            }
        )
    rows.append(
        {
            "ticker": "SMALL",
            "score": 99.0,
            "market_cap": 500_000_000,
            "price_as_traded": 8.0,
            "forward_return": 0.8,
            "timepoint_a": pd.Timestamp("2026-07-01"),
        }
    )
    rows.append(
        {
            "ticker": "OTCX",
            "score": 98.0,
            "market_cap": 5_000_000_000,
            "price_as_traded": 12.0,
            "forward_return": 0.5,
            "timepoint_a": pd.Timestamp("2026-07-01"),
        }
    )
    return pd.DataFrame(rows)


def _exchanges() -> pd.DataFrame:
    rows = [{"ticker": f"T{index:02d}", "exchange": "NYSE" if index % 2 == 0 else "Nasdaq"} for index in range(N)]
    rows.append({"ticker": "SMALL", "exchange": "NYSE"})
    rows.append({"ticker": "OTCX", "exchange": "OTC"})
    return pd.DataFrame(rows)


def _sectors() -> pd.DataFrame:
    return pd.DataFrame({"ticker": [f"T{index:02d}" for index in range(N)], "sector": ["Technology"] * N})


def test_goldmine_label_is_the_top_tenth_inside_the_quarter():
    rows = pd.DataFrame(
        {
            "now_q": [1] * 50,
            "forward_return": [index / 100 for index in range(50)],
        }
    )
    labeled = add_goldmine_label(rows)
    expected = labeled["forward_return"].rank(pct=True, method="average") >= 0.90
    assert labeled[TARGET].tolist() == expected.astype(float).tolist()
    assert labeled.loc[labeled["forward_return"].idxmax(), TARGET] == 1
    assert labeled.loc[labeled["forward_return"].idxmin(), TARGET] == 0


def test_goldmine_universe_drops_small_caps_and_otc():
    universe = goldmine_universe(_scored(), _exchanges(), _sectors())
    assert set(universe["ticker"]) == {f"T{index:02d}" for index in range(N)}
    assert universe["rank"].tolist() == list(range(1, N + 1))
    assert universe.loc[universe["ticker"] == "T59", "goldmine"].iloc[0]
    assert not bool(universe.loc[universe["ticker"] == "T53", "goldmine"].iloc[0])
    assert int(universe["goldmine"].sum()) == 6


def test_last_quarter_gainer_distribution_shares():
    payload = build_payload(
        {"2026Q2": _scored(), "2026Q3": _scored()},
        _exchanges(),
        _sectors(),
        as_of=date(2026, 12, 26),
        display_quarters=("2026Q3",),
    )
    last = payload["by_quarter"]["2026Q3"]["last_quarter"]
    universe = goldmine_universe(_scored(), _exchanges(), _sectors())
    expected = int(universe["top_gainer"].sum())
    assert last["quarter"] == "2026Q2"
    assert last["complete"]
    assert last["gainers_total"] == expected
    band10 = next(row for row in last["bands"] if row["band"] == 10)
    assert band10["tickers_in_band"] == int((universe["score_band"] == 10).sum())
    assert band10["gainers_in_band"] >= 1
    assert band10["share"] == band10["gainers_in_band"] / band10["tickers_in_band"]
    for row in last["bands"]:
        assert row["share"] == row["gainers_in_band"] / row["tickers_in_band"]
    assert gainer_distribution(universe, True)[-1]["tickers_in_band"] == band10["tickers_in_band"]


def test_unfinished_last_quarter_hides_the_distribution():
    payload = build_payload(
        {"2026Q3": _scored(), "2026Q4": _scored()},
        _exchanges(),
        _sectors(),
        as_of=date(2026, 8, 1),
        display_quarters=("2026Q4",),
    )
    block = payload["by_quarter"]["2026Q4"]
    assert not block["complete"]
    assert block["roster"][0]["return"] is None
    assert not block["last_quarter"]["complete"]
    assert block["last_quarter"]["bands"] == []


def test_history_status_paints_goldmine_outcomes():
    best = pd.Series({"goldmine": True, "top_gainer": True, "return_band": 10})
    missed = pd.Series({"goldmine": True, "top_gainer": False, "return_band": 4})
    clear = pd.Series({"goldmine": False, "top_gainer": True, "return_band": 10})
    assert history_status(best, True) == "best"
    assert history_status(missed, True) == "missed"
    assert history_status(clear, True) == "blank"
    assert history_status(best, False) == "blank"


def test_render_html_uses_the_goldmine_title():
    payload = build_payload(
        {"2026Q2": _scored(), "2026Q3": _scored()},
        _exchanges(),
        _sectors(),
        as_of=date(2026, 12, 26),
        display_quarters=("2026Q3",),
    )
    html = render_html(payload)
    assert "signal4orge: Quarterly goldmining results" in html
    assert "Last quarter's results: Top Gainers Distribution" in html
    assert "Total tickers in band" in html
    assert "Top gainer share" in html
    assert "All top gainers" not in html
    assert "Prediction quarter" in html
    assert "Analyze" in html
    assert "High-mover report" not in html
    assert "Top losers" not in html
    universe = goldmine_universe(_scored(), _exchanges(), _sectors())
    assert quarter_has_returns(universe, "2026Q3", date(2026, 12, 26))
    assert payload["by_quarter"]["2026Q3"]["roster"][0]["ticker"] == "T59"
