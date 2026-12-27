"""The v4 high-mover report keeps the mid-large universe and both return tails."""

from datetime import date

import pandas as pd

from research.high_mover_report_v4 import (
    band_table,
    build_payload,
    history_status,
    midlarge_universe,
    quarter_has_returns,
    render_html,
)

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
            "forward_return": -0.4,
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


def test_midlarge_universe_drops_small_caps_and_otc():
    universe = midlarge_universe(_scored(), _exchanges(), _sectors())
    assert set(universe["ticker"]) == {f"T{index:02d}" for index in range(N)}
    assert universe["rank"].tolist() == list(range(1, N + 1))
    assert universe.loc[universe["ticker"] == "T59", "high_mover"].iloc[0]
    assert not bool(universe.loc[universe["ticker"] == "T53", "high_mover"].iloc[0])
    assert int(universe["high_mover"].sum()) == 6


def test_high_mover_tails_are_the_lowest_and_highest_returns():
    payload = build_payload(
        {"2026Q3": _scored()},
        _exchanges(),
        _sectors(),
        as_of=date(2026, 12, 26),
        display_quarters=("2026Q3",),
    )
    block = payload["by_quarter"]["2026Q3"]
    assert block["complete"]
    assert block["universe_n"] == N
    assert [row["ticker"] for row in block["roster"]] == [f"T{index:02d}" for index in range(59, 53, -1)]
    assert block["losers"][0]["ticker"] == "T54"
    assert block["gainers"][0]["ticker"] == "T59"
    assert len(block["members"]) == N
    band10 = next(row for row in block["bands"] if row["band"] == 10)
    assert band10["losers"][0]["return"] <= band10["gainers"][0]["return"]
    assert band10["gainers"][0]["ticker"] == "T59"


def test_unfinished_quarter_hides_realized_tails():
    payload = build_payload(
        {"2026Q4": _scored()},
        _exchanges(),
        _sectors(),
        as_of=date(2026, 12, 26),
        display_quarters=("2026Q4",),
    )
    block = payload["by_quarter"]["2026Q4"]
    assert not block["complete"]
    assert block["losers"] == []
    assert block["gainers"] == []
    assert block["roster"][0]["return"] is None


def test_history_status_paints_both_tails():
    worst = pd.Series({"high_mover": True, "return_band": 1})
    best = pd.Series({"high_mover": True, "return_band": 10})
    mid = pd.Series({"high_mover": True, "return_band": 5})
    clear = pd.Series({"high_mover": False, "return_band": 1})
    assert history_status(worst, True) == "worst"
    assert history_status(best, True) == "best"
    assert history_status(mid, True) == "moved"
    assert history_status(clear, True) == "blank"
    assert history_status(worst, False) == "blank"


def test_render_html_uses_the_high_mover_name():
    payload = build_payload(
        {"2026Q3": _scored()},
        _exchanges(),
        _sectors(),
        as_of=date(2026, 12, 26),
        display_quarters=("2026Q3",),
    )
    html = render_html(payload)
    assert "High-mover report v4" in html
    assert "Top gainers" in html
    assert "Top losers" in html
    assert "Landmine report" not in html
    universe = midlarge_universe(_scored(), _exchanges(), _sectors())
    assert quarter_has_returns(universe, "2026Q3", date(2026, 12, 26))
    assert band_table(universe, True)
