"""The v3 report's flag cut, sector counts, and return medians, on a fake frame."""

from datetime import date

import pandas as pd
import pytest

from research.landmine_report_v3 import (
    build_payload,
    canon,
    flag_worst_tenth,
    median_by_flag,
    prior_quarter_labels,
    quarter_id,
    quarter_is_complete,
    render_html,
    sector_index_counts,
    sector_lists,
    trailing_returns,
)


def test_canon_rewrites_share_class_punctuation():
    assert canon("brk.b") == "BRK-B"
    assert canon("BRK/B") == "BRK-B"


def test_flag_worst_tenth_keeps_only_scores_above_the_boundary():
    scores = pd.Series(range(10), dtype=float)
    flagged = flag_worst_tenth(scores)
    assert int(flagged.sum()) == 1
    assert bool(flagged.iloc[-1])
    assert not bool(flagged.iloc[-2])


def test_sector_counts_and_drilldown_dedupe_a_name_in_two_indices():
    members = pd.DataFrame(
        [
            {"sector": "Technology", "index": "S&P 500", "ticker": "AAA", "flagged": True, "score": 0.9, "rank": 1},
            {"sector": "Technology", "index": "Dow 30", "ticker": "AAA", "flagged": True, "score": 0.9, "rank": 1},
            {"sector": "Technology", "index": "S&P 500", "ticker": "BBB", "flagged": False, "score": 0.1, "rank": 20},
        ]
    )
    counts = sector_index_counts(members).set_index(["sector", "index"])
    assert counts.loc[("Technology", "S&P 500"), "flagged_n"] == 1
    assert counts.loc[("Technology", "S&P 500"), "member_n"] == 2
    assert counts.loc[("Technology", "Dow 30"), "member_n"] == 1

    lists = sector_lists(members)
    flagged = lists["Technology"]["flagged"]
    assert len(flagged) == 1
    assert flagged[0]["ticker"] == "AAA"
    assert flagged[0]["indices"] == ["Dow 30", "S&P 500"]
    assert [row["ticker"] for row in lists["Technology"]["clear"]] == ["BBB"]


def test_trailing_return_stops_at_the_asof_bar():
    bars = pd.DataFrame(
        {
            "ticker": ["AAA"] * 5,
            "trading_date": pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-05", "2026-01-06", "2026-01-07"]),
            "close": [10.0, 11.0, 12.0, 13.0, 99.0],
        }
    )
    asks = pd.DataFrame({"ticker": ["AAA"], "asof": [pd.Timestamp("2026-01-06")]})
    got = trailing_returns(bars, asks, sessions=2)
    assert got.iloc[0] == pytest.approx(13.0 / 11.0 - 1.0)
    short = trailing_returns(bars.iloc[:2], asks, sessions=2)
    assert pd.isna(short.iloc[0])


def test_median_by_flag_skips_missing_values():
    rows = pd.DataFrame(
        {
            "sector": ["Technology", "Technology", "Technology", "Technology"],
            "flagged": [True, True, False, False],
            "ret": [0.10, None, -0.20, 0.0],
        }
    )
    record = median_by_flag(rows, "ret", ["Technology"])[0]
    assert record["flagged_median"] == pytest.approx(0.10)
    assert record["flagged_n"] == 1
    assert record["clear_median"] == pytest.approx(-0.10)
    assert record["clear_n"] == 2


def test_quarter_completion_and_prior_labels():
    now_q = quarter_id("2026Q3")
    rows = pd.DataFrame(
        {
            "now_q": [now_q] * 50,
            "label_status": ["ok"] * 50,
            "forward_return": [0.01] * 50,
        }
    )
    assert quarter_is_complete(rows, date(2026, 12, 15))
    assert not quarter_is_complete(rows, date(2026, 9, 1))
    assert not quarter_is_complete(rows.iloc[:10], date(2026, 12, 15))
    assert prior_quarter_labels("2026Q4") == ["2026Q3", "2026Q2"]


def _scored(quarter_id: int, rows: list[dict]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    frame["now_q"] = quarter_id
    return frame


def test_payload_counts_trailing_and_realized_medians():
    constituents = pd.DataFrame(
        {
            "ticker": ["AAA", "AAA", "BBB"],
            "index": ["S&P 500", "Dow 30", "S&P 500"],
        }
    )
    sectors = pd.DataFrame(
        {"ticker": ["AAA", "BBB", "CCC"], "sector": ["Technology", "Technology", "Technology"]}
    )
    q4 = quarter_id("2026Q4")
    q3 = quarter_id("2026Q3")
    q2 = quarter_id("2026Q2")
    scored = {
        "2026Q4": _scored(
            q4,
            [
                {"ticker": "AAA", "score": 0.8, "rank": 1, "flagged": True, "timepoint_a": "2026-10-05", "forward_return": None},
                {"ticker": "CCC", "score": 0.9, "rank": 2, "flagged": True, "timepoint_a": "2026-10-05", "forward_return": None},
                {"ticker": "BBB", "score": 0.1, "rank": 3, "flagged": False, "timepoint_a": "2026-10-05", "forward_return": None},
                {"ticker": "ZZZ", "score": 0.2, "rank": 4, "flagged": False, "timepoint_a": "2026-10-05", "forward_return": None},
            ],
        ),
        "2026Q3": _scored(
            q3,
            [
                {"ticker": "AAA", "score": 0.8, "rank": 1, "flagged": True, "timepoint_a": "2026-07-06", "forward_return": -0.20},
                {"ticker": "CCC", "score": 0.85, "rank": 2, "flagged": True, "timepoint_a": "2026-07-06", "forward_return": -0.10},
                {"ticker": "BBB", "score": 0.1, "rank": 3, "flagged": False, "timepoint_a": "2026-07-06", "forward_return": 0.10},
                {"ticker": "ZZZ", "score": 0.05, "rank": 4, "flagged": False, "timepoint_a": "2026-07-06", "forward_return": 0.05},
            ],
        ),
        "2026Q2": _scored(
            q2,
            [
                {"ticker": "AAA", "score": 0.7, "rank": 1, "flagged": True, "timepoint_a": "2026-04-06", "forward_return": -0.40},
                {"ticker": "CCC", "score": 0.75, "rank": 2, "flagged": True, "timepoint_a": "2026-04-06", "forward_return": -0.20},
                {"ticker": "BBB", "score": 0.2, "rank": 3, "flagged": False, "timepoint_a": "2026-04-06", "forward_return": 0.20},
                {"ticker": "ZZZ", "score": 0.05, "rank": 4, "flagged": False, "timepoint_a": "2026-04-06", "forward_return": 0.05},
            ],
        ),
    }
    days = pd.bdate_range("2025-01-01", "2026-10-05")
    bars = pd.DataFrame(
        {
            "ticker": ["AAA"] * len(days) + ["BBB"] * len(days) + ["CCC"] * len(days) + ["ZZZ"] * len(days),
            "trading_date": list(days) * 4,
            "close": (
                list(range(100, 100 + len(days)))
                + list(range(50, 50 + len(days)))
                + list(range(80, 80 + len(days)))
                + list(range(40, 40 + len(days)))
            ),
        }
    )
    payload = build_payload(
        scored,
        {"2026Q2": True, "2026Q3": True, "2026Q4": False},
        constituents,
        sectors,
        bars,
        display_quarters=("2026Q4",),
        constituents_as_of="2026-12-15",
        generated="2026-12-15",
    )
    block = payload["by_quarter"]["2026Q4"]
    tech = block["sectors"][0]
    assert tech["sector"] == "Technology"
    assert tech["counts"]["S&P 500"] == {"flagged": 1, "members": 2}
    assert tech["counts"]["Dow 30"] == {"flagged": 1, "members": 1}
    assert tech["counts"]["Nasdaq-100"] == {"flagged": 0, "members": 0}
    assert tech["counts"]["Total"] == {"flagged": 2, "members": 3}
    unknown = next(row for row in block["sectors"] if row["sector"] == "Unknown")
    assert unknown["counts"]["Total"] == {"flagged": 0, "members": 1}
    assert [row["ticker"] for row in tech["flagged"]] == ["AAA"]
    assert [row["ticker"] for row in tech["clear"]] == ["BBB"]
    assert block["universe_n"] == 4

    trailing = block["trailing"][0]
    assert trailing["flagged_n"] == 1
    assert trailing["clear_n"] == 1
    assert trailing["flagged_median"] is not None
    assert trailing["total_flagged_n"] == 2
    assert trailing["total_clear_n"] == 1
    assert trailing["total_flagged_median"] is not None
    unknown_trail = next(row for row in block["trailing"] if row["sector"] == "Unknown")
    assert unknown_trail["flagged_n"] == 0
    assert unknown_trail["total_clear_n"] == 1
    assert unknown_trail["total_clear_median"] is not None

    realized = block["realized"]
    assert realized["quarters"] == ["2026Q3", "2026Q2"]
    assert realized["omitted"] == []
    row = realized["rows"][0]
    assert row["flagged_median"] == pytest.approx(-0.30)
    assert row["clear_median"] == pytest.approx(0.15)
    assert row["total_flagged_median"] == pytest.approx(-0.20)
    assert row["total_clear_median"] == pytest.approx(0.15)
    assert row["total_flagged_n"] == 4
    assert row["total_clear_n"] == 2
    unknown_realized = next(item for item in realized["rows"] if item["sector"] == "Unknown")
    assert unknown_realized["flagged_n"] == 0
    assert unknown_realized["total_clear_median"] == pytest.approx(0.05)
    assert unknown_realized["total_clear_n"] == 2

    page = render_html(payload)
    assert "This avoid-list is not written yet" in page
    assert "Finnhub company news" in page
    assert "Tavily search" in page
    assert 'id="quarter"' in page
    assert "Index members" in page
    assert "total_flagged_median" in page
    assert "2026Q4" in page
