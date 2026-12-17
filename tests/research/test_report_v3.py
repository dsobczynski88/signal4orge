"""The v3 report's flag cut, sector counts, and return medians, on a fake frame."""

import math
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
    rebuild_q3_returns,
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


def test_q3_return_prefers_the_raw_bar_and_rejects_a_stale_close(tmp_path):
    raw = tmp_path / "raw.parquet"
    derived = tmp_path / "derived.parquet"
    pd.DataFrame(
        {"ticker": ["AAA"], "trading_date": [pd.Timestamp("2026-09-30")], "close": [80.0]}
    ).to_parquet(raw, index=False)
    pd.DataFrame(
        {
            "ticker": ["AAA", "AAA", "BBB"],
            "trading_date": [
                pd.Timestamp("2026-07-06"),
                pd.Timestamp("2026-09-30"),
                pd.Timestamp("2026-07-06"),
            ],
            "close": [100.0, 50.0, 20.0],
        }
    ).to_parquet(derived, index=False)
    rows = pd.DataFrame(
        {
            "ticker": ["AAA", "BBB"],
            "timepoint_a": [pd.Timestamp("2026-07-06"), pd.Timestamp("2026-07-06")],
        }
    )
    got = rebuild_q3_returns(rows, raw, derived, horizon=date(2026, 9, 30))
    assert got.iloc[0] == pytest.approx(80.0 / 100.0 - 1.0)
    assert pd.isna(got.iloc[1])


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
    assert [row["ticker"] for row in tech["flagged"]] == ["AAA", "CCC"]
    assert tech["flagged"][0]["indices"] == ["Dow 30", "S&P 500"]
    assert tech["flagged"][1]["indices"] == []
    assert [row["ticker"] for row in tech["clear"]] == ["BBB"]
    assert [row["ticker"] for row in unknown["clear"]] == ["ZZZ"]
    assert block["universe_n"] == 4
    tech_points = [
        point for point in payload["q3_performance"]["points"] if point["sector"] == "Technology"
    ]
    assert len(tech_points) == 3
    aaa = next(point for point in tech_points if point["return"] == pytest.approx(-0.20))
    assert aaa["flagged"] is True
    assert aaa["ticker"] == "AAA"
    assert aaa["rank"] == 1
    assert aaa["indices"] == ["Dow 30", "S&P 500"]
    ccc = next(point for point in tech_points if point["return"] == pytest.approx(-0.10))
    assert ccc["indices"] == []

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
    assert "How Q3 2026 flags did" in page
    assert "q3_performance" in page
    assert "2026Q4" in page
    assert 'id="band-rows"' in page
    assert "worst 10%" in page
    assert "The list stays when the cursor moves away." in page
    assert "× base rate" in page
    assert "the base rate" in page
    assert "The hit rate is the flagged names in the selected rank bin" in page
    assert "Not flagged" not in page
    assert 'id="exchange-pills"' in page
    assert "<th>Exchange</th>" not in page
    q3 = payload["q3_performance"]["views"]
    assert q3["All"]["flagged_n"] == 2
    assert q3["All"]["flagged_median"] == pytest.approx(-0.15)
    assert q3["All"]["clear_median"] == pytest.approx(0.075)
    assert q3["S&P 500"]["flagged_n"] == 1
    assert q3["Dow 30"]["flagged_n"] == 1
    assert q3["Nasdaq-100"]["flagged_n"] == 0


def test_roster_keeps_universe_rank_and_colors_finished_flags():
    constituents = pd.DataFrame(
        {"ticker": ["AAA", "AAA", "BBB"], "index": ["S&P 500", "Dow 30", "Nasdaq-100"]}
    )
    sectors = pd.DataFrame(
        {"ticker": ["AAA", "BBB", "CCC"], "sector": ["Technology", "Healthcare", "Technology"]}
    )

    def row(ticker, score, rank, flagged, label):
        return {
            "ticker": ticker,
            "score": score,
            "rank": rank,
            "flagged": flagged,
            "timepoint_a": "2026-10-05",
            "forward_return": -0.1,
            "y_bottom10": label,
        }

    scored = {
        "2026Q4": _scored(
            quarter_id("2026Q4"),
            [row("CCC", 0.9, 1, True, None), row("AAA", 0.8, 2, True, None), row("BBB", 0.2, 3, False, None)],
        ),
        "2026Q3": _scored(
            quarter_id("2026Q3"),
            [row("AAA", 0.7, 1, True, 1.0), row("CCC", 0.4, 2, False, 0.0)],
        ),
        "2026Q2": _scored(quarter_id("2026Q2"), [row("AAA", 0.6, 1, True, 0.0)]),
        "2026Q1": _scored(quarter_id("2026Q1"), [row("AAA", 0.5, 1, True, None)]),
    }
    bars = pd.DataFrame(columns=["ticker", "trading_date", "close"])
    payload = build_payload(
        scored,
        {"2026Q1": False, "2026Q2": True, "2026Q3": True, "2026Q4": False},
        constituents,
        sectors,
        bars,
        display_quarters=("2026Q4",),
        constituents_as_of="2026-12-15",
        generated="2026-12-15",
    )
    roster = payload["by_quarter"]["2026Q4"]["roster"]
    assert [item["ticker"] for item in roster] == ["CCC", "AAA"]
    assert [item["rank"] for item in roster] == [1, 2]
    aaa = roster[1]
    assert aaa["indices"] == ["Dow 30", "S&P 500"]
    assert aaa["sector"] == "Technology"
    assert aaa["predicted"] == {"quarter": "2026Q4", "status": "predicted"}
    by_quarter = {item["quarter"]: item["status"] for item in aaa["history"]}
    assert list(by_quarter) == ["2025Q4", "2026Q1", "2026Q2", "2026Q3"]
    assert by_quarter["2025Q4"] == "blank"
    assert by_quarter["2026Q1"] == "blank"
    assert by_quarter["2026Q2"] == "missed"
    assert by_quarter["2026Q3"] == "confirmed"
    assert roster[0]["indices"] == []
    assert aaa["price"] is None
    assert aaa["venue"] == "Other"
    page = render_html(payload)
    assert 'id="roster"' in page
    assert 'id="analyze"' in page
    assert "Predicted Quarter" in page
    assert "Last price" in page
    assert '["NYSE", "OTC"]' in page


def test_roster_keeps_as_traded_price_and_listing():
    constituents = pd.DataFrame({"ticker": ["AAA"], "index": ["S&P 500"]})
    sectors = pd.DataFrame({"ticker": ["AAA", "OTCM"], "sector": ["Technology", "Technology"]})
    exchanges = pd.DataFrame({"ticker": ["AAA", "OTCM"], "exchange": ["NYSE", "OTC"]})
    scored = {
        "2026Q4": _scored(
            quarter_id("2026Q4"),
            [
                {
                    "ticker": "AAA",
                    "score": 0.9,
                    "rank": 1,
                    "flagged": True,
                    "timepoint_a": "2026-10-05",
                    "forward_return": None,
                    "price_as_traded": 18.5,
                    "log_price": 9.9,
                },
                {
                    "ticker": "OTCM",
                    "score": 0.8,
                    "rank": 2,
                    "flagged": True,
                    "timepoint_a": "2026-10-05",
                    "forward_return": None,
                    "log_price": math.log(0.42),
                },
            ],
        )
    }
    bars = pd.DataFrame(columns=["ticker", "trading_date", "close"])
    payload = build_payload(
        scored,
        {},
        constituents,
        sectors,
        bars,
        exchanges=exchanges,
        display_quarters=("2026Q4",),
    )
    roster = {item["ticker"]: item for item in payload["by_quarter"]["2026Q4"]["roster"]}
    assert roster["AAA"]["price"] == pytest.approx(18.5)
    assert roster["AAA"]["venue"] == "NYSE"
    assert roster["AAA"]["indices"] == ["S&P 500"]
    assert roster["OTCM"]["price"] == pytest.approx(0.42)
    assert roster["OTCM"]["venue"] == "OTC"
    page = render_html(payload)
    assert "Last price" in page
    assert '["NYSE", "OTC"]' in page


def test_exchange_columns_split_otc_nyse_and_nasdaq():
    constituents = pd.DataFrame({"ticker": ["AAA"], "index": ["S&P 500"]})
    sectors = pd.DataFrame(
        {"ticker": ["AAA", "OTCM", "BIG"], "sector": ["Technology", "Technology", "Technology"]}
    )
    exchanges = pd.DataFrame(
        {"ticker": ["AAA", "OTCM", "BIG"], "exchange": ["NYSE", "OTC", "Nasdaq"]}
    )
    scored = {
        "2026Q4": _scored(
            quarter_id("2026Q4"),
            [
                {"ticker": "AAA", "score": 0.2, "rank": 3, "flagged": False, "timepoint_a": "2026-10-05", "forward_return": None},
                {"ticker": "OTCM", "score": 0.9, "rank": 1, "flagged": True, "timepoint_a": "2026-10-05", "forward_return": None},
                {"ticker": "BIG", "score": 0.8, "rank": 2, "flagged": True, "timepoint_a": "2026-10-05", "forward_return": None},
            ],
        )
    }
    bars = pd.DataFrame(
        {
            "ticker": ["AAA", "OTCM", "BIG"],
            "trading_date": [pd.Timestamp("2026-10-05")] * 3,
            "close": [10.0, 10.0, 10.0],
        }
    )
    payload = build_payload(
        scored,
        {},
        constituents,
        sectors,
        bars,
        exchanges=exchanges,
        display_quarters=("2026Q4",),
    )
    tech = payload["by_quarter"]["2026Q4"]["sectors"][0]
    assert tech["counts"]["OTC"] == {"flagged": 1, "members": 1}
    assert tech["counts"]["NYSE"] == {"flagged": 0, "members": 1}
    assert tech["counts"]["Nasdaq"] == {"flagged": 1, "members": 1}
    assert tech["counts"]["Other"] == {"flagged": 0, "members": 0}
    assert tech["flagged"][0]["exchange"] == "OTC"
    venues = {row["venue"]: row["n"] for row in payload["by_quarter"]["2026Q4"]["listings"]}
    assert venues == {"Nasdaq": 1, "NYSE": 1, "OTC": 1}
