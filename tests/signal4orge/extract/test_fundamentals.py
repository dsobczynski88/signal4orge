"""Unit checks for as-of-A NI/revenue features."""

from __future__ import annotations

import unittest
from datetime import date

from signal4orge.extract.features.fundamentals import build_fundamental_features
from signal4orge.extract.features.timepoint import FactRecord, QuarterRef


def _usd(
    concept: str,
    period_end: date,
    filed: date,
    value: float,
    form: str = "10-Q",
    period_start: date | None = None,
) -> FactRecord:
    return FactRecord(
        concept=concept,
        unit="USD",
        value=value,
        period_end=period_end,
        period_start=period_start,
        filed=filed,
        form=form,
    )


class FundamentalFeatureTests(unittest.TestCase):
    def test_three_revenue_prints_and_margin_delta(self) -> None:
        as_of = date(2024, 4, 15)
        records = [
            _usd("Revenues", date(2023, 9, 30), date(2023, 10, 20), 100.0),
            _usd("Revenues", date(2023, 12, 31), date(2024, 1, 20), 110.0),
            _usd("Revenues", date(2024, 3, 31), date(2024, 4, 15), 132.0),
            _usd("NetIncomeLoss", date(2023, 12, 31), date(2024, 1, 20), 11.0),
            _usd("NetIncomeLoss", date(2024, 3, 31), date(2024, 4, 15), 26.4),
        ]
        features = build_fundamental_features(
            records,
            pre=QuarterRef(quarter=4, year=2023),
            post=QuarterRef(quarter=1, year=2024),
            as_of=as_of,
        )
        self.assertAlmostEqual(features["net_profit_margin_post"] or 0.0, 0.2)
        self.assertAlmostEqual(features["net_profit_margin"] or 0.0, 0.1)
        # growth_pre = 110/100-1 = 0.1; growth_post = 132/110-1 = 0.2; accel = 0.1
        self.assertAlmostEqual(features["rev_accel_pct"] or 0.0, 0.1)

    def test_filed_after_a_is_ignored(self) -> None:
        as_of = date(2024, 4, 15)
        records = [
            _usd("Revenues", date(2023, 9, 30), date(2023, 10, 20), 100.0),
            _usd("Revenues", date(2023, 12, 31), date(2024, 1, 20), 110.0),
            _usd("Revenues", date(2024, 3, 31), date(2024, 5, 1), 999.0),
            _usd("NetIncomeLoss", date(2024, 3, 31), date(2024, 5, 1), 500.0),
        ]
        features = build_fundamental_features(
            records,
            pre=QuarterRef(quarter=4, year=2023),
            post=QuarterRef(quarter=1, year=2024),
            as_of=as_of,
        )
        self.assertIsNone(features["net_profit_margin_post"])
        self.assertIsNone(features["rev_accel_pct"])

    def test_missing_ni_nulls_margins(self) -> None:
        as_of = date(2024, 4, 15)
        records = [
            _usd("Revenues", date(2023, 9, 30), date(2023, 10, 20), 100.0),
            _usd("Revenues", date(2023, 12, 31), date(2024, 1, 20), 110.0),
            _usd("Revenues", date(2024, 3, 31), date(2024, 4, 15), 121.0),
        ]
        features = build_fundamental_features(
            records,
            pre=QuarterRef(quarter=4, year=2023),
            post=QuarterRef(quarter=1, year=2024),
            as_of=as_of,
        )
        self.assertIsNone(features["net_profit_margin"])
        self.assertIsNone(features["net_profit_margin_post"])
        self.assertIsNotNone(features["rev_accel_pct"])

    def test_quarterly_duration_beats_year_to_date_with_same_end(self) -> None:
        as_of = date(2024, 4, 15)
        records = [
            _usd(
                "Revenues",
                date(2024, 3, 31),
                date(2024, 4, 10),
                900.0,
                period_start=date(2023, 1, 1),
            ),
            _usd(
                "Revenues",
                date(2024, 3, 31),
                date(2024, 4, 15),
                132.0,
                period_start=date(2024, 1, 1),
            ),
            _usd(
                "NetIncomeLoss",
                date(2024, 3, 31),
                date(2024, 4, 15),
                26.4,
                period_start=date(2024, 1, 1),
            ),
            _usd(
                "Revenues",
                date(2023, 12, 31),
                date(2024, 1, 20),
                110.0,
                period_start=date(2023, 10, 1),
            ),
            _usd(
                "NetIncomeLoss",
                date(2023, 12, 31),
                date(2024, 1, 20),
                11.0,
                period_start=date(2023, 10, 1),
            ),
        ]
        features = build_fundamental_features(
            records,
            pre=QuarterRef(quarter=4, year=2023),
            post=QuarterRef(quarter=1, year=2024),
            as_of=as_of,
        )
        self.assertAlmostEqual(features["net_profit_margin_post"] or 0.0, 0.2)
        self.assertAlmostEqual(features["net_profit_margin"] or 0.0, 0.1)

    def test_year_to_date_subtraction_matches_standalone_quarter(self) -> None:
        from signal4orge.extract.features.fundamentals import resolve_quarterly_flow

        records = [
            _usd(
                "Revenues",
                date(2024, 3, 31),
                date(2024, 4, 15),
                100.0,
                period_start=date(2024, 1, 1),
            ),
            _usd(
                "Revenues",
                date(2024, 6, 30),
                date(2024, 7, 20),
                250.0,
                period_start=date(2024, 1, 1),
            ),
        ]
        value = resolve_quarterly_flow(
            records,
            ("Revenues",),
            date(2024, 6, 30),
            as_of=date(2024, 7, 20),
        )
        self.assertAlmostEqual(value or 0.0, 150.0)

    def test_fiscal_year_minus_nine_month_is_the_fourth_quarter(self) -> None:
        from signal4orge.extract.features.fundamentals import resolve_quarterly_flow

        records = [
            _usd(
                "Revenues",
                date(2024, 9, 30),
                date(2024, 10, 20),
                300.0,
                period_start=date(2024, 1, 1),
            ),
            _usd(
                "Revenues",
                date(2024, 12, 31),
                date(2025, 2, 1),
                400.0,
                period_start=date(2024, 1, 1),
            ),
        ]
        value = resolve_quarterly_flow(
            records,
            ("Revenues",),
            date(2024, 12, 31),
            as_of=date(2025, 2, 1),
        )
        self.assertAlmostEqual(value or 0.0, 100.0)

    def test_annual_total_without_prior_stays_null(self) -> None:
        from signal4orge.extract.features.fundamentals import resolve_quarterly_flow

        records = [
            _usd(
                "Revenues",
                date(2024, 12, 31),
                date(2025, 2, 1),
                400.0,
                period_start=date(2024, 1, 1),
            )
        ]
        value = resolve_quarterly_flow(
            records,
            ("Revenues",),
            date(2024, 12, 31),
            as_of=date(2025, 2, 1),
        )
        self.assertIsNone(value)

    def test_cover_share_date_does_not_null_roa(self) -> None:
        as_of = date(2024, 5, 3)
        records = [
            FactRecord(
                concept="EntityCommonStockSharesOutstanding",
                unit="shares",
                value=15_441_880_000.0,
                period_end=date(2024, 1, 19),
                filed=date(2024, 2, 2),
                form="10-Q",
            ),
            _usd(
                "RevenueFromContractWithCustomerExcludingAssessedTax",
                date(2024, 3, 30),
                date(2024, 5, 3),
                90_753_000_000.0,
                period_start=date(2023, 12, 31),
            ),
            _usd(
                "NetIncomeLoss",
                date(2024, 3, 30),
                date(2024, 5, 3),
                23_636_000_000.0,
                period_start=date(2023, 12, 31),
            ),
            _usd("Assets", date(2024, 3, 30), date(2024, 5, 3), 337_411_000_000.0),
        ]
        features = build_fundamental_features(
            records,
            pre=QuarterRef(quarter=4, year=2023),
            post=QuarterRef(quarter=1, year=2024),
            as_of=as_of,
        )
        self.assertAlmostEqual(features["roa"] or 0.0, 23_636_000_000.0 / 337_411_000_000.0)
        self.assertIsNotNone(features["net_profit_margin_post"])

    def test_valuation_uses_close_and_ignores_facts_after_a(self) -> None:
        as_of = date(2024, 4, 15)
        records = [
            _usd(
                "Revenues",
                date(2024, 3, 31),
                date(2024, 4, 15),
                100.0,
                period_start=date(2024, 1, 1),
            ),
            _usd(
                "GrossProfit",
                date(2024, 3, 31),
                date(2024, 4, 15),
                40.0,
                period_start=date(2024, 1, 1),
            ),
            _usd(
                "NetIncomeLoss",
                date(2024, 3, 31),
                date(2024, 4, 15),
                10.0,
                period_start=date(2024, 1, 1),
            ),
            _usd("Assets", date(2024, 3, 31), date(2024, 4, 15), 200.0),
            _usd("StockholdersEquity", date(2024, 3, 31), date(2024, 4, 15), 80.0),
            _usd("Assets", date(2024, 3, 31), date(2024, 5, 1), 999.0),
            FactRecord(
                concept="CommonStockSharesOutstanding",
                unit="shares",
                value=10.0,
                period_end=date(2024, 3, 31),
                filed=date(2024, 4, 15),
                form="10-Q",
            ),
        ]
        features = build_fundamental_features(
            records,
            pre=QuarterRef(quarter=4, year=2023),
            post=QuarterRef(quarter=1, year=2024),
            as_of=as_of,
            close=8.0,
        )
        self.assertAlmostEqual(features["gross_margin"] or 0.0, 0.4)
        self.assertAlmostEqual(features["roa"] or 0.0, 0.05)
        # market cap = 8 * 10 = 80; book/market = 80/80 = 1
        self.assertAlmostEqual(features["book_to_market"] or 0.0, 1.0)
        self.assertIsNone(features["earnings_yield"])

    def test_tagged_gross_profit_beats_revenue_minus_cost(self) -> None:
        as_of = date(2024, 4, 15)
        records = [
            _usd(
                "Revenues",
                date(2024, 3, 31),
                date(2024, 4, 15),
                100.0,
                period_start=date(2024, 1, 1),
            ),
            _usd(
                "GrossProfit",
                date(2024, 3, 31),
                date(2024, 4, 15),
                40.0,
                period_start=date(2024, 1, 1),
            ),
            _usd(
                "CostOfRevenue",
                date(2024, 3, 31),
                date(2024, 4, 15),
                10.0,
                period_start=date(2024, 1, 1),
            ),
        ]
        features = build_fundamental_features(
            records,
            pre=QuarterRef(quarter=4, year=2023),
            post=QuarterRef(quarter=1, year=2024),
            as_of=as_of,
        )
        self.assertAlmostEqual(features["gross_margin"] or 0.0, 0.4)

    def test_gross_profit_falls_back_to_revenue_minus_cost(self) -> None:
        as_of = date(2024, 4, 15)
        records = [
            _usd(
                "Revenues",
                date(2024, 3, 31),
                date(2024, 4, 15),
                100.0,
                period_start=date(2024, 1, 1),
            ),
            _usd(
                "CostOfGoodsAndServicesSold",
                date(2024, 3, 31),
                date(2024, 4, 15),
                30.0,
                period_start=date(2024, 1, 1),
            ),
        ]
        features = build_fundamental_features(
            records,
            pre=QuarterRef(quarter=4, year=2023),
            post=QuarterRef(quarter=1, year=2024),
            as_of=as_of,
        )
        self.assertAlmostEqual(features["gross_margin"] or 0.0, 0.7)

    def test_primary_debt_total_beats_notes_fallback(self) -> None:
        as_of = date(2024, 4, 15)
        records = [
            _usd("Assets", date(2024, 3, 31), date(2024, 4, 15), 200.0),
            _usd("LongTermDebt", date(2024, 3, 31), date(2024, 4, 15), 100.0),
            _usd("LongTermNotesPayable", date(2024, 3, 31), date(2024, 4, 15), 999.0),
        ]
        features = build_fundamental_features(
            records,
            pre=QuarterRef(quarter=4, year=2023),
            post=QuarterRef(quarter=1, year=2024),
            as_of=as_of,
        )
        self.assertAlmostEqual(features["debt_to_assets"] or 0.0, 0.5)

    def test_debt_falls_back_to_long_term_notes(self) -> None:
        as_of = date(2024, 4, 15)
        records = [
            _usd("Assets", date(2024, 3, 31), date(2024, 4, 15), 200.0),
            _usd("LongTermNotesPayable", date(2024, 3, 31), date(2024, 4, 15), 40.0),
        ]
        features = build_fundamental_features(
            records,
            pre=QuarterRef(quarter=4, year=2023),
            post=QuarterRef(quarter=1, year=2024),
            as_of=as_of,
        )
        self.assertAlmostEqual(features["debt_to_assets"] or 0.0, 0.2)

    def test_instant_shares_beat_weighted_average(self) -> None:
        as_of = date(2024, 4, 15)
        records = [
            _usd("StockholdersEquity", date(2024, 3, 31), date(2024, 4, 15), 80.0),
            FactRecord(
                concept="CommonStockSharesOutstanding",
                unit="shares",
                value=10.0,
                period_end=date(2024, 3, 31),
                filed=date(2024, 4, 15),
                form="10-Q",
            ),
            FactRecord(
                concept="WeightedAverageNumberOfSharesOutstandingBasic",
                unit="shares",
                value=99.0,
                period_end=date(2024, 3, 31),
                period_start=date(2024, 1, 1),
                filed=date(2024, 4, 15),
                form="10-Q",
            ),
        ]
        features = build_fundamental_features(
            records,
            pre=QuarterRef(quarter=4, year=2023),
            post=QuarterRef(quarter=1, year=2024),
            as_of=as_of,
            close=8.0,
        )
        self.assertAlmostEqual(features["book_to_market"] or 0.0, 1.0)

    def test_weighted_average_shares_when_instant_missing(self) -> None:
        as_of = date(2024, 4, 15)
        records = [
            _usd("StockholdersEquity", date(2024, 3, 31), date(2024, 4, 15), 80.0),
            FactRecord(
                concept="WeightedAverageNumberOfDilutedSharesOutstanding",
                unit="shares",
                value=50.0,
                period_end=date(2024, 3, 31),
                period_start=date(2024, 1, 1),
                filed=date(2024, 4, 15),
                form="10-Q",
            ),
            FactRecord(
                concept="WeightedAverageNumberOfSharesOutstandingBasic",
                unit="shares",
                value=10.0,
                period_end=date(2024, 3, 31),
                period_start=date(2024, 1, 1),
                filed=date(2024, 4, 15),
                form="10-Q",
            ),
        ]
        features = build_fundamental_features(
            records,
            pre=QuarterRef(quarter=4, year=2023),
            post=QuarterRef(quarter=1, year=2024),
            as_of=as_of,
            close=8.0,
        )
        self.assertAlmostEqual(features["book_to_market"] or 0.0, 1.0)


if __name__ == "__main__":
    unittest.main()
