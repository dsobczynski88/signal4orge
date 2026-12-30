"""Unit checks for calendar-quarter TimePoint A (no 8-K)."""

from __future__ import annotations

import unittest
from datetime import date

from signal4orge.extract.features.timepoint import (
    FactRecord,
    QuarterRef,
    next_quarter,
    normalize_form,
    resolve_timepoint_a,
)


def _fact(
    *,
    period_end: date,
    filed: date,
    form: str,
    concept: str = "Revenues",
) -> FactRecord:
    return FactRecord(
        concept=concept,
        filed=filed,
        period_end=period_end,
        form=form,
    )


class NormalizeFormTests(unittest.TestCase):
    def test_strips_amendment_suffix(self) -> None:
        self.assertEqual(normalize_form("10-Q/A"), "10-Q")
        self.assertEqual(normalize_form("10-k"), "10-K")


class ResolveTimePointATests(unittest.TestCase):
    def test_a_is_max_of_next_quarter_start_and_filed(self) -> None:
        post = QuarterRef(quarter=1, year=2024)
        records = [
            _fact(
                period_end=date(2024, 3, 31),
                filed=date(2024, 4, 15),
                form="10-Q",
            )
        ]
        result = resolve_timepoint_a(post, records)
        self.assertIsNotNone(result)
        assert result is not None
        self.assertEqual(result.timepoint_a, date(2024, 4, 15))
        self.assertEqual(result.filing.form, "10-Q")

        late = [
            _fact(
                period_end=date(2024, 3, 31),
                filed=date(2024, 5, 20),
                form="10-Q",
            )
        ]
        late_result = resolve_timepoint_a(post, late)
        assert late_result is not None
        self.assertEqual(late_result.timepoint_a, date(2024, 5, 20))

    def test_prefers_10q_over_10k_and_earliest_filed(self) -> None:
        post = QuarterRef(quarter=4, year=2023)
        records = [
            _fact(
                period_end=date(2023, 12, 31),
                filed=date(2024, 2, 10),
                form="10-K",
            ),
            _fact(
                period_end=date(2023, 12, 31),
                filed=date(2024, 1, 20),
                form="10-Q",
            ),
            _fact(
                period_end=date(2023, 12, 31),
                filed=date(2024, 1, 25),
                form="10-Q",
            ),
        ]
        result = resolve_timepoint_a(post, records)
        assert result is not None
        self.assertEqual(result.filing.form, "10-Q")
        self.assertEqual(result.filing.filed, date(2024, 1, 20))
        self.assertEqual(result.timepoint_a, date(2024, 1, 20))

    def test_later_10q_comparative_does_not_replace_earlier_10k(self) -> None:
        post = QuarterRef(quarter=4, year=2024)
        records = [
            _fact(
                period_end=date(2024, 12, 31),
                filed=date(2025, 2, 15),
                form="10-K",
            ),
            _fact(
                period_end=date(2024, 12, 31),
                filed=date(2025, 5, 12),
                form="10-Q",
            ),
        ]
        result = resolve_timepoint_a(post, records)
        assert result is not None
        self.assertEqual(result.filing.form, "10-K")
        self.assertEqual(result.filing.filed, date(2025, 2, 15))
        self.assertEqual(result.timepoint_a, date(2025, 2, 15))

    def test_cover_share_date_does_not_beat_the_fiscal_quarter_end(self) -> None:
        post = QuarterRef(quarter=1, year=2024)
        records = [
            FactRecord(
                concept="EntityCommonStockSharesOutstanding",
                filed=date(2024, 2, 2),
                period_end=date(2024, 1, 19),
                value=15_441_880_000.0,
                unit="shares",
                form="10-Q",
            ),
            _fact(
                period_end=date(2024, 3, 30),
                filed=date(2024, 5, 3),
                form="10-Q",
                concept="Revenues",
            ),
            _fact(
                period_end=date(2024, 3, 30),
                filed=date(2024, 5, 3),
                form="10-Q",
                concept="NetIncomeLoss",
            ),
        ]
        result = resolve_timepoint_a(post, records)
        assert result is not None
        self.assertEqual(result.filing.filed, date(2024, 5, 3))
        self.assertEqual(result.timepoint_a, date(2024, 5, 3))

    def test_earliest_disclosed_period_beats_a_later_thin_comparative(self) -> None:
        post = QuarterRef(quarter=4, year=2024)
        records = [
            _fact(
                period_end=date(2024, 11, 30),
                filed=date(2025, 2, 18),
                form="10-Q",
                concept="Revenues",
            ),
            _fact(
                period_end=date(2024, 11, 30),
                filed=date(2025, 2, 18),
                form="10-Q",
                concept="NetIncomeLoss",
            ),
            _fact(
                period_end=date(2024, 12, 1),
                filed=date(2026, 4, 13),
                form="10-Q",
                concept="Revenues",
            ),
        ]
        result = resolve_timepoint_a(post, records)
        assert result is not None
        self.assertEqual(result.filing.filed, date(2025, 2, 18))
        self.assertEqual(result.timepoint_a, date(2025, 2, 18))

    def test_none_when_only_8k(self) -> None:
        post = QuarterRef(quarter=1, year=2024)
        records = [
            _fact(
                period_end=date(2024, 3, 31),
                filed=date(2024, 4, 5),
                form="8-K",
            )
        ]
        self.assertIsNone(resolve_timepoint_a(post, records))

    def test_amendment_form_counts_as_periodic(self) -> None:
        post = QuarterRef(quarter=2, year=2024)
        records = [
            _fact(
                period_end=date(2024, 6, 30),
                filed=date(2024, 8, 1),
                form="10-Q/A",
            )
        ]
        result = resolve_timepoint_a(post, records)
        assert result is not None
        self.assertEqual(result.filing.form, "10-Q")
        self.assertEqual(result.timepoint_a, date(2024, 8, 1))


if __name__ == "__main__":
    unittest.main()
