"""Unit checks for MISS overlay columns."""

from __future__ import annotations

import unittest
from datetime import date

from signal4orge.extract.features.miss import build_miss_features, filing_delay_days, filing_form_dummies
from signal4orge.extract.features.timepoint import FactRecord, FilingHit, QuarterRef


class MissFeatureTests(unittest.TestCase):
    def test_delay_zero_when_a_is_nowcast_start(self) -> None:
        nowcast = QuarterRef(quarter=2, year=2024)
        self.assertEqual(filing_delay_days(date(2024, 4, 1), nowcast), 0.0)
        self.assertEqual(filing_delay_days(date(2024, 4, 15), nowcast), 14.0)

    def test_form_dummies_one_hot(self) -> None:
        dummies = filing_form_dummies("10-Q/A")
        self.assertEqual(dummies["filing_form_10q"], 1.0)
        self.assertEqual(dummies["filing_form_10k"], 0.0)
        self.assertEqual(dummies["filing_form_8k"], 0.0)

    def test_tag_count_and_payload(self) -> None:
        post = QuarterRef(quarter=1, year=2024)
        records = [
            FactRecord(
                concept="Revenues",
                unit="USD",
                value=100.0,
                period_end=date(2024, 3, 31),
                filed=date(2024, 4, 15),
                form="10-Q",
            ),
            FactRecord(
                concept="NetIncomeLoss",
                unit="USD",
                value=10.0,
                period_end=date(2024, 3, 31),
                filed=date(2024, 4, 15),
                form="10-Q",
            ),
            FactRecord(
                concept="Assets",
                unit="USD",
                value=1.0,
                period_end=date(2024, 3, 31),
                filed=date(2024, 5, 1),
                form="10-Q",
            ),
        ]
        payload = build_miss_features(
            records,
            post=post,
            timepoint_a=date(2024, 4, 15),
            filing=FilingHit(form="10-Q", filed=date(2024, 4, 15)),
        )
        self.assertEqual(payload["filing_delay_days"], 14.0)
        self.assertEqual(payload["n_gaap_tags_present"], 2.0)
        self.assertEqual(payload["filing_form"], "10-Q")
        self.assertEqual(payload["filing_form_10q"], 1.0)
        self.assertEqual(payload["filing_form_8k"], 0.0)


if __name__ == "__main__":
    unittest.main()
