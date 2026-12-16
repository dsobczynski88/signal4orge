"""Unit checks for PIT price features from unadjusted bars."""

from __future__ import annotations

import unittest
from datetime import date, timedelta

from signal4orge.extract.features.technicals import (
    Bar,
    build_expanded_price_features,
    build_technical_features,
    compute_beta_from_closes,
    extract_price_features,
    vix_level_as_of,
)
import pandas as pd


def _closes(ticker: str, start: date, n: int, value: float = 10.0) -> list[Bar]:
    return [
        Bar(
            ticker=ticker,
            trading_date=start + timedelta(days=i),
            close=value,
            volume=1000.0,
        )
        for i in range(n)
    ]


class ExtractPriceFeatureTests(unittest.TestCase):
    def test_ignores_bars_after_as_of(self) -> None:
        as_of = date(2024, 4, 15)
        bars = [
            Bar(
                ticker="AAPL",
                trading_date=as_of - timedelta(days=199 - i),
                close=10.0,
                volume=1000.0,
            )
            for i in range(200)
        ]
        bars.append(
            Bar(ticker="AAPL", trading_date=date(2024, 4, 16), close=1000.0, volume=1.0)
        )
        features = extract_price_features(bars, as_of)
        self.assertEqual(features["dist_52w_high_pct"], 0.0)
        self.assertAlmostEqual(features["price_sma200_ratio"] or 0.0, 1.0)

    def test_sma200_null_when_short_history(self) -> None:
        as_of = date(2024, 4, 15)
        bars = _closes("AAPL", date(2024, 4, 1), 5)
        features = extract_price_features(bars, as_of)
        self.assertIsNone(features["price_sma200_ratio"])
        self.assertIsNone(features["volatility_30d"])
        self.assertIsNone(features["rel_volume_30d"])

    def test_empty_bars_are_all_null(self) -> None:
        features = extract_price_features([], date(2024, 4, 15))
        self.assertTrue(all(value is None for value in features.values()))


class BetaAndVixTests(unittest.TestCase):
    def test_beta_null_when_too_few_paired_returns(self) -> None:
        idx = pd.to_datetime([date(2024, 1, 1) + timedelta(days=i) for i in range(10)])
        ticker = pd.Series(range(1, 11), index=idx, dtype=float)
        spy = pd.Series(range(2, 12), index=idx, dtype=float)
        self.assertIsNone(
            compute_beta_from_closes(ticker, spy, as_of=date(2024, 1, 20))
        )

    def test_vix_uses_last_close_on_or_before_a(self) -> None:
        bars = [
            Bar(ticker="^VIX", trading_date=date(2024, 4, 14), close=18.0),
            Bar(ticker="^VIX", trading_date=date(2024, 4, 16), close=40.0),
        ]
        self.assertEqual(vix_level_as_of(bars, date(2024, 4, 15)), 18.0)
        self.assertIsNone(vix_level_as_of([], date(2024, 4, 15)))

    def test_build_technicals_null_when_no_equity_bars(self) -> None:
        features = build_technical_features(
            [Bar(ticker="SPY", trading_date=date(2024, 4, 15), close=500.0)],
            ticker="AAPL",
            as_of=date(2024, 4, 15),
        )
        self.assertIsNone(features["dist_52w_high_pct"])
        self.assertIsNone(features["beta"])
        self.assertIsNone(features["vix_level"])
        self.assertIsNone(features["mom_12_1"])
        self.assertIsNone(features["filing_return"])


class ExpandedPriceFeatureTests(unittest.TestCase):
    def test_momentum_and_filing_return_use_session_offsets(self) -> None:
        as_of = date(2024, 12, 31)
        start = as_of - timedelta(days=299)
        bars = [
            Bar(
                ticker="AAPL",
                trading_date=start + timedelta(days=i),
                close=float(100 + i),
                volume=1000.0,
            )
            for i in range(300)
        ]
        spy = [
            Bar(
                ticker="SPY",
                trading_date=start + timedelta(days=i),
                close=float(50 + i),
                volume=1000.0,
            )
            for i in range(300)
        ]
        features = build_expanded_price_features([*bars, *spy], ticker="AAPL", as_of=as_of)
        last = 100 + 299
        self.assertAlmostEqual(features["ret_1m"] or 0.0, last / (100 + 299 - 21) - 1.0)
        self.assertAlmostEqual(
            features["mom_12_1"] or 0.0,
            (100 + 299 - 21) / (100 + 299 - 252) - 1.0,
        )
        self.assertAlmostEqual(features["filing_return"] or 0.0, last / (100 + 297) - 1.0)
        self.assertIsNotNone(features["idio_vol"])

    def test_short_history_leaves_momentum_null(self) -> None:
        bars = _closes("AAPL", date(2024, 4, 1), 10)
        features = build_expanded_price_features(bars, ticker="AAPL", as_of=date(2024, 4, 15))
        self.assertIsNone(features["mom_12_1"])
        self.assertIsNone(features["ret_1m"])
        self.assertIsNotNone(features["filing_return"])


if __name__ == "__main__":
    unittest.main()
