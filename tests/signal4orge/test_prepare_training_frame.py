"""Goldmine training-table prep keeps the $2 billion universe, label, and sector dummies."""

import pandas as pd

from signal4orge.data.frame import (
    TARGET,
    add_goldmine_label,
    add_sector,
    midlarge_mask,
    prepare_training_frame,
)
from signal4orge.model.spec import feature_columns


def test_midlarge_mask_keeps_fresh_listed_large_names():
    rows = pd.DataFrame(
        {
            "ticker": ["KEEP", "SMALL", "OTC", "STALE", "OLD"],
            "exchange": ["NYSE", "Nasdaq", "OTC", "NYSE", "Nasdaq"],
            "market_cap": [3_000_000_000, 500_000_000, 5_000_000_000, 4_000_000_000, 4_000_000_000],
            "fresh_at_a": [True, True, True, False, True],
            "now_year": [2024, 2024, 2024, 2024, 2009],
        }
    )
    kept = rows.loc[midlarge_mask(rows), "ticker"].tolist()
    assert kept == ["KEEP"]


def test_goldmine_label_is_top_tenth_and_skips_small_quarters():
    large = pd.DataFrame(
        {
            "now_q": [1] * 50,
            "forward_return": [index / 100 for index in range(50)],
        }
    )
    labeled = add_goldmine_label(large)
    expected = labeled["forward_return"].rank(pct=True, method="average") >= 0.90
    assert labeled[TARGET].tolist() == expected.astype(float).tolist()

    small = pd.DataFrame({"now_q": [2] * 10, "forward_return": [index / 10 for index in range(10)]})
    unlabeled = add_goldmine_label(small)
    assert unlabeled[TARGET].isna().all()


def test_add_sector_fills_unknown_and_keeps_fit_time_columns():
    universe = pd.DataFrame({"ticker": ["AAA", "BBB", "CCC"]})
    sectors = pd.DataFrame({"ticker": ["AAA", "BBB"], "sector": ["Technology", "Energy"]})
    prepared, names = add_sector(universe, sectors=sectors)
    assert prepared.loc[prepared["ticker"] == "CCC", "sector"].iloc[0] == "Unknown"
    assert "sector_Unknown" in names
    assert prepared["sector_Technology"].tolist() == [1.0, 0.0, 0.0]

    aligned, kept = add_sector(
        universe,
        sector_columns=["sector_Technology", "sector_Health"],
        sectors=sectors,
    )
    assert kept == ["sector_Technology", "sector_Health"]
    assert aligned["sector_Technology"].tolist() == [1.0, 0.0, 0.0]
    assert aligned["sector_Health"].tolist() == [0.0, 0.0, 0.0]
    assert "sector_Energy" not in aligned.columns


def test_prepare_training_frame_drops_unlabeled_rows(monkeypatch):
    tickers = [f"T{index:02d}" for index in range(50)]
    frame = pd.DataFrame(
        {
            "ticker": tickers + ["SMALL", "OPEN"],
            "now_q": [1] * 52,
            "now_year": [2024] * 52,
            "fresh_at_a": [True] * 52,
            "market_cap": [3_000_000_000] * 50 + [500_000_000, 3_000_000_000],
            "forward_return": [index / 100 for index in range(50)] + [0.2, pd.NA],
            "r_clipped": [index / 100 for index in range(50)] + [0.2, pd.NA],
        }
    )
    listings = pd.DataFrame({"ticker": tickers + ["SMALL", "OPEN"], "exchange": ["NYSE"] * 52})
    sectors = pd.DataFrame({"ticker": tickers, "sector": ["Technology"] * 50})

    monkeypatch.setattr("signal4orge.data.frame.load_frame", lambda: frame)
    monkeypatch.setattr("signal4orge.data.frame.split_correction_validated", lambda: True)
    monkeypatch.setattr("research.midlarge_return_rank.load_listings", lambda: listings)
    monkeypatch.setattr("research.landmine_report_v3.load_sectors", lambda path: sectors)

    train, spec, sector_names, features = prepare_training_frame()
    assert list(train["ticker"]) == tickers
    assert pd.api.types.is_float_dtype(train[TARGET])
    assert train[TARGET].notna().all()
    assert spec.name == "goldmine"
    assert features == feature_columns(True)
    assert sector_names == ["sector_Technology"]
    assert spec.features == tuple(features) + tuple(sector_names)
    assert "sector_Technology" in train.columns
