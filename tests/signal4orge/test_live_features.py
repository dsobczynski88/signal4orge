"""Live nowcast reader keeps fresh $2 billion rows known by today."""

from datetime import date

import pandas as pd

from signal4orge.data.frame import load_live_features
from signal4orge.extract.feature_panel import nowcast_feature_panel_name


def _write_panel(folder, rows) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(folder / nowcast_feature_panel_name(2024 * 4 + 2), index=False)


def test_load_live_features_keeps_fresh_known_large_names(tmp_path):
    folder = tmp_path / "2024Q2"
    _write_panel(
        folder,
        [
            {
                "cik": "0000001750",
                "ticker": "AIR",
                "timepoint_a": "2024-08-01",
                "fresh_at_a": True,
                "log_market_cap": 22.0,
            },
            {
                "cik": "0000000001",
                "ticker": "LATE",
                "timepoint_a": "2024-09-01",
                "fresh_at_a": True,
                "log_market_cap": 22.0,
            },
            {
                "cik": "0000000002",
                "ticker": "SMALL",
                "timepoint_a": "2024-08-01",
                "fresh_at_a": True,
                "log_market_cap": 20.0,
            },
            {
                "cik": "0000000003",
                "ticker": "STALE",
                "timepoint_a": "2024-08-01",
                "fresh_at_a": False,
                "log_market_cap": 22.0,
            },
        ],
    )
    live = load_live_features("2024Q2", as_of=date(2024, 8, 15), raw_root=tmp_path)
    assert list(live["ticker"]) == ["AIR"]


def test_load_live_features_missing_file_is_empty(tmp_path):
    assert load_live_features("2024Q2", raw_root=tmp_path).empty
