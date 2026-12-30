"""Fold a finished raw quarter into derived and rebuild labels and size features."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from research.landmine import config
from signal4orge.exceptions import Signal4orgeError
from signal4orge.extract.run import _materialize_facts, parse_quarter, quarter_dir

_PANEL_KEYS = ["cik", "end_year", "end_quarter"]
_BAR_KEYS = ["ticker", "trading_date"]
_SHARE_KEYS = ["cik", "concept", "period_end", "filed"]
_FACT_KEYS = ["cik", "concept", "unit", "period_start", "period_end", "filed"]
_FACT_COLUMNS = [
    "cik",
    "ticker",
    "concept",
    "unit",
    "value",
    "period_start",
    "period_end",
    "filed",
    "form",
]


class MaturePipeline:
    """Append one finished post quarter into derived, then rebuild labels and size."""

    def run(self, quarter: str) -> None:
        """Merge ``data/raw/<quarter>/`` into derived. Does not extract, score, or train."""
        parse_quarter(quarter)
        folder = quarter_dir(quarter)
        if not (folder / "panel.parquet").is_file():
            raise Signal4orgeError(f"No raw panel at {folder / 'panel.parquet'}. Run extract first.")
        _materialize_facts(folder)
        _merge(config.PANEL_PARQUET, folder / "panel.parquet", _PANEL_KEYS)
        _merge(config.BARS_PARQUET, folder / "bars.parquet", _BAR_KEYS)
        _merge(config.SHARES_PARQUET, folder / "shares.parquet", _SHARE_KEYS)
        _merge(
            config.FACTS_PARQUET,
            folder / "facts.parquet",
            _FACT_KEYS,
            columns=_FACT_COLUMNS,
        )
        from research.landmine import labels, size_features

        labels.main()
        size_features.main()


def _merge(dest: Path, src: Path, keys: list[str], columns: list[str] | None = None) -> None:
    """Append ``src`` onto ``dest`` and keep the last row for each key."""
    if not src.is_file():
        return
    added = pd.read_parquet(src)
    if added.empty:
        return
    if columns is not None:
        for name in columns:
            if name not in added.columns:
                added[name] = pd.NA
        added = added[columns]
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file():
        current = pd.read_parquet(dest)
        if columns is not None:
            for name in columns:
                if name not in current.columns:
                    current[name] = pd.NA
            current = current[columns]
        combined = pd.concat([current, added], ignore_index=True)
    else:
        combined = added
    combined = combined.drop_duplicates(keys, keep="last")
    combined.to_parquet(dest, index=False)
