"""Rewrite panel fundamentals and the filing overlay from the local EDGAR facts.

The historical panel already has TimePoint A and tag counts from the original
build. The 12 fundamental ratios were later recomputed at cover-page share
dates, so most 2012-2024 rows are null even though the statements are in
``fundamentals_facts.csv``. This command caches those facts as parquet, applies
the current period-end rule, and writes the ratios and filing overlay back onto
``panel.parquet``. Price and risk columns stay put when TimePoint A does not
move. It does not copy ``feature_panel.csv``.
"""

from __future__ import annotations

import argparse
import time
from datetime import date, datetime
from pathlib import Path

import duckdb
import pandas as pd

from research.landmine import config
from signal4orge.extract.features.fundamentals import build_fundamental_features
from signal4orge.extract.features.miss import build_miss_features
from signal4orge.extract.features.technicals import (
    SPY_TICKER,
    VIX_TICKER,
    Bar,
    build_technical_features,
    close_as_of,
)
from signal4orge.extract.features.timepoint import (
    FactRecord,
    QuarterRef,
    prev_quarter,
    resolve_timepoint_a,
)
from signal4orge.model.spec import PANEL_FEATURES

FUNDAMENTAL_COLUMNS = (
    "net_profit_margin",
    "net_profit_margin_post",
    "rev_accel_pct",
    "gross_margin",
    "operating_margin",
    "yoy_revenue_growth",
    "yoy_ni_growth",
    "roa",
    "accruals",
    "debt_to_assets",
    "book_to_market",
    "earnings_yield",
)
FILING_COLUMNS = (
    "filing_delay_days",
    "n_gaap_tags_present",
    "filing_form_10q",
    "filing_form_10k",
    "filing_form_20f",
    "filing_form_40f",
)
PRICE_COLUMNS = tuple(
    name
    for name in PANEL_FEATURES
    if name not in FUNDAMENTAL_COLUMNS and name not in FILING_COLUMNS
)
_FACT_COLUMNS = (
    "cik",
    "ticker",
    "concept",
    "unit",
    "value",
    "period_start",
    "period_end",
    "filed",
    "form",
)


def cache_facts(
    csv_path: Path | None = None,
    parquet_path: Path | None = None,
    *,
    force: bool = False,
) -> Path:
    """Write a parquet cache of the EDGAR facts dump. Reuse it when it is current."""
    source = config.FACTS_CSV if csv_path is None else csv_path
    dest = config.FACTS_PARQUET if parquet_path is None else parquet_path
    if not source.is_file():
        raise SystemExit(f"Missing {source}. The rebuild reads the local EDGAR facts dump.")
    if (
        not force
        and dest.is_file()
        and dest.stat().st_mtime >= source.stat().st_mtime
    ):
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute(
        f"""
        copy (
            select
                lpad(cast(cik as varchar), 10, '0') as cik,
                ticker,
                concept,
                unit,
                cast(value as double) as value,
                cast(period_start as date) as period_start,
                cast(period_end as date) as period_end,
                cast(filed as date) as filed,
                form
            from read_csv(
                '{source.as_posix()}',
                types = {{
                    'cik': 'VARCHAR',
                    'value': 'DOUBLE',
                    'period_start': 'DATE',
                    'period_end': 'DATE',
                    'filed': 'DATE'
                }}
            )
        ) to '{dest.as_posix()}' (format parquet)
        """
    )
    return dest


def recompute_panel(
    *,
    from_year: int = 2012,
    facts_path: Path | None = None,
    panel_path: Path | None = None,
    bars_path: Path | None = None,
) -> dict[str, int]:
    """Rewrite fundamentals and filing overlay on panel rows from ``from_year`` on."""
    panel_file = config.PANEL_PARQUET if panel_path is None else panel_path
    bars_file = config.BARS_PARQUET if bars_path is None else bars_path
    facts_file = cache_facts() if facts_path is None else facts_path
    if not panel_file.is_file():
        raise SystemExit(f"Missing {panel_file}.")
    panel = pd.read_parquet(panel_file)
    panel["cik"] = panel["cik"].astype(str).str.zfill(10)
    panel["timepoint_a"] = pd.to_datetime(panel["timepoint_a"])
    bars = _BarIndex(bars_file)
    con = duckdb.connect()
    facts_sql = facts_file.as_posix().replace("'", "''")
    con.execute(
        f"""
        create view facts as
        select cik, ticker, concept, unit, value, period_start, period_end, filed, form
        from read_parquet('{facts_sql}')
        """
    )

    moved = 0
    rewritten = 0
    missing_facts = 0
    target = panel["now_year"] >= from_year
    work = panel.loc[target, ["cik", "ticker", "end_year", "end_quarter", "timepoint_a"]]
    rows_by_cik = {cik: group for cik, group in work.groupby("cik", sort=False)}
    ciks = list(rows_by_cik)
    started = time.time()
    batch_size = 100
    for batch_start in range(0, len(ciks), batch_size):
        batch = ciks[batch_start : batch_start + batch_size]
        print(
            f"recompute {batch_start + 1}/{len(ciks)} {batch[0]} rewritten={rewritten} moved_a={moved}",
            flush=True,
        )
        placeholders = ", ".join("?" for _ in batch)
        facts = con.execute(
            f"""
            select cik, ticker, concept, unit, value, period_start, period_end, filed, form
            from facts
            where cik in ({placeholders})
            """,
            batch,
        ).df()
        facts_by_cik = {cik: group for cik, group in facts.groupby("cik", sort=False)}
        for cik in batch:
            group = facts_by_cik.get(cik)
            cik_rows = rows_by_cik[cik]
            if group is None or group.empty:
                missing_facts += len(cik_rows)
                continue
            records = [_fact(row) for row in group.itertuples(index=False)]
            ticker = str(cik_rows["ticker"].iloc[0])
            ticker_bars = bars.for_features(ticker)
            for row in cik_rows.itertuples():
                post = QuarterRef(quarter=int(row.end_quarter), year=int(row.end_year))
                resolved = resolve_timepoint_a(post, records)
                if resolved is None:
                    continue
                as_of = resolved.timepoint_a
                stored_a = _as_date(row.timepoint_a)
                close = close_as_of(ticker_bars, ticker, as_of)
                payload = {}
                payload.update(
                    build_fundamental_features(
                        records,
                        pre=prev_quarter(post.quarter, post.year),
                        post=post,
                        as_of=as_of,
                        close=close,
                    )
                )
                payload.update(
                    build_miss_features(
                        records,
                        post=post,
                        timepoint_a=as_of,
                        filing=resolved.filing,
                    )
                )
                if stored_a != as_of:
                    payload.update(build_technical_features(ticker_bars, ticker=ticker, as_of=as_of))
                    moved += 1
                panel.at[row.Index, "timepoint_a"] = pd.Timestamp(as_of)
                for name, value in payload.items():
                    if name in panel.columns:
                        panel.at[row.Index, name] = value
                rewritten += 1
            bars.drop(ticker)

    panel.to_parquet(panel_file, index=False)
    elapsed = time.time() - started
    print(
        f"wrote {panel_file} rewritten={rewritten} moved_a={moved} "
        f"missing_facts={missing_facts} in {elapsed:.0f}s",
        flush=True,
    )
    return {
        "rewritten": rewritten,
        "moved_a": moved,
        "missing_facts": missing_facts,
        "from_year": from_year,
    }


class _BarIndex:
    """Daily bars keyed by ticker. Converts one ticker at a time to keep memory down."""

    def __init__(self, path: Path) -> None:
        if not path.is_file():
            raise SystemExit(f"Missing {path}. Price features and valuation need the daily bars.")
        frame = pd.read_parquet(path, columns=["ticker", "trading_date", "close", "volume"])
        frame["ticker"] = frame["ticker"].astype(str)
        frame["trading_date"] = pd.to_datetime(frame["trading_date"])
        self._groups = {ticker: group for ticker, group in frame.groupby("ticker", sort=False)}
        self._cache: dict[str, list[Bar]] = {}

    def for_features(self, ticker: str) -> list[Bar]:
        return [
            *self._bars(ticker),
            *self._bars(SPY_TICKER),
            *self._bars(VIX_TICKER),
        ]

    def _bars(self, ticker: str) -> list[Bar]:
        cached = self._cache.get(ticker)
        if cached is not None:
            return cached
        group = self._groups.get(ticker)
        bars: list[Bar] = []
        if group is not None:
            for row in group.itertuples(index=False):
                close = None if pd.isna(row.close) else float(row.close)
                volume = None if pd.isna(row.volume) else float(row.volume)
                bars.append(
                    Bar(
                        ticker=ticker,
                        trading_date=pd.Timestamp(row.trading_date).date(),
                        close=close,
                        volume=volume,
                    )
                )
        self._cache[ticker] = bars
        return bars

    def drop(self, ticker: str) -> None:
        if ticker not in {SPY_TICKER, VIX_TICKER}:
            self._cache.pop(ticker, None)


def _fact(row) -> FactRecord:
    return FactRecord(
        concept=str(row.concept),
        filed=_as_date(row.filed),
        period_end=_as_date(row.period_end),
        period_start=_as_date(row.period_start),
        value=None if pd.isna(row.value) else float(row.value),
        unit=None if pd.isna(row.unit) else str(row.unit),
        form=None if pd.isna(row.form) else str(row.form),
    )


def _as_date(value) -> date | None:
    if value is None or (isinstance(value, float) and pd.isna(value)) or pd.isna(value):
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return pd.Timestamp(value).date()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-year", type=int, default=2012)
    parser.add_argument("--force-cache", action="store_true")
    args = parser.parse_args()
    cache_facts(force=args.force_cache)
    recompute_panel(from_year=args.from_year)


if __name__ == "__main__":
    main()
