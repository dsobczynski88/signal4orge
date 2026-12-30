"""Fetch one post quarter from EDGAR and Yahoo and write that quarter's files.

The universe starts from the CIKs already in ``data/derived/panel.parquet``,
then keeps names that can meet the $2 billion cutoff. That file is only read.
Rows for the requested quarter are written under ``data/raw/<quarter>/`` so a
later quarter does not replace them. The nowcast feature file in that folder
is the goldmine prediction input.
"""

from __future__ import annotations

import re
import shutil
from datetime import date, timedelta
from pathlib import Path

import duckdb
import httpx
import pandas as pd
from dotenv import load_dotenv

from research.landmine import config
from signal4orge.extract.dlq import record_failure
from signal4orge.extract.edgar import dedupe_min_filed, fetch_companyfacts, rows_from_companyfacts_payload
from signal4orge.extract.feature_panel import write_quarterly_feature_panel
from signal4orge.extract.features.fundamentals import build_fundamental_features
from signal4orge.extract.features.miss import build_miss_features
from signal4orge.extract.features.technicals import (
    EQUITY_LOOKBACK_DAYS,
    SPY_TICKER,
    VIX_LOOKBACK_DAYS,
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
from signal4orge.extract.yahoo import download_bars, prepare_ca_bundle

RAW_ROOT = config.REPO_ROOT / "data" / "raw"
_QUARTER = re.compile(r"^(\d{4})Q([1-4])$")
_BAR_COLUMNS = ["ticker", "trading_date", "close", "volume", "fetched_at"]
_SHARE_COLUMNS = [
    "cik",
    "ticker",
    "concept",
    "value",
    "period_start",
    "period_end",
    "filed",
    "form",
    "accession",
]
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
    "accession",
]


def parse_quarter(token: str) -> QuarterRef:
    """Parse ``2026Q3`` into a calendar quarter. This is the post quarter, not the nowcast."""
    match = _QUARTER.fullmatch(token.strip().upper())
    if match is None:
        raise ValueError(f"quarter must look like 2026Q3, got {token!r}")
    return QuarterRef(quarter=int(match.group(2)), year=int(match.group(1)))


def quarter_dir(quarter: str) -> Path:
    """``data/raw/2026Q3``. The token is the post quarter."""
    return RAW_ROOT / quarter.strip().upper()


def extract_quarter(quarter: str, *, limit: int | None = None, force: bool = False) -> None:
    """Download one post quarter into ``data/raw/<quarter>/``."""
    load_dotenv(config.REPO_ROOT / ".env")
    prepare_ca_bundle()
    post = parse_quarter(quarter)
    folder = quarter_dir(quarter)
    universe = load_universe(config.PANEL_PARQUET)
    if limit is not None:
        universe = universe.head(limit)
    have = set() if force else _already_extracted(post, folder / "panel.parquet")
    bars = _BarCache(config.BARS_PARQUET)
    panel_rows: list[dict] = []
    share_rows: list[dict] = []
    fact_rows: list[dict] = []
    total = len(universe)
    replace = force

    for index, (cik, ticker) in enumerate(universe.itertuples(index=False), start=1):
        if index == 1 or index % 250 == 0:
            print(f"extract {post.year}Q{post.quarter} {index}/{total} {ticker}", flush=True)
        if (cik, post.year, post.quarter) in have:
            continue
        try:
            try:
                payload = fetch_companyfacts(cik)
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code == 404:
                    continue
                raise
            facts = dedupe_min_filed(rows_from_companyfacts_payload(payload, cik=cik, ticker=ticker))
            records = [_fact(row) for row in facts]
            resolved = resolve_timepoint_a(post, records)
            if resolved is None:
                continue
            as_of = resolved.timepoint_a
            _ensure(bars, ticker, as_of - timedelta(days=EQUITY_LOOKBACK_DAYS), as_of)
            _ensure(bars, SPY_TICKER, as_of - timedelta(days=EQUITY_LOOKBACK_DAYS), as_of)
            _ensure(bars, VIX_TICKER, as_of - timedelta(days=VIX_LOOKBACK_DAYS), as_of)
            row = build_panel_row(records, bars.for_features(ticker, as_of), cik=cik, ticker=ticker, post=post)
            if row is None:
                continue
            panel_rows.append(panel_frame_row(row))
            share_rows.extend(_share_rows(facts))
            fact_rows.extend(_fact_rows(facts))
        except Exception as exc:
            record_failure(
                quarter=f"{post.year}Q{post.quarter}",
                cik=cik,
                ticker=str(ticker),
                error=str(exc),
                path=RAW_ROOT.parent / "state" / "failed_extractions.jsonl",
            )
            continue
        if index % 250 == 0:
            _flush_quarter(folder, panel_rows, share_rows, fact_rows, bars, replace)
            replace = False
            panel_rows.clear()
            share_rows.clear()
            fact_rows.clear()
            bars.new.clear()
            write_quarterly_feature_panel(folder)

    _flush_quarter(folder, panel_rows, share_rows, fact_rows, bars, replace)
    _materialize_facts(folder)
    write_quarterly_feature_panel(folder)


def load_universe(path) -> pd.DataFrame:
    """CIKs that can meet the $2 billion cutoff. Stops when the panel file is missing."""
    if not path.is_file():
        raise SystemExit(f"Missing {path}. The extract adds a quarter to an existing panel.")
    frame = pd.read_parquet(path, columns=["cik", "ticker"])
    frame["cik"] = frame["cik"].map(lambda value: str(value).zfill(10))
    universe = frame.dropna(subset=["ticker"]).drop_duplicates("cik")
    return _cap_candidates(universe)


def _cap_candidates(universe: pd.DataFrame) -> pd.DataFrame:
    """Keep names whose last cap, or latest close times shares, can reach $2 billion."""
    from research.midlarge_return_rank import CAP_FLOOR

    caps = _latest_caps()
    implied = _implied_caps(universe)
    kept = []
    for cik, ticker in universe.itertuples(index=False):
        last_cap = caps.get(cik)
        guess = implied.get(cik)
        if last_cap is None or last_cap >= CAP_FLOOR:
            kept.append((cik, ticker))
            continue
        if guess is None or guess >= CAP_FLOOR:
            kept.append((cik, ticker))
    return pd.DataFrame(kept, columns=["cik", "ticker"])


def _latest_caps() -> dict[str, float]:
    path = config.SIZE_PARQUET
    if not path.is_file():
        return {}
    frame = pd.read_parquet(path, columns=["cik", "now_q", "market_cap"])
    frame["cik"] = frame["cik"].map(lambda value: str(value).zfill(10))
    frame["market_cap"] = pd.to_numeric(frame["market_cap"], errors="coerce")
    latest = frame.sort_values("now_q").groupby("cik", as_index=False).tail(1)
    return {
        str(cik): float(cap)
        for cik, cap in latest[["cik", "market_cap"]].itertuples(index=False, name=None)
        if pd.notna(cap)
    }


def _implied_caps(universe: pd.DataFrame) -> dict[str, float]:
    closes = _latest_closes()
    shares = _latest_shares()
    implied: dict[str, float] = {}
    for cik, ticker in universe.itertuples(index=False):
        close = closes.get(str(ticker))
        count = shares.get(cik)
        if close is None or count is None:
            continue
        implied[cik] = float(close) * float(count)
    return implied


def _latest_closes() -> dict[str, float]:
    path = config.BARS_PARQUET
    if not path.is_file():
        return {}
    frame = pd.read_parquet(path, columns=["ticker", "trading_date", "close"])
    if frame.empty:
        return {}
    frame["trading_date"] = pd.to_datetime(frame["trading_date"])
    latest = frame.sort_values("trading_date").groupby("ticker", as_index=False).tail(1)
    return {
        str(ticker): float(close)
        for ticker, close in latest[["ticker", "close"]].itertuples(index=False, name=None)
        if pd.notna(close)
    }


def _latest_shares() -> dict[str, float]:
    path = config.SHARES_PARQUET
    if not path.is_file():
        return {}
    frame = pd.read_parquet(path, columns=["cik", "filed", "value"])
    if frame.empty:
        return {}
    frame["cik"] = frame["cik"].map(lambda value: str(value).zfill(10))
    frame["filed"] = pd.to_datetime(frame["filed"])
    frame["value"] = pd.to_numeric(frame["value"], errors="coerce")
    latest = frame.dropna(subset=["value"]).sort_values("filed").groupby("cik", as_index=False).tail(1)
    return {str(cik): float(value) for cik, value in latest[["cik", "value"]].itertuples(index=False, name=None)}


def existing_keys(path, post: QuarterRef) -> set[tuple[str, int, int]]:
    """CIKs that already have this post quarter. A missing file contributes none."""
    if not path.is_file():
        return set()
    frame = pd.read_parquet(path, columns=["cik", "end_year", "end_quarter"])
    frame = frame[(frame["end_year"] == post.year) & (frame["end_quarter"] == post.quarter)]
    return {
        (str(cik).zfill(10), int(year), int(quarter))
        for cik, year, quarter in frame.itertuples(index=False, name=None)
    }


def _already_extracted(post: QuarterRef, raw_panel: Path) -> set[tuple[str, int, int]]:
    """Names already stored for this quarter in this quarter's raw panel."""
    return existing_keys(raw_panel, post)


def build_panel_row(
    records: list[FactRecord],
    bars: list[Bar],
    *,
    cik: str,
    ticker: str,
    post: QuarterRef,
) -> dict | None:
    """One panel dict, or None when no periodic filing dates this quarter."""
    resolved = resolve_timepoint_a(post, records)
    if resolved is None:
        return None
    pre = prev_quarter(post.quarter, post.year)
    as_of = resolved.timepoint_a
    payload: dict = {
        "cik": cik,
        "ticker": ticker,
        "start_quarter": pre.quarter,
        "start_year": pre.year,
        "end_quarter": post.quarter,
        "end_year": post.year,
        "timepoint_a": as_of,
    }
    payload.update(build_technical_features(bars, ticker=ticker, as_of=as_of))
    payload.update(
        build_fundamental_features(
            records,
            pre=pre,
            post=post,
            as_of=as_of,
            close=close_as_of(bars, ticker, as_of),
        )
    )
    payload.update(build_miss_features(records, post=post, timepoint_a=as_of, filing=resolved.filing))
    return payload


def panel_frame_row(row: dict) -> dict:
    """Columns ``prepare.py`` writes, with the stored return and label left empty."""
    now_q = row["end_year"] * 4 + row["end_quarter"]
    out = {
        "cik": str(row["cik"]).zfill(10),
        "ticker": row["ticker"],
        "start_year": row["start_year"],
        "start_quarter": row["start_quarter"],
        "end_year": row["end_year"],
        "end_quarter": row["end_quarter"],
        "post_q": row["end_year"] * 4 + (row["end_quarter"] - 1),
        "now_q": now_q,
        "now_year": now_q // 4,
        "timepoint_a": row["timepoint_a"],
        "filing_form": row.get("filing_form"),
        "stored_forward_return": None,
        "stored_label": None,
    }
    for name in config.PANEL_FEATURES:
        out[name] = row.get(name)
    return out


def _fact(row: dict) -> FactRecord:
    return FactRecord(
        concept=row["concept"],
        filed=row["filed"],
        period_end=row["period_end"],
        period_start=row["period_start"],
        value=row["value"],
        unit=row["unit"],
        form=row["form"],
    )


def _fact_rows(facts: list[dict]) -> list[dict]:
    return [{column: row.get(column) for column in _FACT_COLUMNS} for row in facts]


def _share_rows(facts: list[dict]) -> list[dict]:
    rows = []
    for row in facts:
        if row["concept"] not in config.SHARES_CONCEPTS or row.get("unit") != "shares":
            continue
        if row.get("value") is None or row["value"] <= 0:
            continue
        rows.append({column: row.get(column) for column in _SHARE_COLUMNS})
    return rows


def _flush_quarter(
    folder: Path,
    panel_rows: list[dict],
    share_rows: list[dict],
    fact_rows: list[dict],
    bars: _BarCache,
    replace: bool,
) -> None:
    """Append one batch. ``replace`` overwrites the quarter files on the first batch only."""
    _save(folder / "panel.parquet", pd.DataFrame(panel_rows), ["cik", "end_year", "end_quarter"], replace)
    _save(folder / "bars.parquet", bars.new_frame(), ["ticker", "trading_date"], replace)
    _save(
        folder / "shares.parquet",
        pd.DataFrame(share_rows, columns=_SHARE_COLUMNS),
        ["cik", "concept", "period_end", "filed"],
        replace,
    )
    _write_fact_batch(folder, fact_rows, replace)


def _write_fact_batch(folder: Path, fact_rows: list[dict], replace: bool) -> None:
    """Write one fact batch. Later batches stay in parts so the full file is not rewritten."""
    parts = folder / "facts_parts"
    if replace:
        if parts.is_dir():
            shutil.rmtree(parts)
        current = folder / "facts.parquet"
        if current.is_file():
            current.unlink()
    if not fact_rows:
        return
    frame = pd.DataFrame(fact_rows, columns=_FACT_COLUMNS)
    if replace or not (folder / "facts.parquet").is_file():
        frame.to_parquet(folder / "facts.parquet", index=False)
        return
    parts.mkdir(parents=True, exist_ok=True)
    index = len(list(parts.glob("*.parquet")))
    frame.to_parquet(parts / f"{index:04d}.parquet", index=False)


def _materialize_facts(folder: Path) -> None:
    """Combine fact parts into ``facts.parquet`` with disk spill if memory is tight."""
    current = folder / "facts.parquet"
    parts_dir = folder / "facts_parts"
    parts = sorted(parts_dir.glob("*.parquet")) if parts_dir.is_dir() else []
    sources = ([current] if current.is_file() else []) + parts
    if len(sources) <= 1:
        return
    tmp_dir = folder / "duckdb_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = folder / "facts.parquet.tmp"
    listed = ", ".join(f"'{path.as_posix().replace(chr(39), chr(39)+chr(39))}'" for path in sources)
    con = duckdb.connect()
    con.execute("SET memory_limit='512MB'")
    con.execute(f"SET temp_directory='{tmp_dir.as_posix().replace(chr(39), chr(39)+chr(39))}'")
    con.execute(
        f"""
        copy (
            select cik, ticker, concept, unit, value, period_start, period_end, filed, form, accession
            from read_parquet([{listed}])
        ) to '{tmp_path.as_posix().replace(chr(39), chr(39)+chr(39))}' (format parquet)
        """
    )
    tmp_path.replace(current)
    if parts_dir.is_dir():
        shutil.rmtree(parts_dir)
    shutil.rmtree(tmp_dir, ignore_errors=True)


def _save(path: Path, added: pd.DataFrame, keys: list[str], force: bool) -> None:
    """Write one quarter file. ``force`` replaces it. Otherwise new rows are appended."""
    if added.empty:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    if force or not path.is_file():
        added.to_parquet(path, index=False)
        return
    added_path = path.with_name(path.name + ".added.parquet")
    tmp_path = path.with_name(path.name + ".tmp")
    added.to_parquet(added_path, index=False)
    key_sql = ", ".join(keys)
    current_sql = path.as_posix().replace("'", "''")
    added_sql = added_path.as_posix().replace("'", "''")
    tmp_sql = tmp_path.as_posix().replace("'", "''")
    con = duckdb.connect()
    con.execute(
        f"""
        copy (
            select * exclude (src, rn)
            from (
                select
                    *,
                    row_number() over (partition by {key_sql} order by src desc) as rn
                from (
                    select *, 0 as src from read_parquet('{current_sql}')
                    union all by name
                    select *, 1 as src from read_parquet('{added_sql}')
                )
            )
            where rn = 1
        ) to '{tmp_sql}' (format parquet)
        """
    )
    tmp_path.replace(path)
    added_path.unlink(missing_ok=True)


def _ensure(cache: _BarCache, ticker: str, start: date, end: date) -> None:
    if (ticker, start, end) in cache.requested or cache.covers(ticker, start, end):
        return
    cache.add(download_bars(ticker, start, end), requested=(ticker, start, end))


class _BarCache:
    """Bars already on disk, plus downloads made during this run."""

    def __init__(self, path) -> None:
        self.path = path
        self.requested: set[tuple[str, date, date]] = set()
        self.new: list[pd.DataFrame] = []
        self.existing = (
            pd.read_parquet(path)
            if path.is_file()
            else pd.DataFrame(columns=_BAR_COLUMNS)
        )
        if len(self.existing):
            self.existing["trading_date"] = pd.to_datetime(self.existing["trading_date"]).dt.date
        self.span: dict[str, tuple[date, date]] = {}
        if len(self.existing):
            for ticker, series in self.existing.groupby("ticker")["trading_date"]:
                self.span[str(ticker)] = (series.min(), series.max())

    def covers(self, ticker: str, start: date, end: date) -> bool:
        span = self.span.get(ticker)
        return span is not None and span[0] <= start and span[1] >= end

    def add(self, frame: pd.DataFrame, *, requested: tuple[str, date, date]) -> None:
        self.requested.add(requested)
        if frame.empty:
            return
        frame = frame.copy()
        frame["trading_date"] = pd.to_datetime(frame["trading_date"]).dt.date
        self.new.append(frame)
        for ticker, series in frame.groupby("ticker")["trading_date"]:
            lo, hi = series.min(), series.max()
            old = self.span.get(str(ticker))
            self.span[str(ticker)] = (lo, hi) if old is None else (min(old[0], lo), max(old[1], hi))

    def for_features(self, ticker: str, as_of: date) -> list[Bar]:
        windows = [
            self._slice(ticker, as_of - timedelta(days=EQUITY_LOOKBACK_DAYS), as_of),
            self._slice(SPY_TICKER, as_of - timedelta(days=EQUITY_LOOKBACK_DAYS), as_of),
            self._slice(VIX_TICKER, as_of - timedelta(days=VIX_LOOKBACK_DAYS), as_of),
        ]
        frame = pd.concat(windows, ignore_index=True) if any(len(part) for part in windows) else pd.DataFrame(columns=_BAR_COLUMNS)
        bars: list[Bar] = []
        for row in frame.itertuples(index=False):
            trading_date = row.trading_date
            if not isinstance(trading_date, date):
                trading_date = pd.Timestamp(trading_date).date()
            bars.append(Bar(ticker=str(row.ticker), trading_date=trading_date, close=float(row.close), volume=_volume(row.volume)))
        return bars

    def new_frame(self) -> pd.DataFrame:
        if not self.new:
            return pd.DataFrame(columns=_BAR_COLUMNS)
        return pd.concat(self.new, ignore_index=True)

    def _slice(self, ticker: str, start: date, end: date) -> pd.DataFrame:
        parts = []
        for frame in (self.existing, *self.new):
            if frame.empty:
                continue
            part = frame[frame["ticker"] == ticker]
            part = part[(part["trading_date"] >= start) & (part["trading_date"] <= end)]
            if len(part):
                parts.append(part)
        if not parts:
            return pd.DataFrame(columns=_BAR_COLUMNS)
        return pd.concat(parts, ignore_index=True)


def _volume(value) -> float | None:
    if value is None or pd.isna(value):
        return None
    return float(value)
