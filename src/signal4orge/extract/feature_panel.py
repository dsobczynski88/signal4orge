"""One nowcast quarter of B4 inputs, built from that post quarter's raw files.

``data/raw/2026Q3/panel.parquet`` already holds the 29 panel features for post
quarter 2026Q3. This module adds the 10 size features from the quarter's bars
and share counts, applies the same split correction ``load_frame`` applies, and
writes ``data/raw/2026Q3/quarterly_feature_panel_4_2026.parquet``. The quarter
and year in the name are the nowcast (the quarter being predicted), so a later
post quarter does not replace the file.

The model reads those 39 columns on rows where ``fresh_at_a`` is true. When
``data/derived/size_validation.json`` says the split correction failed, scoring
drops ``log_market_cap``, ``log_price``, ``price_under_5``, and ``turnover_60d``.
Those columns are still stored here. This module does not score and does not
rewrite ``data/derived``.
"""

from __future__ import annotations

import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from research.landmine import config
from research.landmine.size_features import (
    dollar_volume_features,
    infer_splits,
    market_cap_features,
    share_series,
)
from signal4orge.model.spec import feature_columns

_KEYS = (
    "cik",
    "ticker",
    "now_q",
    "now_year",
    "timepoint_a",
    "date_a",
    "fresh_at_a",
    "filing_form",
)
_LIQUIDITY = (
    "dv60",
    "log_dollar_volume_30d",
    "log_dollar_volume_60d",
    "log_dollar_volume_120d",
    "log_amihud_60d",
    "zero_volume_share_60d",
    "dollar_volume_trend_60d",
)
_MARKET_CAP = ("basis_factor", "market_cap", "log_market_cap", "log_price", "price_under_5")


def nowcast_feature_panel_name(now_q: int) -> str:
    """``quarterly_feature_panel_4_2026.parquet`` for the 2026Q4 nowcast index."""
    quarter = int(now_q) % 4 + 1
    year = int(now_q) // 4
    return f"quarterly_feature_panel_{quarter}_{year}.parquet"


def write_quarterly_feature_panel(folder: Path) -> list[Path]:
    """Write one feature file per nowcast quarter stored in ``folder/panel.parquet``.

    A missing or empty panel writes nothing. Bars come from the historical
    ``data/derived/bars.parquet`` plus this folder's ``bars.parquet``. Share
    counts come from this folder's ``shares.parquet``.
    """
    panel_path = folder / "panel.parquet"
    if not panel_path.is_file():
        return []
    panel = pd.read_parquet(panel_path)
    if panel.empty:
        return []
    written: list[Path] = []
    for now_q, part in panel.groupby("now_q", sort=False):
        frame = _assemble(part.reset_index(drop=True), folder)
        path = folder / nowcast_feature_panel_name(int(now_q))
        frame.to_parquet(path, index=False)
        written.append(path)
    return written


def _assemble(panel: pd.DataFrame, folder: Path) -> pd.DataFrame:
    panel = panel.copy()
    panel["cik"] = panel["cik"].map(lambda value: str(value).zfill(10))
    panel["now_q"] = panel["now_q"].astype("int64")
    panel["timepoint_a"] = pd.to_datetime(panel["timepoint_a"])
    con = duckdb.connect()
    con.register("panel", panel)
    _register_bars(con, folder)
    prices = _keys(
        con.execute(
            """
            select p.cik, p.now_q, b.trading_date as date_a, b.close as close_a
            from panel p
            asof left join bars b
              on p.ticker = b.ticker and p.timepoint_a >= b.trading_date
            """
        ).df(),
        ["cik", "now_q", "date_a", "close_a"],
    )
    liquidity = dollar_volume_features(con)
    series, splits = infer_splits(share_series(_shares(folder, panel)))
    rows = panel[["cik", "now_q", "timepoint_a"]].merge(prices, on=["cik", "now_q"], how="left")
    caps = market_cap_features(con, rows, series, splits)
    frame = panel.merge(prices, on=["cik", "now_q"], how="left")
    frame = frame.merge(_keys(liquidity, ["cik", "now_q", *_LIQUIDITY]), on=["cik", "now_q"], how="left")
    frame = frame.merge(_keys(caps, ["cik", "now_q", *_MARKET_CAP]), on=["cik", "now_q"], how="left")
    frame["turnover_60d"] = frame["dv60"] / frame["market_cap"]
    if _split_correction_validated():
        factor = frame["basis_factor"].fillna(1.0)
        frame["book_to_market"] = frame["book_to_market"] / factor
        frame["earnings_yield"] = frame["earnings_yield"] / factor
    frame["date_a"] = pd.to_datetime(frame["date_a"])
    fresh = (frame["timepoint_a"] - frame["date_a"]) <= pd.Timedelta(days=config.STALE_DAYS)
    frame["fresh_at_a"] = fresh.fillna(False)
    for name in feature_columns(True):
        if name not in frame.columns:
            frame[name] = np.nan
    from research.midlarge_return_rank import CAP_FLOOR

    cap = pd.to_numeric(frame["market_cap"], errors="coerce")
    logged = pd.to_numeric(frame["log_market_cap"], errors="coerce")
    cap = cap.where(cap.notna() & (cap > 0), np.exp(logged))
    frame = frame.loc[cap >= CAP_FLOOR].copy()
    return frame[list(_KEYS) + list(feature_columns(True))]


def _register_bars(con: duckdb.DuckDBPyConnection, folder: Path) -> None:
    """Sessions on or before A, preferring this quarter's download over history."""
    pieces = []
    derived = config.BARS_PARQUET
    local = folder / "bars.parquet"
    if derived.is_file():
        pieces.append(_bars_sql(derived, 0))
    if local.is_file():
        pieces.append(_bars_sql(local, 1))
    if not pieces:
        con.execute(
            """
            create table bars (
                ticker varchar, trading_date timestamp, close double, volume double
            )
            """
        )
        return
    con.execute(
        f"""
        create table bars as
        select ticker, trading_date, close, volume
        from (
            select *, row_number() over (
                partition by ticker, trading_date order by src desc
            ) as rn
            from ({" union all ".join(pieces)})
            where ticker in (select ticker from panel)
              and trading_date <= (select max(timepoint_a) from panel)
              and trading_date > (select min(timepoint_a) from panel) - interval 200 day
        )
        where rn = 1
        order by ticker, trading_date
        """
    )


def _bars_sql(path: Path, src: int) -> str:
    quoted = path.as_posix().replace("'", "''")
    return (
        "select ticker, cast(trading_date as timestamp) as trading_date, "
        f"cast(close as double) as close, cast(volume as double) as volume, {src} as src "
        f"from read_parquet('{quoted}')"
    )


def _shares(folder: Path, panel: pd.DataFrame) -> pd.DataFrame:
    path = folder / "shares.parquet"
    columns = ["cik", "concept", "value", "period_start", "period_end", "filed"]
    if not path.is_file():
        return pd.DataFrame(columns=columns)
    facts = pd.read_parquet(path)
    facts["cik"] = facts["cik"].map(lambda value: str(value).zfill(10))
    for column in ("period_start", "period_end", "filed"):
        if column in facts.columns:
            facts[column] = pd.to_datetime(facts[column])
    return facts[facts["cik"].isin(set(panel["cik"]))]


def _split_correction_validated() -> bool:
    path = config.SIZE_VALIDATION_JSON
    if not path.is_file():
        return False
    payload = json.loads(path.read_text(encoding="utf-8"))
    return bool(payload.get("split_correction_validated", False))


def _keys(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Merge keys as strings and ints, with any missing feature column left empty."""
    out = frame.copy()
    if "cik" in out.columns:
        out["cik"] = out["cik"].map(lambda value: str(value).zfill(10))
    if "now_q" in out.columns:
        out["now_q"] = out["now_q"].astype("int64")
    for name in columns:
        if name not in out.columns:
            out[name] = np.nan
    return out[columns]
