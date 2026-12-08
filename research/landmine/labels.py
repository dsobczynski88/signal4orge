"""Rebuild ``forward_return`` from daily bars, decide which labels can be trusted, and build targets.

The return matches signalforge3's ``compute_stub_forward_return``: the last close on or
before the nowcast quarter end, divided by the last close on or before TimePoint A,
minus one. Each row also gets a ``label_status``. Only ``ok`` and ``ended_early`` rows
carry targets.

- ``no_bars``: the ticker has no bar on or before A.
- ``stale_at_a``: the last bar on or before A is more than ``STALE_DAYS`` old, so the
  price at A (and the price features) are stale.
- ``unfinished``: the horizon ends after the last date in the bars dump.
- ``split_break``: a split-adjustment break sits inside the horizon.
- ``gap``: bars stop before the horizon ends but resume later (a download hole).
- ``fetch_boundary``: bars stop where a download window ended, not where trading did.
- ``ended_early``: trading stopped inside the horizon. The return runs to the last close.
- ``no_horizon_bars``: trading stopped at A, so there is no return to measure.
"""

import time

import duckdb
import numpy as np
import pandas as pd

from research.landmine import config
from research.landmine.reporting import md_table, write_report

USABLE_STATUSES = ("ok", "ended_early")


def nearest_split_ratio(ratio: np.ndarray, tolerance: float = config.SPLIT_TOLERANCE) -> np.ndarray:
    """Signed split factor implied by a price or share-count ratio, or 0 when none fits.

    ``k`` means the ratio is within ``tolerance`` of the integer ``k`` (``k >= 2``).
    ``-k`` means it is within ``tolerance`` of ``1 / k``. A 3-for-2 ratio maps to 1.5.
    From ``k = 4`` up the tolerance widens to 5%: neighbouring integers are far enough
    apart, and a quarter of buybacks or issuance on top of a split can move the ratio
    by a few percent.
    """
    ratio = np.asarray(ratio, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        up = np.where(ratio > 1, ratio, 1.0 / ratio)
        k = np.round(up)
        tol = np.where(k >= 4, max(tolerance, 0.05), tolerance)
        integer_fit = (k >= 2) & (np.abs(up / k - 1) < tol)
        three_two = np.abs(up / 1.5 - 1) < tolerance / 2
    factor = np.where(integer_fit, k, np.where(three_two, 1.5, 0.0))
    out = np.where(ratio > 1, factor, -factor)
    out[~np.isfinite(ratio) | (ratio <= 0)] = 0.0
    return out


def find_split_breaks(con: duckdb.DuckDBPyConnection, bars: str = "bars") -> pd.DataFrame:
    """Day-over-day closes that jump by about a split ratio.

    ``breaking`` marks the jumps that corrupt a return: those where the two bars were
    downloaded on different days (mixed split adjustment), and upward jumps of 4.5x or
    more, which look like a reverse split Yahoo did not adjust.
    """
    jumps = con.execute(
        f"""
        with x as (
            select ticker, trading_date, close, fetched_at,
                   lag(close) over w as prev_close,
                   lag(trading_date) over w as prev_date,
                   lag(fetched_at) over w as prev_fetched
            from {bars}
            window w as (partition by ticker order by trading_date)
        )
        select ticker, trading_date, prev_date, close / prev_close as ratio,
               date_trunc('day', fetched_at) <> date_trunc('day', prev_fetched) as fetch_changed
        from x
        where prev_close > 0 and trading_date - prev_date <= 5
          and (close / prev_close >= 1.45 or close / prev_close <= 1 / 1.45)
        """
    ).df()
    jumps["split_factor"] = nearest_split_ratio(jumps["ratio"].to_numpy())
    jumps = jumps[jumps["split_factor"] != 0].copy()
    jumps["breaking"] = jumps["fetch_changed"] | (jumps["split_factor"] >= 4.5)
    return jumps.reset_index(drop=True)


def rebuild_forward_returns(
    con: duckdb.DuckDBPyConnection,
    panel: str = "panel",
    bars: str = "bars",
    breaks: str = "breaks",
) -> pd.DataFrame:
    """One row per panel row with the rebuilt return, SPY's return, and ``label_status``.

    ``breaks`` is a relation with ``ticker`` and ``trading_date`` of breaking jumps.
    """
    df = con.execute(
        f"""
        with bars_i as (
            select ticker, trading_date, close,
                   row_number() over (partition by ticker order by trading_date) as bar_idx
            from {bars}
        ),
        ticker_info as (
            select ticker, max(trading_date) as last_date,
                   cast(max(fetched_at) as date) as last_fetch_day
            from {bars} group by 1
        ),
        p as (
            select cik, ticker, now_q, now_year, timepoint_a, stored_forward_return,
                   last_day(make_date(cast(now_q // 4 as integer),
                                      cast(3 * (now_q % 4) + 3 as integer), 1)) as horizon_end
            from {panel}
        ),
        a as (
            select p.*, b.trading_date as date_a, b.close as close_a, b.bar_idx as idx_a
            from p asof left join bars_i b
              on p.ticker = b.ticker and p.timepoint_a >= b.trading_date
        ),
        e as (
            select a.*, b.trading_date as date_end, b.close as close_end, b.bar_idx as idx_end
            from a asof left join bars_i b
              on a.ticker = b.ticker and a.horizon_end >= b.trading_date
        ),
        spy as (select trading_date, close from bars_i where ticker = '{config.MARKET_TICKER}'),
        s1 as (
            select e.*, s.close as spy_a
            from e asof left join spy s on e.date_a >= s.trading_date
        ),
        s2 as (
            select s1.*, s.close as spy_end
            from s1 asof left join spy s on s1.date_end >= s.trading_date
        )
        select s2.*, t.last_date, t.last_fetch_day,
               exists (
                   select 1 from {breaks} k
                   where k.ticker = s2.ticker and k.trading_date > s2.date_a
                     and k.trading_date <= s2.date_end
               ) as horizon_break
        from s2 left join ticker_info t using (ticker)
        """
    ).df()

    data_end = con.execute(f"select max(trading_date) from {bars}").fetchone()[0]
    cluster_dates = set(
        con.execute(
            f"""
            select last_date from (select ticker, max(trading_date) as last_date from {bars} group by 1)
            group by 1 having count(*) >= {config.BOUNDARY_CLUSTER_TICKERS}
            """
        ).df()["last_date"]
    )

    for col in ("timepoint_a", "horizon_end", "date_a", "date_end", "last_date", "last_fetch_day"):
        df[col] = pd.to_datetime(df[col])
    stale = pd.Timedelta(days=config.STALE_DAYS)
    n_horizon = (df["idx_end"] - df["idx_a"]).fillna(0)
    complete_end = (df["date_end"] >= df["horizon_end"] - stale) & (n_horizon > 0)
    bars_after = df["last_date"] > df["horizon_end"]
    at_boundary = (df["last_date"] >= df["last_fetch_day"] - pd.Timedelta(days=5)) | df[
        "last_date"
    ].isin(pd.to_datetime(list(cluster_dates)))

    conditions = [
        df["close_a"].isna(),
        df["timepoint_a"] - df["date_a"] > stale,
        df["horizon_end"] > pd.Timestamp(data_end),
        df["horizon_break"],
        complete_end,
        bars_after,
        at_boundary,
        n_horizon > 0,
    ]
    choices = [
        "no_bars",
        "stale_at_a",
        "unfinished",
        "split_break",
        "ok",
        "gap",
        "fetch_boundary",
        "ended_early",
    ]
    df["label_status"] = np.select(conditions, choices, default="no_horizon_bars")
    df["n_horizon_bars"] = n_horizon.astype(int)
    usable = df["label_status"].isin(USABLE_STATUSES)
    df["forward_return"] = np.where(usable, df["close_end"] / df["close_a"] - 1, np.nan)
    df["spy_return"] = np.where(usable, df["spy_end"] / df["spy_a"] - 1, np.nan)
    df["excess_return"] = df["forward_return"] - df["spy_return"]
    return df


def lookback_gap_flags(
    con: duckdb.DuckDBPyConnection, labels: pd.DataFrame, bars: str = "bars"
) -> pd.Series:
    """True where the 420-day feature window before A contains a hole of more than ``GAP_DAYS``."""
    con.register("lab_keys", labels[["cik", "now_q", "ticker", "timepoint_a"]])
    flags = con.execute(
        f"""
        with gaps as (
            select ticker, prev_date as gap_start, trading_date as gap_end from (
                select ticker, trading_date,
                       lag(trading_date) over (partition by ticker order by trading_date) as prev_date
                from {bars}
            ) where trading_date - prev_date > {config.GAP_DAYS}
        )
        select l.cik, l.now_q,
               exists (
                   select 1 from gaps g
                   where g.ticker = l.ticker and g.gap_end <= l.timepoint_a
                     and g.gap_end > l.timepoint_a - interval 420 day
               ) as lookback_gap
        from lab_keys l
        """
    ).df()
    con.unregister("lab_keys")
    merged = labels[["cik", "now_q"]].merge(flags, on=["cik", "now_q"], how="left")
    return merged["lookback_gap"].fillna(False).astype(bool)


def add_targets(df: pd.DataFrame) -> pd.DataFrame:
    """Targets on usable rows in quarters with at least ``MIN_NAMES_PER_QUARTER`` usable names."""
    out = df.copy()
    usable = out["label_status"].isin(USABLE_STATUSES)
    names = out[usable].groupby("now_q")["forward_return"].transform("size")
    eligible = pd.Series(False, index=out.index)
    eligible.loc[names.index] = names >= config.MIN_NAMES_PER_QUARTER
    out["eligible"] = eligible
    pct = out[eligible].groupby("now_q")["forward_return"].rank(pct=True, method="average")
    for col in ("y_bottom10", "y_loss25", "y_excess_loss25"):
        out[col] = np.nan
    out.loc[eligible, "y_bottom10"] = (pct <= config.BOTTOM_FRACTION).astype(float)
    out.loc[eligible, "y_loss25"] = (
        out.loc[eligible, "forward_return"] <= config.LOSS_THRESHOLD
    ).astype(float)
    has_spy = eligible & out["excess_return"].notna()
    out.loc[has_spy, "y_excess_loss25"] = (
        out.loc[has_spy, "excess_return"] <= config.LOSS_THRESHOLD
    ).astype(float)
    return out


def market_quarters(con: duckdb.DuckDBPyConnection, bars: str = "bars") -> pd.DataFrame:
    """SPY's calendar-quarter return and the crash-quarter flag the protocol declares."""
    spy = con.execute(
        f"select trading_date, close from {bars} where ticker = '{config.MARKET_TICKER}' order by 1"
    ).df()
    spy["trading_date"] = pd.to_datetime(spy["trading_date"])
    spy["q"] = spy["trading_date"].dt.year * 4 + (spy["trading_date"].dt.quarter - 1)
    last = spy.groupby("q")["close"].last()
    out = pd.DataFrame({"now_q": last.index, "spy_quarter_return": last.pct_change().to_numpy()})
    out["crash_quarter"] = out["spy_quarter_return"] <= config.CRASH_QUARTER_RETURN
    out["quarter"] = out["now_q"].map(config.quarter_label)
    return out.dropna(subset=["spy_quarter_return"]).reset_index(drop=True)


def _audit_report(df: pd.DataFrame, breaks: pd.DataFrame, mq: pd.DataFrame) -> str:
    status = (
        df.groupby("label_status")
        .agg(rows=("cik", "size"), stored_label_present=("stored_forward_return", lambda s: int(s.notna().sum())))
        .sort_values("rows", ascending=False)
    )
    status["share"] = status["rows"] / len(df)

    both = df[df["label_status"].isin(USABLE_STATUSES) & df["stored_forward_return"].notna()]
    diff = (both["forward_return"] - both["stored_forward_return"]).abs()
    match_share = float((diff < 1e-6).mean())

    zeros = df[df["stored_forward_return"] == 0]
    zero_q = (
        zeros.assign(quarter=zeros["now_q"].map(config.quarter_label))
        .pivot_table(index="quarter", columns="label_status", values="cik", aggfunc="size", fill_value=0)
    )
    zero_q = zero_q[zero_q.sum(axis=1) >= 100]

    null_stored = df[df["stored_forward_return"].isna()]
    recovered = null_stored["label_status"].isin(USABLE_STATUSES)
    null_status = null_stored["label_status"].value_counts().to_frame("rows")
    null_status.index.name = "label_status"

    by_year = (
        df[df["now_year"] <= 2025]
        .groupby("now_year")
        .agg(
            rows=("cik", "size"),
            usable=("label_status", lambda s: float(s.isin(USABLE_STATUSES).mean())),
            stored_present=("stored_forward_return", lambda s: float(s.notna().mean())),
            lookback_gap=("lookback_gap", "mean"),
        )
    )
    by_year.index = by_year.index.astype(str)
    eligible = df[df["eligible"]]
    targets = eligible[["y_bottom10", "y_loss25", "y_excess_loss25"]].mean().to_frame("base_rate")
    targets.index.name = "target"

    n_break_tickers = breaks["ticker"].nunique()
    fetch_breaks = int(breaks["fetch_changed"].sum())
    reverse_like = int((breaks["split_factor"] >= 4.5).sum())
    crash = mq[mq["crash_quarter"]]

    return f"""
# Label audit

Rebuilt `forward_return` from `market_daily_bars`, using the same definition as signalforge3: the last close on or before the nowcast quarter end, divided by the last close on or before TimePoint A, minus one. The panel has {len(df):,} rows after dropping the pre-2010 Apple rows.

## Status of every row

{md_table(status, index=True)}

Only `ok` and `ended_early` rows carry targets.

## Agreement with the stored label

On the {len(both):,} rows where the stored and rebuilt returns both exist, **{match_share:.1%}** agree to within 1e-6.

## Stored zero returns

The stored `forward_return` is exactly zero on {len(zeros):,} rows. The table shows quarters with at least 100 such rows, split by rebuilt status:

{md_table(zero_q, index=True)}

The 2022Q3 and 2022Q4 zeros come from a hole in the bars: {df.loc[df['now_q'].isin([8090, 8091]) & (df['label_status'] == 'stale_at_a')].shape[0]:,} rows in those quarters have no bar within {config.STALE_DAYS} days of A. About 2,000 tickers have no bars from mid-June 2022 until a later download window. Neither the price at A nor the price features can be trusted for those rows, so they are excluded rather than repaired.

## Rows with no stored label

Of the {len(null_stored):,} rows with a null stored `forward_return`, the rebuild recovers **{int(recovered.sum()):,}**. Their rebuilt statuses:

{md_table(null_status, index=True)}

Most are download holes (`gap`), tickers with no bars, or horizons past the end of a download window (`fetch_boundary`). Yahoo returns little or no history for delisted tickers, so a delisting loss is usually invisible here. The `ended_early` status catches only the few tickers whose bars stop on a date that is not a download boundary ({int((df['label_status'] == 'ended_early').sum()):,} rows). The worst outcomes are therefore under-represented, and this study cannot say how the score performs on delistings.

The stored labels also include {int(((df['label_status'] == 'gap') & df['stored_forward_return'].notna()).sum()):,} `gap` rows and {int(((df['label_status'] == 'stale_at_a') & df['stored_forward_return'].notna()).sum()):,} `stale_at_a` rows. Those stored returns were measured over a partial or stale window and are dropped here.

## Split-adjustment breaks

{len(breaks):,} day-over-day jumps sit within {config.SPLIT_TOLERANCE:.0%} of a split ratio, across {n_break_tickers:,} tickers. {fetch_breaks:,} of them straddle a change in download day, and {reverse_like:,} are upward jumps of 4.5x or more, the signature of an unadjusted reverse split. Both kinds are treated as breaking; a horizon containing one gets `split_break`. Other near-ratio jumps (mostly −50% or −67% days) are kept, because real moves of that size happen.

## Usable share by nowcast year

`lookback_gap` is the share of rows whose 420-day feature window has a hole longer than {config.GAP_DAYS} days. Those rows keep their label, but their long-window price features (momentum, 52-week high, SMA200, beta) are measured over a shorter real span.

{md_table(by_year, index=True)}

## Targets on eligible rows

{int(df['eligible'].sum()):,} rows are eligible: usable status, in a quarter with at least {config.MIN_NAMES_PER_QUARTER} usable names.

{md_table(targets, index=True)}

## Declared crash quarters

Nowcast quarters where SPY returned {config.CRASH_QUARTER_RETURN:.0%} or worse: {", ".join(crash['quarter']) if len(crash) else "none"}.
"""


def main() -> None:
    t = time.time()
    con = duckdb.connect()
    con.execute(f"create view bars as select * from '{config.BARS_PARQUET.as_posix()}'")
    con.execute(f"create view panel as select * from '{config.PANEL_PARQUET.as_posix()}'")

    breaks = find_split_breaks(con)
    breaks.to_parquet(config.SPLIT_BREAKS_PARQUET, index=False)
    con.register("breaks", breaks[breaks["breaking"]][["ticker", "trading_date"]])

    df = rebuild_forward_returns(con)
    df["lookback_gap"] = lookback_gap_flags(con, df)
    df = add_targets(df)
    mq = market_quarters(con)
    mq.to_parquet(config.MARKET_QUARTERS_PARQUET, index=False)

    keep = [
        "cik", "ticker", "now_q", "now_year", "timepoint_a", "horizon_end", "date_a", "date_end",
        "close_a", "close_end", "n_horizon_bars", "label_status", "lookback_gap", "eligible",
        "stored_forward_return", "forward_return", "spy_return", "excess_return",
        "y_bottom10", "y_loss25", "y_excess_loss25",
    ]
    df[keep].to_parquet(config.LABELS_PARQUET, index=False)
    path = write_report("label_audit.md", _audit_report(df, breaks, mq))
    print(df["label_status"].value_counts().to_string())
    print(f"eligible rows: {int(df['eligible'].sum()):,}")
    print(f"wrote {config.LABELS_PARQUET} and {path} in {time.time() - t:.0f}s")


if __name__ == "__main__":
    main()
