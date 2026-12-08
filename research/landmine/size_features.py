"""Size and liquidity features at TimePoint A that do not leak future stock splits.

Yahoo closes are split-adjusted to the download date (September 2026), while EDGAR
share counts are as reported. ``close x shares`` therefore understates the market cap
of any company that split later, and a raw adjusted close is not the price people
traded at. Two groups of features avoid that:

- Split-invariant: dollar volume (``close x volume``), Amihud illiquidity, zero-volume
  days, and the dollar-volume trend. A split scales close and volume in opposite
  directions, so these need no correction.
- Split-corrected: market cap, as-traded price, and turnover. Splits are inferred
  from jumps in each company's as-reported share count, and the inferred factor
  converts share counts and prices to one basis.
"""

import json
import time

import duckdb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from research.landmine import config
from research.landmine.labels import nearest_split_ratio
from research.landmine.reporting import md_table, write_report

KNOWN_SPLITS = (
    ("0000320193", "AAPL", "2014-06-09", 7.0),
    ("0000320193", "AAPL", "2020-08-31", 4.0),
    ("0001045810", "NVDA", "2021-07-20", 4.0),
    ("0001045810", "NVDA", "2024-06-10", 10.0),
    ("0001318605", "TSLA", "2020-08-31", 5.0),
    ("0001318605", "TSLA", "2022-08-25", 3.0),
    ("0001018724", "AMZN", "2022-06-06", 20.0),
    ("0001652044", "GOOGL", "2022-07-18", 20.0),
)
KNOWN_MARKET_CAPS = (
    ("AAPL", "2020-10-30", 1.85e12),
    ("MSFT", "2021-07-29", 2.15e12),
    ("NVDA", "2021-07-01", 5.0e11),
    ("NVDA", "2024-07-01", 3.05e12),
    ("TSLA", "2020-10-26", 4.0e11),
    ("AMZN", "2022-07-29", 1.37e12),
)
MARKET_CAP_TOLERANCE = 0.25
MAX_SPLIT_FACTOR = 500.0
MIN_SERIES_OBS = 4


def dollar_volume_features(
    con: duckdb.DuckDBPyConnection, panel: str = "panel", bars: str = "bars"
) -> pd.DataFrame:
    """Liquidity features from the sessions on or before each row's TimePoint A."""
    df = con.execute(
        f"""
        with bars_r as (
            select ticker, trading_date, volume, close * volume as dv,
                   close / lag(close) over (partition by ticker order by trading_date) - 1 as ret
            from {bars}
        ),
        j as (
            select p.cik, p.now_q, b.dv, b.ret, b.volume,
                   row_number() over (partition by p.cik, p.now_q order by b.trading_date desc) as rn
            from {panel} p join bars_r b
              on b.ticker = p.ticker
             and b.trading_date <= p.timepoint_a
             and b.trading_date > p.timepoint_a - interval 200 day
        )
        select cik, now_q,
               count(*) filter (where rn <= 60) as n_sessions_60,
               median(dv) filter (where rn <= 20) as dv20,
               median(dv) filter (where rn <= 30) as dv30,
               median(dv) filter (where rn <= 60) as dv60,
               median(dv) filter (where rn <= 120) as dv120,
               median(dv) filter (where rn > 20 and rn <= 60) as dv21_60,
               avg(abs(ret) / dv) filter (where rn <= 60 and dv > 0) as amihud60,
               avg(cast(volume = 0 as double)) filter (where rn <= 60) as zero_volume_share_60d
        from j group by 1, 2
        """
    ).df()
    enough = df["n_sessions_60"] >= 20
    out = pd.DataFrame({"cik": df["cik"], "now_q": df["now_q"]})
    out["dv60"] = df["dv60"].where(enough)
    for days in (30, 60, 120):
        out[f"log_dollar_volume_{days}d"] = np.log1p(df[f"dv{days}"]).where(enough)
    out["log_amihud_60d"] = np.log(df["amihud60"].clip(lower=1e-15)).where(enough)
    out["zero_volume_share_60d"] = df["zero_volume_share_60d"].where(enough)
    with np.errstate(divide="ignore", invalid="ignore"):
        trend = np.log(df["dv20"] / df["dv21_60"])
    out["dollar_volume_trend_60d"] = trend.replace([np.inf, -np.inf], np.nan).where(enough)
    return out


def share_series(facts: pd.DataFrame) -> pd.DataFrame:
    """One as-reported share count per CIK and period end, from a single concept per CIK.

    The concept is the first of ``SHARES_CONCEPTS`` with at least ``MIN_SERIES_OBS``
    observations, so a series never jumps between, say, a balance-sheet count and a
    cover-page count for one share class. Within a period end the earliest filing wins,
    which keeps the count as first reported rather than as later restated for a split.
    """
    f = facts[facts["period_end"] <= facts["filed"]].copy()
    f["rank"] = f["concept"].map({c: i for i, c in enumerate(config.SHARES_CONCEPTS)})
    counts = f.groupby(["cik", "rank"]).size().rename("n").reset_index()
    counts["enough"] = counts["n"] >= MIN_SERIES_OBS
    counts = counts.sort_values(["cik", "enough", "rank"], ascending=[True, False, True])
    chosen = counts.drop_duplicates("cik")[["cik", "rank"]]
    f = f.merge(chosen, on=["cik", "rank"])
    f = f.sort_values(["cik", "period_end", "filed", "period_start"], ascending=[True, True, True, False])
    f = f.drop_duplicates(["cik", "period_end"])
    return f[["cik", "concept", "period_end", "filed", "value"]].reset_index(drop=True)


def _drop_glitches(series: pd.DataFrame) -> pd.DataFrame:
    """Drop single observations that are out of line with both neighbours.

    Two shapes count: a jump that immediately reverts, and a value more than 50x away
    from both neighbours in the same direction (a count filed in thousands next to a
    real split, for example).
    """
    s = series.copy()
    logv = np.log(s["value"])
    prev = logv.groupby(s["cik"]).shift(1)
    nxt = logv.groupby(s["cik"]).shift(-1)
    jump_in = logv - prev
    jump_out = nxt - logv
    reverts = (jump_in.abs() > np.log(1.45)) & ((jump_in + jump_out).abs() < config.SPLIT_TOLERANCE)
    far = np.log(50.0)
    spike = ((jump_in > far) & (jump_out < -far)) | ((jump_in < -far) & (jump_out > far))
    return s[~(reverts | spike).fillna(False)].reset_index(drop=True)


def infer_splits(series: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Find split-like jumps in each share series and the factor that rebases every count.

    Returns the series with ``basis_factor``, the multiplier that converts the
    as-reported count to the latest split basis, and a table of inferred splits. A split
    between observations ``i - 1`` and ``i`` happened after ``p1`` (period end of ``i - 1``)
    and before ``f2`` (filing date of ``i``). ``p2`` is the period end of ``i``.
    """
    s = _drop_glitches(series.sort_values(["cik", "period_end"]))
    g = s.groupby("cik")
    ratio = s["value"] / g["value"].shift(1)
    factor = nearest_split_ratio(ratio.fillna(1.0).to_numpy())
    factor[np.abs(factor) >= MAX_SPLIT_FACTOR] = 0.0
    multiplier = np.where(factor > 0, factor, np.where(factor < 0, -1.0 / np.where(factor == 0, 1, factor), 1.0))
    s["split_multiplier"] = multiplier
    log_m = np.log(s["split_multiplier"])
    total = log_m.groupby(s["cik"]).transform("sum")
    through_self = log_m.groupby(s["cik"]).cumsum()
    s["basis_factor"] = np.exp(total - through_self)

    is_split = s["split_multiplier"] != 1.0
    prev_end = g["period_end"].shift(1)
    splits = pd.DataFrame(
        {
            "cik": s.loc[is_split, "cik"],
            "p1": prev_end[is_split],
            "p2": s.loc[is_split, "period_end"],
            "f2": s.loc[is_split, "filed"],
            "multiplier": s.loc[is_split, "split_multiplier"],
            "ratio": ratio[is_split],
        }
    ).reset_index(drop=True)
    return s, splits


def market_cap_features(
    con: duckdb.DuckDBPyConnection,
    rows: pd.DataFrame,
    series: pd.DataFrame,
    splits: pd.DataFrame,
) -> pd.DataFrame:
    """Split-consistent market cap, as-traded price, and the split factors used.

    ``rows`` has ``cik, now_q, timepoint_a, close_a`` (the adjusted close at A).
    """
    con.register("mc_rows", rows[["cik", "now_q", "timepoint_a", "close_a"]])
    con.register("mc_series", series[["cik", "period_end", "filed", "value", "basis_factor"]])
    con.register("mc_splits", splits[["cik", "p1", "p2", "f2", "multiplier"]])
    df = con.execute(
        """
        with obs as (
            select r.*, s.period_end as shares_period_end, s.value as shares_reported,
                   s.basis_factor
            from mc_rows r asof left join mc_series s
              on r.cik = s.cik and r.timepoint_a >= s.filed
        ),
        px as (
            select r.cik, r.now_q,
                   exp(coalesce(sum(ln(k.multiplier)) filter (where k.p2 > r.timepoint_a), 0)) as price_factor,
                   coalesce(bool_or(k.p1 < r.timepoint_a and r.timepoint_a < k.f2), false) as split_window_ambiguous
            from mc_rows r left join mc_splits k on r.cik = k.cik
            group by 1, 2
        )
        select obs.*, px.price_factor, px.split_window_ambiguous
        from obs left join px using (cik, now_q)
        """
    ).df()
    for name in ("mc_rows", "mc_series", "mc_splits"):
        con.unregister(name)
    df["timepoint_a"] = pd.to_datetime(df["timepoint_a"])
    df["shares_period_end"] = pd.to_datetime(df["shares_period_end"])
    fresh = df["shares_period_end"] >= df["timepoint_a"] - pd.Timedelta(days=365)
    df["market_cap"] = (df["close_a"] * df["shares_reported"] * df["basis_factor"]).where(fresh)
    df["market_cap_naive"] = (df["close_a"] * df["shares_reported"]).where(fresh)
    df["price_as_traded"] = df["close_a"] * df["price_factor"]
    df["log_market_cap"] = np.log(df["market_cap"])
    df["log_price"] = np.log(df["price_as_traded"])
    df["price_under_5"] = (df["price_as_traded"] < 5).astype(float).where(df["price_as_traded"].notna())
    return df


def validate_known_splits(splits: pd.DataFrame, slack_days: int = 120) -> pd.DataFrame:
    """Whether each known split shows up with the right factor in the inferred table."""
    rows = []
    for cik, ticker, when, factor in KNOWN_SPLITS:
        day = pd.Timestamp(when)
        cand = splits[
            (splits["cik"] == cik)
            & (pd.to_datetime(splits["p1"]) < day + pd.Timedelta(days=slack_days))
            & (pd.to_datetime(splits["f2"]) > day - pd.Timedelta(days=slack_days))
        ]
        hit = cand[np.isclose(cand["multiplier"], factor, rtol=0.01)]
        rows.append(
            {
                "ticker": ticker,
                "split_date": when,
                "factor": factor,
                "found": len(hit) > 0,
                "inferred_multipliers": ", ".join(f"{m:g}" for m in cand["multiplier"]) or "none",
            }
        )
    return pd.DataFrame(rows)


def validate_market_caps(features: pd.DataFrame, tickers: pd.Series) -> pd.DataFrame:
    """Reconstructed market caps next to approximate published values."""
    f = features.assign(ticker=tickers.to_numpy())
    rows = []
    for ticker, when, expected in KNOWN_MARKET_CAPS:
        day = pd.Timestamp(when)
        cand = f[(f["ticker"] == ticker) & ((f["timepoint_a"] - day).abs() <= pd.Timedelta(days=10))]
        got = float(cand["market_cap"].iloc[0]) if len(cand) else float("nan")
        naive = float(cand["market_cap_naive"].iloc[0]) if len(cand) else float("nan")
        rows.append(
            {
                "ticker": ticker,
                "timepoint_a": when,
                "expected_usd_bn": expected / 1e9,
                "reconstructed_usd_bn": got / 1e9,
                "naive_usd_bn": naive / 1e9,
                "within_tolerance": bool(abs(got / expected - 1) <= MARKET_CAP_TOLERANCE),
            }
        )
    return pd.DataFrame(rows)


def _bm_audit(panel: pd.DataFrame, feats: pd.DataFrame, labels: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """How the split mismatch changes the panel's book-to-market and earnings yield."""
    d = panel[["cik", "now_q", "book_to_market", "earnings_yield"]].merge(
        feats[["cik", "now_q", "basis_factor"]], on=["cik", "now_q"], how="left"
    )
    d = d.merge(labels[["cik", "now_q", "forward_return", "eligible"]], on=["cik", "now_q"], how="left")
    d["bm_fixed"] = d["book_to_market"] / d["basis_factor"]
    affected = d["basis_factor"].notna() & ~np.isclose(d["basis_factor"], 1.0)
    has_bm = d["book_to_market"].notna()
    summary = {
        "rows_with_bm": int(has_bm.sum()),
        "rows_with_bm_affected": int((has_bm & affected).sum()),
        "rows_affected_forward_split": int((has_bm & (d["basis_factor"] > 1.01)).sum()),
        "rows_affected_reverse_split": int((has_bm & (d["basis_factor"] < 0.99)).sum()),
    }
    ev = d[d["eligible"].fillna(False).astype(bool) & has_bm & d["bm_fixed"].notna()]
    ics = []
    for _, g in ev.groupby("now_q"):
        if len(g) < 50:
            continue
        ics.append(
            {
                "panel": spearmanr(g["book_to_market"], g["forward_return"]).statistic,
                "fixed": spearmanr(g["bm_fixed"], g["forward_return"]).statistic,
            }
        )
    ic = pd.DataFrame(ics)
    summary["ic_panel_mean"] = float(ic["panel"].mean())
    summary["ic_fixed_mean"] = float(ic["fixed"].mean())
    summary["ic_quarters"] = int(len(ic))
    d["group"] = np.select(
        [d["basis_factor"] > 1.01, d["basis_factor"] < 0.99],
        ["later forward split", "later reverse split"],
        "no later split",
    )
    eligible = d["eligible"].fillna(False).astype(bool)
    grp = d[eligible].groupby("group")["forward_return"].agg(rows="size", median="median")
    summary["affected_eligible_rows"] = int((affected & eligible).sum())
    return grp, summary


def main() -> None:
    t = time.time()
    con = duckdb.connect()
    con.execute(f"create view bars as select * from '{config.BARS_PARQUET.as_posix()}'")
    con.execute(f"create view panel as select * from '{config.PANEL_PARQUET.as_posix()}'")
    panel = con.execute("select * from panel").df()
    labels = pd.read_parquet(config.LABELS_PARQUET)

    liquidity = dollar_volume_features(con)
    print(f"liquidity features: {len(liquidity):,} rows ({time.time() - t:.0f}s)")

    facts = pd.read_parquet(config.SHARES_PARQUET)
    for col in ("period_end", "filed"):
        facts[col] = pd.to_datetime(facts[col])
    series, splits = infer_splits(share_series(facts))
    splits.to_parquet(config.SPLITS_PARQUET, index=False)
    print(f"share series: {len(series):,} obs, {series['cik'].nunique():,} CIKs, {len(splits):,} inferred splits")

    rows = labels[["cik", "now_q", "timepoint_a", "close_a"]].copy()
    rows["timepoint_a"] = pd.to_datetime(rows["timepoint_a"])
    mc = market_cap_features(con, rows, series, splits)
    feats = liquidity.merge(
        mc[
            [
                "cik", "now_q", "market_cap", "market_cap_naive", "price_as_traded", "log_market_cap",
                "log_price", "price_under_5", "basis_factor", "price_factor", "split_window_ambiguous",
                "timepoint_a",
            ]
        ],
        on=["cik", "now_q"],
        how="outer",
    )
    feats["turnover_60d"] = feats["dv60"] / feats["market_cap"]

    split_check = validate_known_splits(splits)
    tickers = feats[["cik", "now_q"]].merge(panel[["cik", "now_q", "ticker"]], on=["cik", "now_q"], how="left")["ticker"]
    cap_check = validate_market_caps(feats, tickers)
    passed = bool(split_check["found"].all() and cap_check["within_tolerance"].all())

    bm = feats[["cik", "now_q", "basis_factor"]].merge(
        panel[["cik", "now_q", "book_to_market", "earnings_yield"]], on=["cik", "now_q"], how="right"
    )
    factor = bm["basis_factor"].fillna(1.0)
    feats = feats.merge(
        pd.DataFrame(
            {
                "cik": bm["cik"],
                "now_q": bm["now_q"],
                "book_to_market_fixed": bm["book_to_market"] / factor,
                "earnings_yield_fixed": bm["earnings_yield"] / factor,
            }
        ),
        on=["cik", "now_q"],
        how="outer",
    )
    group_table, bm_summary = _bm_audit(panel, feats, labels)

    feats.drop(columns=["timepoint_a"]).to_parquet(config.SIZE_PARQUET, index=False)
    config.SIZE_VALIDATION_JSON.write_text(
        json.dumps({"split_correction_validated": passed, **bm_summary}, indent=2), encoding="utf-8"
    )

    coverage = (
        feats.merge(labels[["cik", "now_q", "eligible"]], on=["cik", "now_q"])
        .query("eligible")[list(config.SIZE_FEATURES)]
        .notna()
        .mean()
        .to_frame("filled_on_eligible_rows")
    )
    coverage.index.name = "feature"
    split_years = pd.to_datetime(splits["p2"]).dt.year.value_counts().sort_index()
    split_kind = pd.DataFrame(
        {
            "year": split_years.index.astype(str),
            "forward": [int(((pd.to_datetime(splits["p2"]).dt.year == y) & (splits["multiplier"] > 1)).sum()) for y in split_years.index],
            "reverse": [int(((pd.to_datetime(splits["p2"]).dt.year == y) & (splits["multiplier"] < 1)).sum()) for y in split_years.index],
        }
    )
    split_kind = split_kind[split_kind["year"].astype(int).between(2008, 2026)]
    text = f"""
# Size and liquidity features

Built for {len(feats):,} panel rows from the bars on or before each row's TimePoint A and from EDGAR share counts filed on or before A.

## Coverage on eligible rows

{md_table(coverage, index=True)}

## Inferred splits

The share series uses one concept per CIK ({len(series):,} observations across {series['cik'].nunique():,} CIKs). Consecutive counts that differ by a split ratio (within {config.SPLIT_TOLERANCE:.0%}, up to {MAX_SPLIT_FACTOR:g}x) are treated as splits, after dropping single observations that jump and revert. {len(splits):,} splits were inferred. Some will be share issuances (a SPAC merger that doubles the count, for example) that happen to land near a split ratio. Such a false split shifts the market cap of that company's earlier rows by the inferred factor. The checks below cover only mega caps, so errors of that kind among small caps remain possible.

{md_table(split_kind)}

## Validation against known splits

{md_table(split_check)}

## Validation against published market caps

`naive` is close times as-reported shares, which is what the panel's `book_to_market` and `earnings_yield` use.

{md_table(cap_check, digits=0)}

**Split correction validated: {"yes" if passed else "no"}.** {"Market cap, as-traded price, low-price flag, turnover, and the corrected book-to-market and earnings yield are used." if passed else "Only the split-invariant liquidity features are used; market cap, price, and turnover are dropped."}

## Effect on the panel's book-to-market and earnings yield

{bm_summary['rows_with_bm_affected']:,} of {bm_summary['rows_with_bm']:,} rows with `book_to_market` are affected: {bm_summary['rows_affected_forward_split']:,} belong to companies that split forward later (book-to-market overstated), and {bm_summary['rows_affected_reverse_split']:,} to companies that reverse split later (understated). Mean per-quarter rank correlation with forward return over {bm_summary['ic_quarters']} quarters: panel version {bm_summary['ic_panel_mean']:+.4f}, corrected {bm_summary['ic_fixed_mean']:+.4f}.

Median forward return on eligible rows, by what the company did later:

{md_table(group_table, index=True, digits=4)}

Whether a company splits later is future information. The uncorrected features carry some of it: book-to-market is overstated for later forward splitters and understated for later reverse splitters. The study therefore uses the corrected versions{"" if passed else " only if the correction validates; it did not, so the panel values are used unchanged"}.
"""
    path = write_report("size_features.md", text)
    print(split_check.to_string())
    print(cap_check.to_string())
    print(f"validated={passed}; wrote {config.SIZE_PARQUET} and {path} in {time.time() - t:.0f}s")


if __name__ == "__main__":
    main()
