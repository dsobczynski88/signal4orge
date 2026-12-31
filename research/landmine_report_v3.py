"""Build the v3 landmine report.

The page is one self-contained HTML file. The first view is every flagged
name for the quarter, worst rank first, with sector and index filters.
Clicking a name shows the prior four quarters and an Analyze button.
A quarter picker also shows how many
index members in each sector sit in the worst tenth of that quarter's fresh
scores. Clicking a sector lists the flagged names. A second view bins flagged names by predicted rank, in groups of 20
starting at 1–20. The line shows the share of the worst 10% of returns those
flags capture, on a 0–100% axis. Each bin is marked with how many times the
base rate its flags hit the worst 10%. Clicking a sector does not change this chart.
Clicking a bin lists those names, and the list stays when the cursor moves away.
The recommendation block is a placeholder.

Flags are the highest 10% of scores in the full fresh universe, then limited
to S&P 500, Nasdaq-100, and Dow 30 members. A name in two indices counts in
both columns and once in the drill-down. Each table also has a Total for every
fresh name in the sector, counted once.

The page does not download constituents or news. Snapshots live in
``research/constituents/``. Pass ``--refresh-constituents`` to replace them
from the public Wikipedia lists.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from research.landmine.config import quarter_end, quarter_label

REPO = Path(__file__).resolve().parents[1]
CONSTITUENTS = REPO / "research" / "constituents"
EXCHANGES = CONSTITUENTS / "exchanges.csv"
SECTORS = Path(r"C:\Users\dsobc\Desktop\signalforge3\notebooks\_yahoo_sector_cache.csv")
CHAMPION = REPO / "models" / "champion" / "model.joblib"
BARS = REPO / "data" / "derived" / "bars.parquet"
Q4_PANEL = REPO / "data" / "raw" / "2026Q3" / "quarterly_feature_panel_4_2026.parquet"
RAW_Q3_BARS = REPO / "data" / "raw" / "2026Q3" / "bars.parquet"
Q3_HORIZON = date(2026, 9, 30)
Q3_QUARTER = "2026Q3"
Q4_QUARTER = "2026Q4"
OUT = REPO / "research" / "landmine_report_v3.html"
PRICE_STALE_DAYS = 7

INDICES = ("S&P 500", "Nasdaq-100", "Dow 30")
VENUES = ("NYSE", "Nasdaq", "OTC", "Other")
DISPLAY_QUARTERS = ("2025Q4", "2026Q1", "2026Q2", "2026Q3", "2026Q4")
HISTORY_QUARTERS = 4
TRAILING_SESSIONS = 126
MIN_COMPLETE_ROWS = 50
USABLE_STATUSES = frozenset({"ok", "ended_early"})

SOURCES = {
    "sp500": ("S&P 500", "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies", 500),
    "nasdaq100": ("Nasdaq-100", "https://en.wikipedia.org/wiki/List_of_NASDAQ-100_companies", 100),
    "dow30": ("Dow 30", "https://en.wikipedia.org/wiki/List_of_Dow_Jones_Industrial_Average_companies", 30),
}


def quarter_id(label: str) -> int:
    """Turn ``2026Q3`` into ``year * 4 + (quarter - 1)``, matching the study index."""
    year, quarter = label.split("Q")
    return int(year) * 4 + (int(quarter) - 1)


def canon(ticker: object) -> str:
    """Yahoo-style symbol: upper case, dots and slashes written as hyphens."""
    text = str(ticker).upper().strip().replace(".", "-").replace("/", "-")
    return text.split("[", 1)[0].strip()


def flag_worst_tenth(scores: pd.Series) -> pd.Series:
    """True for the highest 10% of scores. A higher score is a weaker name.

    Average-rank percentile, strict above 0.9, so a score sitting exactly on
    the boundary stays unflagged. The cut is the whole set passed in, which
    for the report is the full fresh universe of the quarter.
    """
    return scores.rank(method="average", pct=True) > 0.9


def prior_quarter_labels(quarter: str, n: int = 2) -> list[str]:
    """The `n` nowcast quarters immediately before `quarter`, nearest first."""
    start = quarter_id(quarter)
    return [quarter_label(start - offset) for offset in range(1, n + 1)]


def quarter_is_complete(rows: pd.DataFrame, as_of: date) -> bool:
    """A quarter is complete when its end is before `as_of` and enough names have a rebuilt return."""
    if rows.empty or "now_q" not in rows.columns:
        return False
    quarter_id = int(rows["now_q"].iloc[0])
    if quarter_end(quarter_id) >= as_of:
        return False
    usable = rows["label_status"].isin(USABLE_STATUSES) & rows["forward_return"].notna()
    return int(usable.sum()) >= MIN_COMPLETE_ROWS


def quarters_needed(available: set[str]) -> list[str]:
    """Display quarters that have fresh rows, plus four priors for each timeline.

    Realized medians still read only the two nearest completed priors.
    """
    display = [quarter for quarter in DISPLAY_QUARTERS if quarter in available]
    needed = set(display)
    for quarter in display:
        needed.update(prior_quarter_labels(quarter, HISTORY_QUARTERS))
    return [quarter for quarter in sorted(needed, key=quarter_id) if quarter in available]


def sector_index_counts(members: pd.DataFrame) -> pd.DataFrame:
    """Flagged and member counts per sector and index. One ticker counts once per index."""
    if members.empty:
        return pd.DataFrame(columns=["sector", "index", "member_n", "flagged_n"])
    uniq = members.drop_duplicates(["sector", "index", "ticker"])
    grouped = uniq.groupby(["sector", "index"], as_index=False).agg(
        member_n=("ticker", "nunique"),
        flagged_n=("flagged", "sum"),
    )
    grouped["member_n"] = grouped["member_n"].astype(int)
    grouped["flagged_n"] = grouped["flagged_n"].astype(int)
    return grouped


def sector_lists(members: pd.DataFrame) -> dict[str, dict[str, list[dict]]]:
    """Flagged and unflagged names per sector. A dual-listed ticker appears once.

    A row with a missing index is a fresh name in none of the three indices.
    """
    if members.empty:
        return {}
    work = members.sort_values(["score", "rank"], ascending=[False, True], kind="mergesort")
    rows: list[dict] = []
    for (sector, ticker), group in work.groupby(["sector", "ticker"], sort=False):
        best = group.iloc[0]
        indices = sorted(
            {
                str(value)
                for value in group["index"].unique()
                if pd.notna(value) and str(value).strip()
            }
        )
        rows.append(
            {
                "sector": sector,
                "ticker": ticker,
                "indices": indices,
                "score": float(best["score"]),
                "rank": int(best["rank"]),
                "flagged": bool(group["flagged"].astype(bool).any()),
                "exchange": "" if "exchange" not in group.columns or pd.isna(best["exchange"]) else str(best["exchange"]),
            }
        )
    frame = pd.DataFrame(rows)
    out: dict[str, dict[str, list[dict]]] = {}
    for sector, group in frame.groupby("sector", sort=False):
        flagged = group[group["flagged"]].sort_values(["rank", "ticker"])
        clear = group[~group["flagged"]].sort_values(["rank", "ticker"])
        columns = ["ticker", "indices", "exchange", "score", "rank"]
        out[str(sector)] = {
            "flagged": flagged[columns].to_dict("records"),
            "clear": clear[columns].to_dict("records"),
        }
    return out


def trailing_returns(bars: pd.DataFrame, asks: pd.DataFrame, sessions: int = TRAILING_SESSIONS) -> pd.Series:
    """Price return from `sessions` trading days before `asof` through the close on or before `asof`.

    ``asks`` has ``ticker`` and ``asof``. Names without a bar on both ends are NaN.
    Only bars on or before ``asof`` are used.
    """
    if asks.empty:
        return pd.Series(dtype=float, index=asks.index)
    clean = bars.dropna(subset=["ticker", "trading_date", "close"]).copy()
    clean["ticker"] = clean["ticker"].map(canon)
    clean["trading_date"] = pd.to_datetime(clean["trading_date"])
    if getattr(clean["trading_date"].dt, "tz", None) is not None:
        clean["trading_date"] = clean["trading_date"].dt.tz_localize(None)
    clean = clean[clean["close"] > 0]
    clean = clean.drop_duplicates(["ticker", "trading_date"], keep="last")
    clean = clean.sort_values(["ticker", "trading_date"])
    grouped: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for ticker, group in clean.groupby("ticker", sort=False):
        grouped[str(ticker)] = (
            group["trading_date"].to_numpy(dtype="datetime64[ns]"),
            group["close"].to_numpy(dtype=float),
        )
    values: list[float] = []
    asofs = pd.to_datetime(asks["asof"])
    if getattr(asofs.dt, "tz", None) is not None:
        asofs = asofs.dt.tz_localize(None)
    for ticker, asof in zip(asks["ticker"].map(canon), asofs, strict=True):
        pair = grouped.get(str(ticker))
        if pair is None or pd.isna(asof):
            values.append(np.nan)
            continue
        dates, closes = pair
        idx = int(np.searchsorted(dates, np.datetime64(asof), side="right") - 1)
        if idx < sessions:
            values.append(np.nan)
            continue
        earlier = float(closes[idx - sessions])
        if earlier <= 0:
            values.append(np.nan)
            continue
        values.append(float(closes[idx]) / earlier - 1.0)
    return pd.Series(values, index=asks.index, dtype=float)


def median_by_flag(rows: pd.DataFrame, value_col: str, sectors: list[str]) -> list[dict]:
    """Median of `value_col` for flagged and unflagged names, one record per sector.

    Counts are names with a finite value. A missing value is left out of the median.
    """
    records = []
    for sector in sectors:
        group = rows[rows["sector"] == sector] if len(rows) else rows
        flagged = group.loc[group["flagged"].astype(bool), value_col] if len(group) else pd.Series(dtype=float)
        clear = group.loc[~group["flagged"].astype(bool), value_col] if len(group) else pd.Series(dtype=float)
        flagged_median, flagged_n = _finite_median(flagged)
        clear_median, clear_n = _finite_median(clear)
        records.append(
            {
                "sector": sector,
                "flagged_median": flagged_median,
                "clear_median": clear_median,
                "flagged_n": flagged_n,
                "clear_n": clear_n,
            }
        )
    return records


def _finite_median(values: pd.Series) -> tuple[float | None, int]:
    finite = pd.to_numeric(values, errors="coerce").dropna()
    if finite.empty:
        return None, 0
    return float(finite.median()), int(len(finite))


def attach_membership(
    scored: pd.DataFrame, constituents: pd.DataFrame, sectors: pd.DataFrame
) -> pd.DataFrame:
    """Index members that have a fresh score. One row per index membership."""
    if scored.empty:
        return pd.DataFrame(columns=["sector", "index", "ticker", "score", "rank", "flagged", "timepoint_a", "forward_return"])
    scores = scored.copy()
    scores["key"] = scores["ticker"].map(canon)
    scores = scores.sort_values(["score", "rank"], ascending=[False, True], kind="mergesort")
    scores = scores.drop_duplicates("key", keep="first")
    members = constituents.copy()
    members["key"] = members["ticker"].map(canon)
    members = members.drop_duplicates(["key", "index"])
    sector_map = sectors.copy()
    sector_map["key"] = sector_map["ticker"].map(canon)
    sector_map = sector_map.drop_duplicates("key")[["key", "sector"]]
    merged = members.merge(scores, on="key", how="inner", suffixes=("_list", ""))
    merged = merged.merge(sector_map, on="key", how="left")
    merged["sector"] = merged["sector"].fillna("Unknown")
    merged["ticker"] = merged["key"]
    return merged


def dedupe_members(members: pd.DataFrame) -> pd.DataFrame:
    """One row per ticker, keeping the strongest score. Used for return medians."""
    if members.empty:
        return members.copy()
    ordered = members.sort_values(["score", "rank"], ascending=[False, True], kind="mergesort")
    return ordered.drop_duplicates("ticker", keep="first")


def scored_with_sector(scored: pd.DataFrame, sectors: pd.DataFrame) -> pd.DataFrame:
    """One row per fresh ticker, with a sector. A missing Yahoo sector is Unknown."""
    columns = ["ticker", "score", "rank", "flagged", "timepoint_a", "forward_return", "sector"]
    if scored.empty:
        return pd.DataFrame(columns=columns)
    scores = scored.copy()
    scores["key"] = scores["ticker"].map(canon)
    scores = scores.sort_values(["score", "rank"], ascending=[False, True], kind="mergesort")
    scores = scores.drop_duplicates("key", keep="first")
    sector_map = sectors.copy()
    sector_map["key"] = sector_map["ticker"].map(canon)
    sector_map = sector_map.drop_duplicates("key")[["key", "sector"]]
    merged = scores.merge(sector_map, on="key", how="left")
    merged["sector"] = merged["sector"].fillna("Unknown")
    merged["ticker"] = merged["key"]
    return merged[columns]


def sector_universe_counts(scored: pd.DataFrame, sectors: pd.DataFrame) -> pd.DataFrame:
    """Flagged and predicted counts for every fresh ticker, one row per sector.

    A ticker in two indices counts once. A ticker with no Yahoo sector is Unknown.
    """
    merged = scored_with_sector(scored, sectors)
    if merged.empty:
        return pd.DataFrame(columns=["sector", "member_n", "flagged_n"])
    grouped = merged.groupby("sector", as_index=False).agg(
        member_n=("ticker", "nunique"),
        flagged_n=("flagged", "sum"),
    )
    grouped["member_n"] = grouped["member_n"].astype(int)
    grouped["flagged_n"] = grouped["flagged_n"].astype(int)
    return grouped


def _attach_trailing(rows: pd.DataFrame, bars: pd.DataFrame) -> pd.DataFrame:
    """Copy `rows` and add the trailing return through each row's TimePoint A."""
    out = rows.copy()
    if out.empty:
        out["trailing"] = pd.Series(dtype=float)
        return out
    asks = pd.DataFrame(
        {"ticker": out["ticker"].to_numpy(), "asof": out["timepoint_a"].to_numpy()},
        index=out.index,
    )
    out["trailing"] = trailing_returns(bars, asks).to_numpy()
    return out


def _with_total(index_rows: list[dict], total_rows: list[dict]) -> list[dict]:
    """Attach the all-ticker medians beside the index-member medians, sector by sector."""
    merged = []
    for index_row, total_row in zip(index_rows, total_rows, strict=True):
        merged.append(
            {
                **index_row,
                "total_flagged_median": total_row["flagged_median"],
                "total_clear_median": total_row["clear_median"],
                "total_flagged_n": total_row["flagged_n"],
                "total_clear_n": total_row["clear_n"],
            }
        )
    return merged


def _attach_exchange(frame: pd.DataFrame, exchanges: pd.DataFrame) -> pd.DataFrame:
    """Add the SEC exchange. A ticker missing from the list stays blank."""
    out = frame.copy()
    if out.empty:
        out["exchange"] = pd.Series(dtype=str)
        return out
    labels = exchanges.copy()
    if labels.empty:
        out["exchange"] = ""
        return out
    labels["ticker"] = labels["ticker"].map(canon)
    labels["exchange"] = labels["exchange"].fillna("").astype(str).str.strip()
    labels = labels.drop_duplicates("ticker")[["ticker", "exchange"]]
    merged = out.drop(columns=["exchange"], errors="ignore").merge(labels, on="ticker", how="left")
    merged["exchange"] = merged["exchange"].fillna("")
    return merged


def _listing_label(exchange: str) -> str:
    """Name shown for a venue. A blank SEC field and a missing ticker share one label."""
    text = str(exchange).strip()
    return text or "Not on the SEC list"


def venue_group(exchange: str) -> str:
    """NYSE, Nasdaq, and OTC stay themselves. Every other listing is Other."""
    text = str(exchange).strip()
    if text in {"NYSE", "Nasdaq", "OTC"}:
        return text
    return "Other"


def sector_venue_counts(universe: pd.DataFrame) -> pd.DataFrame:
    """Flagged and member counts for each exchange group, one row per sector."""
    if universe.empty or "exchange" not in universe.columns:
        return pd.DataFrame(columns=["sector", "venue", "member_n", "flagged_n"])
    work = universe.copy()
    work["venue"] = work["exchange"].map(venue_group)
    grouped = work.groupby(["sector", "venue"], as_index=False).agg(
        member_n=("ticker", "nunique"),
        flagged_n=("flagged", "sum"),
    )
    grouped["member_n"] = grouped["member_n"].astype(int)
    grouped["flagged_n"] = grouped["flagged_n"].astype(int)
    return grouped


def listing_summary(universe: pd.DataFrame) -> list[dict]:
    """How many fresh names trade on each SEC exchange, largest venue first."""
    if universe.empty or "exchange" not in universe.columns:
        return []
    labels = universe["exchange"].map(_listing_label)
    counts = labels.value_counts()
    return [{"venue": str(venue), "n": int(count)} for venue, count in counts.items()]


def _counts_for(counts: pd.DataFrame, sector: str, venue_counts: pd.DataFrame) -> dict[str, dict[str, int]]:
    cells = {}
    for index in INDICES:
        hit = counts[(counts["sector"] == sector) & (counts["index"] == index)]
        if hit.empty:
            cells[index] = {"flagged": 0, "members": 0}
        else:
            cells[index] = {"flagged": int(hit["flagged_n"].iloc[0]), "members": int(hit["member_n"].iloc[0])}
    for venue in VENUES:
        hit = venue_counts[(venue_counts["sector"] == sector) & (venue_counts["venue"] == venue)] if len(venue_counts) else venue_counts
        if hit.empty:
            cells[venue] = {"flagged": 0, "members": 0}
        else:
            cells[venue] = {"flagged": int(hit["flagged_n"].iloc[0]), "members": int(hit["member_n"].iloc[0])}
    return cells


def history_status(row: pd.Series | None, complete: bool) -> str:
    """How a past quarter should be painted.

    Confirmed means the name was flagged and then finished in the worst 10%.
    Not a landmine means it was flagged and the finished quarter says otherwise.
    An unfinished quarter, a missing label, or an unflagged name stays blank.
    """
    if row is None or not complete or "flagged" not in row.index:
        return "blank"
    if not bool(row["flagged"]) or pd.isna(row["flagged"]):
        return "blank"
    if "y_bottom10" not in row.index or pd.isna(row["y_bottom10"]):
        return "blank"
    return "confirmed" if float(row["y_bottom10"]) >= 0.5 else "missed"


def _rows_by_ticker(scored: pd.DataFrame) -> dict[str, pd.Series]:
    """One row per ticker, keeping the strongest score."""
    if scored is None or scored.empty or "ticker" not in scored.columns:
        return {}
    scores = scored.copy()
    scores["key"] = scores["ticker"].map(canon)
    if {"score", "rank"} <= set(scores.columns):
        scores = scores.sort_values(["score", "rank"], ascending=[False, True], kind="mergesort")
    return {str(key): row for key, row in scores.drop_duplicates("key").set_index("key").iterrows()}


def _index_membership(constituents: pd.DataFrame) -> dict[str, list[str]]:
    if constituents is None or constituents.empty:
        return {}
    labels = constituents.copy()
    labels["ticker"] = labels["ticker"].map(canon)
    membership: dict[str, list[str]] = {}
    for ticker, group in labels.groupby("ticker", sort=False):
        membership[str(ticker)] = sorted({str(value) for value in group["index"] if pd.notna(value)})
    return membership


def _as_traded_prices(scored: pd.DataFrame) -> dict[str, float | None]:
    """Dollar price the model logs, one value per ticker.

    That price is the as-traded close on or before TimePoint A. The stored
    column is ``price_as_traded``. A panel that only kept ``log_price`` uses
    the exponential of that column, which is the same number.
    """
    if scored is None or scored.empty or "ticker" not in scored.columns:
        return {}
    work = scored.copy()
    work["key"] = work["ticker"].map(canon)
    if "price_as_traded" in work.columns:
        price = pd.to_numeric(work["price_as_traded"], errors="coerce")
    else:
        price = pd.Series(np.nan, index=work.index, dtype=float)
    if "log_price" in work.columns:
        logged = pd.to_numeric(work["log_price"], errors="coerce")
        price = price.where(price.notna(), np.exp(logged))
    work = work.assign(_price=price)
    if {"score", "rank"} <= set(work.columns):
        work = work.sort_values(["score", "rank"], ascending=[False, True], kind="mergesort")
    work = work.drop_duplicates("key", keep="first")
    prices: dict[str, float | None] = {}
    for key, value in zip(work["key"], work["_price"], strict=True):
        number = float(value)
        prices[str(key)] = number if np.isfinite(number) and number > 0 else None
    return prices


def flagged_roster(
    quarter: str,
    scored_by_quarter: dict[str, pd.DataFrame],
    complete: dict[str, bool],
    constituents: pd.DataFrame,
    sectors: pd.DataFrame,
    exchanges: pd.DataFrame | None = None,
) -> list[dict]:
    """Flagged names in `quarter`, worst rank first, with the four prior quarters.

    Rank is the rank in the full fresh universe. Filtering on the page does not
    renumber it. The predicted quarter is recorded, and it is not colored.
    ``price`` is the as-traded close the model used. ``venue`` is NYSE, Nasdaq,
    OTC, or Other.
    """
    current = scored_by_quarter.get(quarter, pd.DataFrame())
    universe = scored_with_sector(current, sectors)
    if universe.empty:
        return []
    venues = exchanges if exchanges is not None else pd.DataFrame(columns=["ticker", "exchange"])
    listed = _attach_exchange(universe, venues)
    prices = _as_traded_prices(current)
    flagged = listed[listed["flagged"].astype(bool)].sort_values(["rank", "ticker"], kind="mergesort")
    membership = _index_membership(constituents)
    priors = list(reversed(prior_quarter_labels(quarter, HISTORY_QUARTERS)))
    lookups = {label: _rows_by_ticker(scored_by_quarter.get(label, pd.DataFrame())) for label in priors}
    roster = []
    for record in flagged.itertuples(index=False):
        ticker = str(record.ticker)
        exchange = "" if pd.isna(record.exchange) else str(record.exchange)
        roster.append(
            {
                "ticker": ticker,
                "rank": int(record.rank),
                "score": float(record.score),
                "sector": str(record.sector),
                "indices": membership.get(ticker, []),
                "venue": venue_group(exchange),
                "price": prices.get(ticker),
                "predicted": {"quarter": quarter, "status": "predicted"},
                "history": [
                    {
                        "quarter": label,
                        "status": history_status(lookups[label].get(ticker), bool(complete.get(label, False))),
                    }
                    for label in priors
                ],
            }
        )
    return roster


def _names_for_lists(
    scored: pd.DataFrame, constituents: pd.DataFrame, sectors: pd.DataFrame
) -> pd.DataFrame:
    """Every fresh name, with an index label when it belongs to one.

    The sector list matches the Total column. A name in no index is still listed.
    """
    universe = scored_with_sector(scored, sectors)
    if universe.empty:
        return universe
    labels = constituents.copy()
    if labels.empty:
        universe = universe.copy()
        universe["index"] = pd.NA
        return universe
    labels["key"] = labels["ticker"].map(canon)
    labels = labels.drop_duplicates(["key", "index"])[["key", "index"]]
    return universe.merge(labels, left_on="ticker", right_on="key", how="left")


def build_payload(
    scored_by_quarter: dict[str, pd.DataFrame],
    complete: dict[str, bool],
    constituents: pd.DataFrame,
    sectors: pd.DataFrame,
    bars: pd.DataFrame,
    exchanges: pd.DataFrame | None = None,
    *,
    display_quarters: tuple[str, ...] = DISPLAY_QUARTERS,
    constituents_as_of: str = "",
    generated: str = "",
) -> dict:
    """JSON the page embeds. Quarters absent from `scored_by_quarter` are skipped."""
    display = [quarter for quarter in display_quarters if quarter in scored_by_quarter and len(scored_by_quarter[quarter])]
    venues = exchanges if exchanges is not None else pd.DataFrame(columns=["ticker", "exchange"])
    by_quarter = {}
    for quarter in display:
        full = scored_by_quarter[quarter]
        members = attach_membership(full, constituents, sectors)
        counts = sector_index_counts(members)
        listed_universe = _attach_exchange(scored_with_sector(full, sectors), venues)
        universe_counts = sector_universe_counts(full, sectors)
        venue_counts = sector_venue_counts(listed_universe)
        lists = sector_lists(_attach_exchange(_names_for_lists(full, constituents, sectors), venues))
        ordered = universe_counts.sort_values(["flagged_n", "sector"], ascending=[False, True])
        count_order = [str(sector) for sector in ordered["sector"]]
        universe = _attach_trailing(scored_with_sector(full, sectors), bars)
        trail_by_ticker = universe.set_index("ticker")["trailing"] if len(universe) else pd.Series(dtype=float)
        deduped = dedupe_members(members).copy()
        if len(deduped):
            deduped["trailing"] = deduped["ticker"].map(trail_by_ticker).to_numpy()
        else:
            deduped["trailing"] = pd.Series(dtype=float)
        trailing = _with_total(
            median_by_flag(deduped, "trailing", count_order),
            median_by_flag(universe, "trailing", count_order),
        )

        used: list[str] = []
        omitted: list[str] = []
        pools: list[pd.DataFrame] = []
        universe_pools: list[pd.DataFrame] = []
        for prior in prior_quarter_labels(quarter):
            prior_rows = scored_by_quarter.get(prior)
            if prior_rows is None or not complete.get(prior, False):
                omitted.append(prior)
                continue
            used.append(prior)
            pools.append(dedupe_members(attach_membership(prior_rows, constituents, sectors)))
            universe_pools.append(scored_with_sector(prior_rows, sectors))
        pooled = pd.concat(pools, ignore_index=True) if pools else deduped.iloc[0:0]
        universe_pooled = pd.concat(universe_pools, ignore_index=True) if universe_pools else universe.iloc[0:0]
        realized = _with_total(
            median_by_flag(pooled, "forward_return", count_order),
            median_by_flag(universe_pooled, "forward_return", count_order),
        )

        sector_rows = []
        for sector in count_order:
            block = lists.get(sector, {"flagged": [], "clear": []})
            cells = _counts_for(counts, sector, venue_counts)
            hit = universe_counts[universe_counts["sector"] == sector]
            if hit.empty:
                cells["Total"] = {"flagged": 0, "members": 0}
            else:
                cells["Total"] = {
                    "flagged": int(hit["flagged_n"].iloc[0]),
                    "members": int(hit["member_n"].iloc[0]),
                }
            sector_rows.append(
                {
                    "sector": sector,
                    "counts": cells,
                    "flagged": block["flagged"],
                    "clear": block["clear"],
                }
            )
        by_quarter[quarter] = {
            "universe_n": int(len(full)),
            "flagged_n": int(full["flagged"].astype(bool).sum()) if len(full) else 0,
            "sectors": sector_rows,
            "listings": listing_summary(listed_universe),
            "roster": flagged_roster(quarter, scored_by_quarter, complete, constituents, sectors, venues),
            "trailing": trailing,
            "realized": {"quarters": used, "omitted": omitted, "rows": realized},
        }
    q3_rows = scored_by_quarter.get(Q3_QUARTER, pd.DataFrame())
    return {
        "generated": generated,
        "constituents_as_of": constituents_as_of,
        "indices": list(INDICES),
        "venues": list(VENUES),
        "quarters": display,
        "by_quarter": by_quarter,
        "q3_performance": {
            "quarter": Q3_QUARTER,
            "horizon": Q3_HORIZON.isoformat(),
            "views": performance_by_index(q3_rows, constituents),
            "points": q3_return_points(q3_rows, constituents, sectors, venues),
        },
    }


def render_html(payload: dict) -> str:
    """One HTML document. The quarter tables are drawn by the embedded script."""
    blob = json.dumps(payload, allow_nan=False).replace("<", "\\u003c")
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Landmine report v3</title>
<style>
  body {{ font: 15px/1.45 Georgia, "Times New Roman", serif; color: #1c1917; background: #faf8f5; margin: 0; }}
  main {{ max-width: 1280px; margin: 0 auto; padding: 28px 22px 64px; }}
  h1 {{ font-size: 28px; line-height: 1.15; margin: 0 0 6px; }}
  h2 {{ font-size: 18px; margin: 28px 0 8px; }}
  h3 {{ font-size: 15px; margin: 16px 0 6px; }}
  p {{ margin: 8px 0; }}
  .kicker {{ letter-spacing: 0.08em; text-transform: uppercase; font: 12px/1.2 "Segoe UI", sans-serif; color: #78716c; }}
  label {{ font: 13px/1.2 "Segoe UI", sans-serif; color: #44403c; }}
  select {{ font: 14px/1.2 "Segoe UI", sans-serif; margin-left: 8px; padding: 4px 8px; }}
  table {{ width: 100%; border-collapse: collapse; font: 13px/1.35 "Segoe UI", sans-serif; margin: 10px 0 4px; }}
  th {{ text-align: left; font-weight: 600; color: #44403c; border-bottom: 2px solid #1c1917; padding: 4px 6px; }}
  th.group {{ text-align: center; border-bottom: 1px solid #d6d3d1; }}
  th.total, td.total {{ border-left: 2px solid #d6d3d1; }}
  td {{ border-bottom: 1px solid #e7e5e4; padding: 4px 6px; vertical-align: top; }}
  .wide {{ overflow-x: auto; }}
  .num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  tr.pick {{ cursor: pointer; }}
  tr.pick:hover, tr.on {{ background: #fde8e4; }}
  button.sector {{ background: none; border: 0; padding: 0; font: inherit; color: inherit; cursor: pointer; text-align: left; }}
  tr.on button.sector {{ font-weight: 600; }}
  .note {{ font: 13px/1.4 "Segoe UI", sans-serif; color: #44403c; }}
  .lists {{ max-width: 720px; }}
  .scroll {{ max-height: 320px; overflow: auto; border: 1px solid #e7e5e4; background: #fff; }}
  .roster-scroll {{ max-height: 440px; overflow: auto; border: 1px solid #e7e5e4; background: #fff; }}
  .filters {{ display: flex; gap: 18px; flex-wrap: wrap; align-items: center; margin: 8px 0; }}
  td.confirmed {{ background: #fecaca; color: #7f1d1d; font-weight: 600; }}
  td.missed {{ background: #fde68a; color: #713f12; font-weight: 600; }}
  td.predicted {{ background: #fff; color: #1c1917; }}
  button.analyze {{ font: 14px/1.2 "Segoe UI", sans-serif; background: #1c1917; color: #faf8f5; border: 0; padding: 8px 14px; cursor: pointer; }}
  button.analyze:disabled {{ opacity: 0.55; cursor: wait; }}
  button.analyze:focus-visible, select:focus-visible, button.sector:focus-visible {{ outline: 2px solid #9a3412; outline-offset: 2px; }}
  #analyze-result {{ background: #fff; border: 1px solid #e7e5e4; padding: 12px 14px; margin-top: 8px; }}
  .placeholder {{ background: #fff; border: 1px dashed #a8a29e; padding: 12px 14px; }}
  .switches {{ display: flex; gap: 8px; flex-wrap: wrap; margin: 10px 0; }}
  button.index, button.pill {{ font: 13px/1.2 "Segoe UI", sans-serif; background: #fff; border: 1px solid #d6d3d1; padding: 6px 10px; cursor: pointer; }}
  button.index.on, button.pill.on {{ background: #1c1917; color: #faf8f5; border-color: #1c1917; }}
  button.pill {{ border-radius: 999px; padding: 4px 12px; }}
  .pill-row {{ display: flex; align-items: center; gap: 10px; flex-wrap: wrap; margin: 8px 0 4px; }}
  .pill-row .switches {{ margin: 0; }}
  .curve-layout {{ display: grid; grid-template-columns: minmax(0, 1fr) 380px; gap: 16px; align-items: start; }}
  .curve-panel {{ background: #fff; border: 1px solid #e7e5e4; padding: 12px 14px 8px; }}
  .band-scroll {{ max-height: 280px; overflow: auto; border: 1px solid #e7e5e4; background: #fff; }}
  .legend {{ display: flex; gap: 16px; align-items: center; flex-wrap: wrap; font: 12px/1.2 "Segoe UI", sans-serif; color: #44403c; margin-bottom: 8px; }}
  .swatch {{ width: 18px; height: 3px; display: inline-block; margin-right: 6px; vertical-align: middle; }}
  .swatch.flagged {{ background: #9a3412; height: 10px; width: 10px; }}
  .swatch.clear {{ background: #57534e; }}
  #curve {{ width: 100%; height: auto; display: block; }}
  @media (max-width: 900px) {{
    .curve-layout {{ grid-template-columns: 1fr; }}
  }}
</style>
</head>
<body>
<main>
<p class="kicker">Landmine report · flagged names · placeholder on the avoid-list</p>
<h1>Flagged names</h1>
<p>A higher score is a larger chance of finishing in the worst 10% of the quarter. A name is flagged when it is in the highest 10% of every fresh score that quarter. Rank 1 is the weakest name. The list below is every flagged name. The sector and index filters hide rows without renumbering that rank. NYSE and OTC in the index list keep names listed on that exchange. Last price is the as-traded close on or before TimePoint A, the last price the model uses. TimePoint A is the later of the quarter start and the filing date. Click a name for the four quarters before the one you picked. Red means the flag was confirmed: the name finished in the worst 10%. Yellow means it was flagged and the finished quarter was not a landmine. A blank cell was not flagged, or the result is not known yet. The predicted quarter stays black on white.</p>
<p><label for="quarter">Prediction quarter</label><select id="quarter"></select></p>
<p id="universe" class="note"></p>
<p id="listings" class="note"></p>
<div class="filters">
  <label for="sector-filter">Sector</label><select id="sector-filter"></select>
  <label for="index-filter">Index</label><select id="index-filter"></select>
</div>
<div class="roster-scroll">
<table>
  <thead><tr><th class="num">Rank</th><th>Ticker</th><th>Sector</th><th>Indices</th><th class="num">Last price</th><th class="num">Score</th></tr></thead>
  <tbody id="roster"></tbody>
</table>
</div>
<div id="stock" hidden>
  <h2 id="stock-title"></h2>
  <div class="wide">
  <table>
    <thead><tr id="timeline-head"></tr></thead>
    <tbody><tr id="timeline-body"></tr></tbody>
  </table>
  </div>
  <p><button id="analyze" class="analyze" type="button">Analyze</button></p>
  <p id="analyze-status" class="note"></p>
  <div id="analyze-result" hidden></div>
</div>

<h2>Flagged counts</h2>
<p class="note">Each cell is flagged names over scored names. The index columns are the S&amp;P 500, Nasdaq-100, and Dow 30. The next columns are the SEC exchange: NYSE, Nasdaq, OTC, and Other. Nasdaq there is the exchange, not the Nasdaq-100. Other is CBOE, the Texas exchange, and names missing from the SEC list. Click a sector to list the flagged names. The exchange pills above the list keep any mix of venues. That choice does not change the chart below.</p>
<table>
  <thead><tr><th>Sector</th><th class="num">S&amp;P 500</th><th class="num">Nasdaq-100</th><th class="num">Dow 30</th><th class="num">NYSE</th><th class="num">Nasdaq</th><th class="num">OTC</th><th class="num">Other</th><th class="num">Total</th></tr></thead>
  <tbody id="counts"></tbody>
</table>
<div id="lists" hidden>
  <h3 id="list-title"></h3>
  <div class="pill-row">
    <span class="note">Exchange</span>
    <div class="switches" id="exchange-pills"></div>
  </div>
  <div class="lists">
    <p class="note">Flagged</p>
    <div class="scroll"><table><thead><tr><th>Rank</th><th>Ticker</th></tr></thead><tbody id="flagged"></tbody></table></div>
  </div>
</div>

<h2>How Q3 2026 flags did</h2>
<p>Returns run from TimePoint A to 30 September 2026. The bins are predicted rank, 20 names wide, and 1–20 is the worst model score. The line adds, from rank 1 outward, the share of names in the worst 10% that were flagged. A model that flagged every one of them would end at 100%. Under each bin, the multiple is that bin’s hit rate divided by the share of names in this view that finished in the worst 10%. The buttons keep one index or one exchange. A sector chosen above does not change this chart. Click a bin to list the flagged names in it that finished in the worst 10%. The list stays when the cursor moves away. Click another bin to change it. The worst-10% cut matches the flag rule, and a name sitting exactly on the boundary stays off.</p>
<div class="switches" id="index-switches"></div>
<p id="q3-summary" class="note"></p>
<div class="curve-layout">
  <div class="curve-panel">
    <div class="legend">
      <span><span class="swatch clear"></span>Worst 10% captured</span>
      <span><span class="swatch flagged"></span>× base rate</span>
    </div>
    <svg id="curve" viewBox="0 0 840 320" role="img" aria-label="Flagged names by predicted rank, and the share of the worst 10% they capture"></svg>
    <p id="curve-note" class="note"></p>
  </div>
  <aside>
    <p id="band-title" class="note">Click a bin. Flagged names in it that finished in the worst 10% of returns stay listed here.</p>
    <div class="band-scroll"><table>
      <thead><tr>
        <th>Ticker</th>
        <th class="num" title="1 is the highest model score">Predicted rank</th>
        <th>Indices</th>
        <th class="num">Return</th>
        <th class="num" title="1 is the worst return in this view">Return rank</th>
      </tr></thead>
      <tbody id="band-rows"></tbody>
    </table></div>
    <p class="note">The hit rate is the flagged names in the selected rank bin that finished in the worst 10% of returns, divided by the flagged names in that bin with a return. A name in the bin with no return is left out of both counts. The worst 10% is ranked inside the current view, and a name sitting on the boundary stays out.</p>
  </aside>
</div>

<h2>Where the flags suggest caution</h2>
<div class="placeholder">
<p>This avoid-list is not written yet. No headline is fetched, and nothing below is a recommendation.</p>
<p>When it is written, it should weigh sectors where three readings agree: a high flagged count, a weaker trailing median for the flagged names, and a weaker realized median in the prior quarters. Headlines and filings would then support or challenge that reading. A sector that flags often and has not been the weaker group is a disagreement, and the note should say so.</p>
<p>Two cheap sources cover that check. Recheck the prices before wiring either one.</p>
<ul>
<li><strong>Finnhub company news, free tier.</strong> About 60 calls a minute, and the free plan does not require a card. A quarterly pass is a few dozen flagged tickers, one request each, which the free tier covers.</li>
<li><strong>Tavily search</strong> is what Analyze already runs for the open name, followed by a short OpenAI note. A quarterly memo over many names is still a handful of searches.</li>
</ul>
<p>Polygon and Benzinga are real news feeds and cost more than this check needs, so they are not the default. Alpha Vantage's news route is a poor fit: the free daily cap is too small for the flagged list.</p>
</div>

<p class="note" id="footer"></p>
</main>
<script id="payload" type="application/json">{blob}</script>
<script>
const DATA = JSON.parse(document.getElementById("payload").textContent);
const INDICES = DATA.indices;
const VENUES = DATA.venues || [];
const ROSTER_LISTINGS = ["NYSE", "OTC"];

function pct(value) {{
  if (value === null || value === undefined || Number.isNaN(value)) return "—";
  return (value * 100).toFixed(1) + "%";
}}

function money(value) {{
  if (value === null || value === undefined || Number.isNaN(value)) return "—";
  const digits = value >= 1 ? 2 : 4;
  return "$" + Number(value).toFixed(digits);
}}

function cell(text, className) {{
  const node = document.createElement("td");
  if (className) node.className = className;
  node.textContent = text;
  return node;
}}

const listExchanges = new Set(VENUES);
let listSource = null;

function venueOf(row) {{
  const name = row.exchange || "";
  if (name === "NYSE" || name === "Nasdaq" || name === "OTC") return name;
  return "Other";
}}

function fillNames(body, rows) {{
  body.replaceChildren();
  const shown = rows.filter((row) => listExchanges.has(venueOf(row)));
  if (!shown.length) {{
    const tr = document.createElement("tr");
    const td = cell("None", "");
    td.colSpan = 2;
    tr.appendChild(td);
    body.appendChild(tr);
    return;
  }}
  for (const row of shown) {{
    const tr = document.createElement("tr");
    tr.appendChild(cell(String(row.rank), "num"));
    tr.appendChild(cell(row.ticker, ""));
    body.appendChild(tr);
  }}
}}

function paintLists() {{
  if (!listSource) return;
  fillNames(document.getElementById("flagged"), listSource.flagged);
}}

function appendReturns(tr, flaggedMedian, clearMedian, flaggedN, clearN, markTotal) {{
  const gap = (flaggedMedian === null || clearMedian === null) ? null : flaggedMedian - clearMedian;
  tr.appendChild(cell(pct(flaggedMedian), markTotal ? "num total" : "num"));
  tr.appendChild(cell(pct(clearMedian), "num"));
  tr.appendChild(cell(pct(gap), "num"));
  tr.appendChild(cell(flaggedN + " / " + clearN, "num"));
}}

function fillReturns(body, rows) {{
  body.replaceChildren();
  for (const row of rows) {{
    const tr = document.createElement("tr");
    tr.appendChild(cell(row.sector, ""));
    appendReturns(tr, row.flagged_median, row.clear_median, row.flagged_n, row.clear_n, false);
    appendReturns(tr, row.total_flagged_median, row.total_clear_median, row.total_flagged_n, row.total_clear_n, true);
    body.appendChild(tr);
  }}
}}

let rosterSector = "All";
let rosterIndex = "All";

function timelineLabel(status) {{
  if (status === "confirmed") return "Confirmed";
  if (status === "missed") return "Not a landmine";
  if (status === "predicted") return "Flagged";
  return "";
}}

function renderRoster(quarter) {{
  const rows = (DATA.by_quarter[quarter].roster || []).slice();
  const sectorSelect = document.getElementById("sector-filter");
  const sectors = Array.from(new Set(rows.map((row) => row.sector))).sort();
  const previous = rosterSector;
  sectorSelect.replaceChildren();
  for (const name of ["All"].concat(sectors)) {{
    const option = document.createElement("option");
    option.value = name;
    option.textContent = name;
    sectorSelect.appendChild(option);
  }}
  if (sectors.indexOf(previous) === -1) rosterSector = "All";
  sectorSelect.value = rosterSector;
  const shown = rows.filter((row) => {{
    if (rosterSector !== "All" && row.sector !== rosterSector) return false;
    if (ROSTER_LISTINGS.indexOf(rosterIndex) !== -1) return row.venue === rosterIndex;
    if (rosterIndex !== "All" && row.indices.indexOf(rosterIndex) === -1) return false;
    return true;
  }});
  const body = document.getElementById("roster");
  body.replaceChildren();
  if (!shown.length) {{
    const tr = document.createElement("tr");
    const td = cell("No flagged names for this filter.", "");
    td.colSpan = 6;
    tr.appendChild(td);
    body.appendChild(tr);
    return;
  }}
  for (const row of shown) {{
    const tr = document.createElement("tr");
    tr.className = "pick";
    tr.appendChild(cell(String(row.rank), "num"));
    const button = document.createElement("button");
    button.type = "button";
    button.className = "sector";
    button.textContent = row.ticker;
    button.addEventListener("click", () => openStock(quarter, row.ticker));
    const tickerCell = document.createElement("td");
    tickerCell.appendChild(button);
    tr.appendChild(tickerCell);
    tr.appendChild(cell(row.sector, ""));
    tr.appendChild(cell(row.indices.length ? row.indices.join(", ") : "—", ""));
    tr.appendChild(cell(money(row.price), "num"));
    tr.appendChild(cell(row.score.toFixed(3), "num"));
    body.appendChild(tr);
  }}
}}

function openStock(quarter, ticker) {{
  const row = (DATA.by_quarter[quarter].roster || []).find((item) => item.ticker === ticker);
  if (!row) return;
  document.getElementById("stock").hidden = false;
  document.getElementById("stock-title").textContent = row.ticker + " · rank " + row.rank;
  const head = document.getElementById("timeline-head");
  const line = document.getElementById("timeline-body");
  head.replaceChildren();
  line.replaceChildren();
  for (const item of row.history) {{
    const th = document.createElement("th");
    th.textContent = item.quarter;
    head.appendChild(th);
    const td = cell(timelineLabel(item.status), item.status === "blank" ? "" : item.status);
    line.appendChild(td);
  }}
  const predictedHead = document.createElement("th");
  predictedHead.textContent = "Predicted Quarter";
  head.appendChild(predictedHead);
  const predicted = cell(row.predicted.quarter + " · Flagged", "predicted");
  line.appendChild(predicted);
  const status = document.getElementById("analyze-status");
  const result = document.getElementById("analyze-result");
  status.textContent = "";
  result.hidden = true;
  result.replaceChildren();
  const button = document.getElementById("analyze");
  button.disabled = false;
  button.onclick = () => runAnalyze(row.ticker, quarter);
}}

function addSource(list, source) {{
  const item = document.createElement("li");
  const url = source.url || "";
  if (url.indexOf("https://") === 0 || url.indexOf("http://") === 0) {{
    const link = document.createElement("a");
    link.href = url;
    link.rel = "noopener noreferrer";
    link.target = "_blank";
    link.textContent = source.title || url;
    item.appendChild(link);
  }} else {{
    item.textContent = source.title || "";
  }}
  list.appendChild(item);
}}

function runAnalyze(ticker, quarter) {{
  const button = document.getElementById("analyze");
  const status = document.getElementById("analyze-status");
  const result = document.getElementById("analyze-result");
  button.disabled = true;
  status.textContent = "Searching, then writing the note.";
  result.hidden = true;
  result.replaceChildren();
  fetch("/analyze", {{
    method: "POST",
    headers: {{ "Content-Type": "application/json" }},
    body: JSON.stringify({{ ticker: ticker, quarter: quarter }}),
  }}).then((response) => response.json().then((payload) => ({{ ok: response.ok, payload: payload }})))
    .then((packed) => {{
      button.disabled = false;
      if (!packed.ok) {{
        status.textContent = packed.payload.error || "Analyze did not finish.";
        return;
      }}
      status.textContent = "";
      result.hidden = false;
      const note = document.createElement("p");
      note.textContent = packed.payload.conclusion || "";
      result.appendChild(note);
      const sources = packed.payload.sources || [];
      if (sources.length) {{
        const list = document.createElement("ul");
        sources.forEach((source) => addSource(list, source));
        result.appendChild(list);
      }}
    }})
    .catch(() => {{
      button.disabled = false;
      status.textContent = "Analyze runs from the local report server. Start it with: uv run python -m research.landmine_report_v3 --serve";
    }});
}}

function render(quarter) {{
  const block = DATA.by_quarter[quarter];
  document.getElementById("universe").textContent =
    block.flagged_n + " of " + block.universe_n +
    " fresh names are in the worst tenth. Rank 1 is the weakest. The list is every flagged name.";
  const listings = document.getElementById("listings");
  listings.textContent = block.listings && block.listings.length
    ? "SEC exchange of these fresh names: " + block.listings.map((item) => item.venue + " " + item.n).join(", ") + "."
    : "";
  const counts = document.getElementById("counts");
  counts.replaceChildren();
  block.sectors.forEach((sector, index) => {{
    const tr = document.createElement("tr");
    tr.className = "pick";
    const button = document.createElement("button");
    button.type = "button";
    button.className = "sector";
    button.textContent = sector.sector;
    button.addEventListener("click", () => openSector(quarter, index));
    const label = document.createElement("td");
    label.appendChild(button);
    tr.appendChild(label);
    for (const name of INDICES.concat(VENUES).concat(["Total"])) {{
      const item = sector.counts[name];
      tr.appendChild(cell(item.flagged + " / " + item.members, "num"));
    }}
    counts.appendChild(tr);
  }});
  document.getElementById("lists").hidden = true;
  document.getElementById("stock").hidden = true;
  renderRoster(quarter);
}}

let curveIndex = "All";
let curveRows = [];
let curveReturnRank = new Map();

function rowsInView() {{
  return DATA.q3_performance.points.filter((row) => {{
    if (curveIndex === "All") return true;
    if (row.indices.indexOf(curveIndex) !== -1) return true;
    return row.venue === curveIndex;
  }});
}}

function returnRanks(rows) {{
  const sorted = rows.slice().sort((a, b) => a.return - b.return || String(a.ticker).localeCompare(String(b.ticker)));
  const map = new Map();
  sorted.forEach((row, index) => map.set(row.ticker, index + 1));
  return map;
}}

const RANK_BIN = 20;
let rankBins = [];

function binOf(rank) {{
  return Math.floor((Number(rank) - 1) / RANK_BIN);
}}

function binSpan(index) {{
  const lo = index * RANK_BIN + 1;
  return lo + "–" + (lo + RANK_BIN - 1);
}}

function buildRankBins(rows) {{
  const total = rows.length;
  const flagged = rows.filter((row) => row.flagged);
  const worstN = rows.filter((row) => inWorstTenth(curveReturnRank.get(row.ticker), total)).length;
  const maxRank = flagged.reduce((max, row) => Math.max(max, Number(row.rank) || 0), 0);
  const nBins = maxRank > 0 ? binOf(maxRank) + 1 : 0;
  const bins = [];
  let captured = 0;
  for (let index = 0; index < nBins; index += 1) {{
    const members = flagged.filter((row) => binOf(row.rank) === index);
    const hits = members.filter((row) => inWorstTenth(curveReturnRank.get(row.ticker), total));
    captured += hits.length;
    const precision = members.length ? hits.length / members.length : null;
    const base = total ? worstN / total : 0;
    bins.push({{
      index: index,
      label: binSpan(index),
      members: members,
      hits: hits,
      precision: precision,
      multiple: precision === null || !base ? null : precision / base,
      captured: captured,
      cumulative: worstN ? captured / worstN : 0,
    }});
  }}
  return {{ bins: bins, worstN: worstN, flaggedN: flagged.length, hitsN: captured }};
}}

function formatMultiple(value) {{
  if (value === null || Number.isNaN(value)) return "—";
  return (Math.round(value * 10) / 10).toFixed(1) + "×";
}}

function refreshCurve() {{
  document.querySelectorAll("#index-switches button.index").forEach((button) => {{
    button.classList.toggle("on", button.dataset.view === curveIndex);
  }});
  curveRows = rowsInView();
  curveReturnRank = returnRanks(curveRows);
  const built = buildRankBins(curveRows);
  rankBins = built.bins;
  const scope = curveIndex;
  const summary = document.getElementById("q3-summary");
  if (!built.flaggedN || !built.worstN) {{
    summary.textContent = scope + ": no flagged names with a return in this view.";
  }} else {{
    summary.textContent = scope + ": " + built.hitsN + " of " + built.worstN +
      " names in the worst 10% were flagged. " + built.hitsN + " of " + built.flaggedN +
      " flagged names finished there.";
  }}
  drawRankChart(built);
}}

const CURVE_NS = "http://www.w3.org/2000/svg";
const CURVE_W = 840;
const CURVE_H = 360;
const CURVE_PAD = {{ left: 72, right: 24, top: 16, bottom: 108 }};

function svgEl(name, attrs) {{
  const node = document.createElementNS(CURVE_NS, name);
  for (const key of Object.keys(attrs)) node.setAttribute(key, attrs[key]);
  return node;
}}

function drawRankChart(built) {{
  const svg = document.getElementById("curve");
  const note = document.getElementById("curve-note");
  svg.setAttribute("viewBox", "0 0 " + CURVE_W + " " + CURVE_H);
  svg.replaceChildren();
  const bins = built.bins;
  const plotW = CURVE_W - CURVE_PAD.left - CURVE_PAD.right;
  const plotH = CURVE_H - CURVE_PAD.top - CURVE_PAD.bottom;
  const yLine = (share) => CURVE_PAD.top + (1 - share) * plotH;
  const slot = bins.length ? plotW / bins.length : plotW;
  const center = (index) => CURVE_PAD.left + (index + 0.5) * slot;
  const resting = bins.length
    ? "The line adds bins from rank 1 outward. It is the share of the worst 10% that were flagged."
    : "No flagged names in this view.";
  note.textContent = resting;
  if (!bins.length) {{
    clearBand();
    return;
  }}
  function axisCaption(text, x, y, rotation, color) {{
    const node = svgEl("text", {{
      x: x, y: y, fill: color, "text-anchor": "middle",
      "font-family": "Segoe UI, sans-serif", "font-size": 11,
    }});
    node.setAttribute("transform", "rotate(" + rotation + " " + x + " " + y + ")");
    node.textContent = text;
    svg.appendChild(node);
  }}
  function axisLabel(value, x, y, anchor, color) {{
    svg.appendChild(svgEl("text", {{
      x: x, y: y, "text-anchor": anchor, "dominant-baseline": "middle",
      fill: color, "font-family": "Segoe UI, sans-serif", "font-size": 11,
    }})).textContent = value;
  }}
  for (const tick of [0, 0.25, 0.5, 0.75, 1]) {{
    const y = yLine(tick);
    svg.appendChild(svgEl("line", {{
      x1: CURVE_PAD.left, x2: CURVE_PAD.left + plotW, y1: y, y2: y,
      stroke: tick === 0 ? "#a8a29e" : "#e7e5e4", "stroke-width": 1,
    }}));
    axisLabel(Math.round(tick * 100) + "%", CURVE_PAD.left - 8, y, "end", "#57534e");
  }}
  axisCaption("Worst 10% captured", 16, CURVE_PAD.top + plotH / 2, -90, "#57534e");
  svg.appendChild(svgEl("text", {{
    x: CURVE_PAD.left + plotW / 2, y: CURVE_H - 10, "text-anchor": "middle",
    fill: "#57534e", "font-family": "Segoe UI, sans-serif", "font-size": 12,
  }})).textContent = "Predicted rank";
  let path = "";
  bins.forEach((bin, index) => {{
    path += (index ? " L " : "M ") + center(index).toFixed(1) + " " + yLine(bin.cumulative).toFixed(1);
  }});
  if (path) svg.appendChild(svgEl("path", {{ d: path, fill: "none", stroke: "#57534e", "stroke-width": 2.5 }}));
  bins.forEach((bin, index) => {{
    svg.appendChild(svgEl("circle", {{
      cx: center(index), cy: yLine(bin.cumulative), r: 3.5, fill: "#57534e",
    }}));
    svg.appendChild(svgEl("text", {{
      x: center(index), y: CURVE_PAD.top + plotH + 14,
      "text-anchor": "middle", "dominant-baseline": "middle",
      fill: "#9a3412", "font-family": "Segoe UI, sans-serif", "font-size": 10,
    }})).textContent = formatMultiple(bin.multiple);
    const label = svgEl("text", {{
      fill: "#57534e", "font-family": "Segoe UI, sans-serif", "font-size": 10, "text-anchor": "end",
    }});
    label.setAttribute("transform", "translate(" + center(index).toFixed(1) + " " + (CURVE_PAD.top + plotH + 30) + ") rotate(-55)");
    label.textContent = bin.label;
    svg.appendChild(label);
  }});
  const highlight = svgEl("rect", {{
    x: CURVE_PAD.left, y: CURVE_PAD.top, width: 0, height: plotH,
    fill: "#9a3412", opacity: "0.12",
  }});
  svg.insertBefore(highlight, svg.firstChild);
  clearBand();
  let active = null;
  let pinned = false;
  function indexAt(event) {{
    const bounds = svg.getBoundingClientRect();
    const vx = (event.clientX - bounds.left) / bounds.width * CURVE_W;
    const index = Math.floor((vx - CURVE_PAD.left) / slot);
    if (index < 0 || index >= bins.length) return null;
    return index;
  }}
  function paint(index) {{
    highlight.setAttribute("x", CURVE_PAD.left + index * slot);
    highlight.setAttribute("width", slot);
    const bin = bins[index];
    const hitRate = bin.precision === null
      ? "no flagged names"
      : bin.hits.length + " of " + bin.members.length + " flags in this bin finished in the worst 10%";
    const lift = bin.multiple === null ? "" : " (" + formatMultiple(bin.multiple) + " the base rate)";
    note.textContent = "Ranks " + bin.label + ": " + hitRate + lift + ". The line is at " + pct(bin.cumulative) + " (" + bin.captured + " of " + built.worstN + ").";
    showBin(index);
  }}
  const hit = svgEl("rect", {{
    x: CURVE_PAD.left, y: CURVE_PAD.top, width: plotW, height: plotH, fill: "transparent",
    style: "cursor: pointer",
  }});
  hit.addEventListener("mousemove", (event) => {{
    if (pinned) return;
    const index = indexAt(event);
    if (index === null || index === active) return;
    active = index;
    paint(index);
  }});
  hit.addEventListener("click", (event) => {{
    const index = indexAt(event);
    if (index === null) return;
    pinned = true;
    active = index;
    paint(index);
  }});
  hit.addEventListener("mouseleave", () => {{
    if (!pinned) note.textContent = resting;
  }});
  svg.appendChild(hit);
}}

function inWorstTenth(rank, total) {{
  if (!rank || !total) return false;
  return (total - rank + 1) / total > 0.9;
}}

function clearBand() {{
  document.getElementById("band-title").textContent =
    "Click a bin. Flagged names in it that finished in the worst 10% of returns stay listed here.";
  document.getElementById("band-rows").replaceChildren();
}}

function showBin(index) {{
  const bin = rankBins[index];
  const names = (bin ? bin.hits : []).slice();
  names.sort((a, b) => a.return - b.return || String(a.ticker).localeCompare(String(b.ticker)));
  const hitRate = bin && bin.precision !== null
    ? ". Hit rate " + pct(bin.precision) + " (" + bin.hits.length + " of " + bin.members.length + ")"
    : "";
  const lift = bin && bin.multiple !== null ? ", " + formatMultiple(bin.multiple) + " the base rate" : "";
  document.getElementById("band-title").textContent =
    "Correct flags, ranks " + (bin ? bin.label : "") + " (" + names.length + ")" + hitRate + lift;
  const body = document.getElementById("band-rows");
  body.replaceChildren();
  if (!names.length) {{
    const tr = document.createElement("tr");
    const td = cell("None in this bin finished in the worst 10%", "");
    td.colSpan = 5;
    tr.appendChild(td);
    body.appendChild(tr);
    return;
  }}
  for (const row of names) {{
    const tr = document.createElement("tr");
    tr.appendChild(cell(row.ticker, ""));
    tr.appendChild(cell(String(row.rank), "num"));
    tr.appendChild(cell((row.indices || []).join(", "), ""));
    tr.appendChild(cell(pct(row.return), "num"));
    tr.appendChild(cell(String(curveReturnRank.get(row.ticker) || "—"), "num"));
    body.appendChild(tr);
  }}
}}

function showPerformance(name) {{
  curveIndex = name;
  refreshCurve();
}}

function openSector(quarter, index) {{
  const sector = DATA.by_quarter[quarter].sectors[index];
  document.querySelectorAll("#counts tr").forEach((row) => row.classList.remove("on"));
  const selected = document.querySelectorAll("#counts tr")[index];
  if (selected) selected.classList.add("on");
  document.getElementById("lists").hidden = false;
  document.getElementById("list-title").textContent = sector.sector;
  listSource = sector;
  paintLists();
}}

const select = document.getElementById("quarter");
for (const quarter of DATA.quarters) {{
  const option = document.createElement("option");
  option.value = quarter;
  option.textContent = quarter;
  select.appendChild(option);
}}
select.addEventListener("change", () => render(select.value));
document.getElementById("sector-filter").addEventListener("change", (event) => {{
  rosterSector = event.target.value;
  renderRoster(select.value);
}});
const indexFilter = document.getElementById("index-filter");
for (const name of ["All"].concat(INDICES).concat(ROSTER_LISTINGS)) {{
  const option = document.createElement("option");
  option.value = name;
  option.textContent = name;
  indexFilter.appendChild(option);
}}
indexFilter.addEventListener("change", (event) => {{
  rosterIndex = event.target.value;
  renderRoster(select.value);
}});
if (DATA.quarters.length) {{
  select.value = DATA.quarters[DATA.quarters.length - 1];
  render(select.value);
}}
const exchangePills = document.getElementById("exchange-pills");
for (const name of VENUES) {{
  const button = document.createElement("button");
  button.type = "button";
  button.className = "pill on";
  button.textContent = name;
  button.setAttribute("aria-pressed", "true");
  button.addEventListener("click", () => {{
    if (listExchanges.has(name)) listExchanges.delete(name);
    else listExchanges.add(name);
    const on = listExchanges.has(name);
    button.classList.toggle("on", on);
    button.setAttribute("aria-pressed", on ? "true" : "false");
    paintLists();
  }});
  exchangePills.appendChild(button);
}}
const switches = document.getElementById("index-switches");
for (const name of ["All"].concat(INDICES).concat(VENUES)) {{
  const button = document.createElement("button");
  button.type = "button";
  button.className = "index";
  button.dataset.view = name;
  button.textContent = name;
  button.addEventListener("click", () => showPerformance(name));
  switches.appendChild(button);
}}
showPerformance("All");
const asOf = DATA.constituents_as_of || "unknown";
document.getElementById("footer").textContent =
  "Generated " + (DATA.generated || "unknown") +
  ". Constituent snapshots " + asOf +
  ", from the public Wikipedia lists of the S&P 500, Nasdaq-100, and Dow. " +
  "Sectors are the Yahoo labels in the signalforge3 cache; a missing label is Unknown. " +
  "Scores are the saved champion, models/champion/model.joblib, on fresh names only. The page does not refit.";
</script>
</body>
</html>
"""


def load_constituents(directory: Path) -> pd.DataFrame:
    """Read the three snapshots. Columns are `ticker` and `index`."""
    frames = []
    for key, (label, _url, _expected) in SOURCES.items():
        path = directory / f"{key}.csv"
        frame = pd.read_csv(path)
        frame["ticker"] = frame["ticker"].map(canon)
        frame["index"] = label
        frames.append(frame[["ticker", "index"]])
    return pd.concat(frames, ignore_index=True)


def load_exchanges(path: Path) -> pd.DataFrame:
    """SEC ticker-to-exchange list kept under research/constituents. A missing file leaves every name blank."""
    if not path.is_file():
        return pd.DataFrame(columns=["ticker", "exchange"])
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    frame["ticker"] = frame["ticker"].map(canon)
    frame["exchange"] = frame["exchange"].fillna("").astype(str).str.strip()
    return frame.drop_duplicates("ticker")[["ticker", "exchange"]]


def load_sectors(path: Path) -> pd.DataFrame:
    """Yahoo sector cache. A missing file yields an empty map, and every name becomes Unknown."""
    if not path.is_file():
        return pd.DataFrame(columns=["ticker", "sector"])
    frame = pd.read_csv(path)
    frame["ticker"] = frame["ticker"].map(canon)
    frame["sector"] = frame["sector"].fillna("").astype(str).str.strip()
    frame.loc[frame["sector"] == "", "sector"] = pd.NA
    return frame.dropna(subset=["ticker"]).drop_duplicates("ticker")[["ticker", "sector"]]


def constituents_as_of(directory: Path) -> str:
    path = directory / "as_of.json"
    if not path.is_file():
        return ""
    return str(json.loads(path.read_text(encoding="utf-8")).get("fetched_on", ""))


def refresh_constituents(directory: Path, fetched_on: date | None = None) -> None:
    """Replace the snapshots from Wikipedia. The report itself does not call this."""
    directory.mkdir(parents=True, exist_ok=True)
    fetched = fetched_on or date.today()
    for key, (label, url, expected) in SOURCES.items():
        tickers = _wikipedia_tickers(url, expected)
        pd.DataFrame({"ticker": tickers}).to_csv(directory / f"{key}.csv", index=False)
        print(f"{label}: {len(tickers)} tickers")
    payload = {
        "fetched_on": fetched.isoformat(),
        "sources": {key: url for key, (_label, url, _expected) in SOURCES.items()},
    }
    (directory / "as_of.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _fetch_bytes(url: str) -> bytes:
    """Download with curl. The report does not call this; only a snapshot refresh does."""
    curl = shutil.which("curl") or shutil.which("curl.exe")
    if curl is None:
        raise RuntimeError("curl is required to refresh the constituent snapshots.")
    result = subprocess.run(
        [curl, "-fsSL", "-A", "signal4orge-research/1.0", url],
        check=True,
        capture_output=True,
    )
    return result.stdout


def _wikipedia_tickers(url: str, expected: int) -> list[str]:
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(_fetch_bytes(url), "html.parser")
    best: list[str] | None = None
    for table in soup.select("table.wikitable"):
        header = table.find("tr")
        if header is None:
            continue
        labels = [cell.get_text(" ", strip=True).lower() for cell in header.find_all(["th", "td"])]
        key = next((labels.index(name) for name in ("symbol", "ticker") if name in labels), None)
        if key is None:
            continue
        values: list[str] = []
        for row in table.find_all("tr")[1:]:
            cells = row.find_all("td")
            if len(cells) <= key:
                continue
            text = canon(cells[key].get_text(" ", strip=True))
            if text and text[0].isalpha() and all(ch.isalnum() or ch == "-" for ch in text):
                values.append(text)
        values = list(dict.fromkeys(values))
        if best is None or abs(len(values) - expected) < abs(len(best) - expected):
            best = values
    got = 0 if best is None else len(best)
    if best is None or abs(got - expected) > max(8, int(expected * 0.2)):
        raise RuntimeError(f"{url} did not yield about {expected} tickers (got {got}).")
    return best


def score_quarter(fresh: pd.DataFrame, model, iso, features: tuple[str, ...], quarter: str) -> pd.DataFrame:
    """Score one quarter's fresh rows and flag the worst tenth of that set."""
    from research.landmine.tree_spec import ModelSpec, predict

    rows = fresh.loc[fresh["now_q"] == quarter_id(quarter)].copy()
    if rows.empty:
        return rows
    spec = ModelSpec(name="B4", features=features)
    rows["score"] = predict(model, iso, spec, rows)
    rows["flagged"] = flag_worst_tenth(rows["score"]).to_numpy()
    rows["ticker"] = rows["ticker"].where(rows["ticker"].notna(), rows["cik"]).astype(str)
    ordered = rows.sort_values(["score", "ticker"], ascending=[False, True], kind="mergesort")
    ordered["rank"] = np.arange(1, len(ordered) + 1)
    if "forward_return" not in ordered.columns:
        ordered["forward_return"] = np.nan
    return ordered


def score_nowcast_file(
    path: Path,
    model,
    iso,
    features: tuple[str, ...],
    quarter: str,
) -> pd.DataFrame:
    """Score fresh rows in one quarterly feature panel. A missing file scores nobody."""
    if not path.is_file():
        return pd.DataFrame()
    frame = pd.read_parquet(path)
    if "fresh_at_a" in frame.columns:
        frame = frame.loc[frame["fresh_at_a"].fillna(False)].copy()
    if frame.empty or "now_q" not in frame.columns:
        return pd.DataFrame()
    return score_quarter(frame, model, iso, features, quarter)


def _bar_source_sql(paths: list[tuple[int, Path]]) -> str:
    parts = []
    for priority, path in paths:
        quoted = path.as_posix().replace("'", "''")
        parts.append(
            "select ticker, cast(trading_date as timestamp) as trading_date, "
            f"cast(close as double) as close, {priority} as src "
            f"from read_parquet('{quoted}')"
        )
    return " union all ".join(parts)


def _asof_close(con: duckdb.DuckDBPyConnection, asof_column: str) -> pd.DataFrame:
    """Last close on or before ``asof_column`` for each row in ``asks``."""
    return con.execute(
        f"""
        select a.row_id, b.trading_date as trading_date, b.close as close
        from asks a
        asof left join bars b
          on a.ticker = b.ticker and a.{asof_column} >= b.trading_date
        """
    ).df()


def rebuild_q3_returns(
    rows: pd.DataFrame,
    raw_bars: Path,
    derived_bars: Path,
    horizon: date = Q3_HORIZON,
) -> pd.Series:
    """Return from TimePoint A to ``horizon``, preferring raw bars over derived bars.

    A close more than seven days before the date it stands in for is left missing.
    The series follows ``rows.index``.
    """
    import duckdb

    empty = pd.Series(np.nan, index=rows.index, dtype=float)
    if rows.empty or "ticker" not in rows.columns or "timepoint_a" not in rows.columns:
        return empty
    sources = []
    if raw_bars.is_file():
        sources.append((1, raw_bars))
    if derived_bars.is_file():
        sources.append((0, derived_bars))
    if not sources:
        return empty
    asks = pd.DataFrame(
        {
            "row_id": np.arange(len(rows)),
            "ticker": rows["ticker"].astype(str).to_numpy(),
            "timepoint_a": pd.to_datetime(rows["timepoint_a"]).to_numpy(),
        }
    )
    asks["horizon"] = pd.Timestamp(horizon)
    con = duckdb.connect()
    con.register("asks", asks)
    con.execute(
        f"""
        create table bars as
        select ticker, trading_date, close
        from (
            select *, row_number() over (
                partition by ticker, trading_date order by src desc
            ) as rn
            from ({_bar_source_sql(sources)})
            where ticker in (select ticker from asks)
              and trading_date <= TIMESTAMP '{pd.Timestamp(horizon).isoformat()}'
              and close > 0
        )
        where rn = 1
        order by ticker, trading_date
        """
    )
    at_a = _asof_close(con, "timepoint_a").rename(columns={"trading_date": "date_a", "close": "close_a"})
    at_end = _asof_close(con, "horizon").rename(columns={"trading_date": "date_end", "close": "close_end"})
    con.close()
    joined = asks.merge(at_a, on="row_id", how="left").merge(at_end, on="row_id", how="left")
    joined = joined.sort_values("row_id")
    date_a = pd.to_datetime(joined["date_a"])
    date_end = pd.to_datetime(joined["date_end"])
    timepoint_a = pd.to_datetime(joined["timepoint_a"])
    horizon_ts = pd.Timestamp(horizon)
    fresh_a = (timepoint_a - date_a) <= pd.Timedelta(days=PRICE_STALE_DAYS)
    fresh_end = (horizon_ts - date_end) <= pd.Timedelta(days=PRICE_STALE_DAYS)
    usable = fresh_a & fresh_end & (timepoint_a <= horizon_ts) & (joined["close_a"] > 0)
    returns = (joined["close_end"] / joined["close_a"] - 1).where(usable)
    return pd.Series(returns.to_numpy(), index=rows.index, dtype=float)


def _pack_returns(frame: pd.DataFrame) -> dict:
    """Finite returns for flagged and unflagged names, plus the two medians."""
    if frame.empty:
        flagged = pd.Series(dtype=float)
        clear = pd.Series(dtype=float)
    else:
        values = pd.to_numeric(frame["forward_return"], errors="coerce")
        flagged_mask = frame["flagged"].astype(bool) & values.notna()
        flagged = values[flagged_mask]
        clear = values[~frame["flagged"].astype(bool) & values.notna()]
    def median(series: pd.Series) -> float | None:
        return None if series.empty else float(series.median())
    return {
        "flagged": [round(float(value), 4) for value in flagged],
        "clear": [round(float(value), 4) for value in clear],
        "flagged_median": median(flagged),
        "clear_median": median(clear),
        "flagged_n": int(len(flagged)),
        "clear_n": int(len(clear)),
    }


def q3_return_points(
    scored: pd.DataFrame,
    constituents: pd.DataFrame,
    sectors: pd.DataFrame,
    exchanges: pd.DataFrame,
) -> list[dict]:
    """One Q3 return per fresh name, with its sector, indices, exchange group, and rank.

    A name outside the three indices has an empty index list. The page uses
    these rows to limit the curves and to list flagged names in the return band
    under the cursor. Rank 1 is the highest score.
    """
    frame = _attach_exchange(scored_with_sector(scored, sectors), exchanges)
    if frame.empty or "forward_return" not in frame.columns:
        return []
    index_map: dict[str, list[str]] = {}
    if len(constituents):
        labels = constituents.copy()
        labels["ticker"] = labels["ticker"].map(canon)
        for ticker, group in labels.groupby("ticker", sort=False):
            index_map[str(ticker)] = sorted(set(group["index"].astype(str)))
    points = []
    returns = pd.to_numeric(frame["forward_return"], errors="coerce")
    for ticker, sector, flagged, exchange, value, rank, score in zip(
        frame["ticker"],
        frame["sector"],
        frame["flagged"],
        frame["exchange"],
        returns,
        frame["rank"],
        frame["score"],
        strict=True,
    ):
        if pd.isna(value):
            continue
        points.append(
            {
                "ticker": str(ticker),
                "sector": str(sector),
                "indices": index_map.get(str(ticker), []),
                "venue": venue_group("" if pd.isna(exchange) else str(exchange)),
                "flagged": bool(flagged),
                "return": round(float(value), 4),
                "rank": int(rank),
                "score": round(float(score), 4),
            }
        )
    return points


def performance_by_index(scored: pd.DataFrame, constituents: pd.DataFrame) -> dict[str, dict]:
    """Q3 returns split by index. All is one row per ticker. A dual-listed name is in both indices."""
    views = {"All": _pack_returns(pd.DataFrame())}
    for name in INDICES:
        views[name] = _pack_returns(pd.DataFrame())
    if scored is None or scored.empty or "forward_return" not in scored.columns:
        return views
    rows = scored.copy()
    rows["key"] = rows["ticker"].map(canon)
    rows = rows.sort_values(["score", "rank"], ascending=[False, True], kind="mergesort")
    rows = rows.drop_duplicates("key", keep="first")
    views["All"] = _pack_returns(rows)
    members = constituents.copy()
    members["key"] = members["ticker"].map(canon)
    for name in INDICES:
        keys = set(members.loc[members["index"] == name, "key"])
        views[name] = _pack_returns(rows[rows["key"].isin(keys)])
    return views


def load_bars(path: Path, tickers: set[str], since: date | None = None) -> pd.DataFrame:
    """Daily closes for `tickers`. The full bar file is not held in memory.

    `since` drops older sessions. Trailing returns only need about 126 sessions
    before the earliest TimePoint A on the page.
    """
    import duckdb

    if not tickers:
        return pd.DataFrame(columns=["ticker", "trading_date", "close"])
    con = duckdb.connect()
    con.register("wanted", pd.DataFrame({"ticker": sorted(tickers)}))
    date_filter = ""
    if since is not None:
        date_filter = f" and b.trading_date >= DATE '{since.isoformat()}'"
    frame = con.execute(
        f"""
        select b.ticker, b.trading_date, b.close
        from read_parquet('{path.as_posix()}') b
        inner join wanted w on b.ticker = w.ticker
        where b.close > 0{date_filter}
        """
    ).df()
    con.close()
    return frame


def build_report(
    *,
    constituents_dir: Path = CONSTITUENTS,
    sectors_path: Path = SECTORS,
    champion_path: Path = CHAMPION,
    bars_path: Path = BARS,
    out_path: Path = OUT,
    as_of: date | None = None,
) -> Path:
    """Score the fresh quarters, write the HTML, and return its path."""
    from signal4orge.data.frame import load_frame
    from signal4orge.serialization import load_object

    today = as_of or date.today()
    constituents = load_constituents(constituents_dir)
    sectors = load_sectors(sectors_path)
    exchanges = load_exchanges(EXCHANGES)
    frame = load_frame()
    fresh = frame.loc[frame["fresh_at_a"].fillna(False)].copy()
    available = {quarter_label(int(quarter_id)) for quarter_id in fresh["now_q"].dropna().unique()}
    needed = quarters_needed(available)
    if not needed:
        raise SystemExit("No fresh rows in the display quarters. Rebuild the derived frame before running this report.")
    artifact = load_object(champion_path)
    missing = [key for key in ("model", "iso", "features") if key not in artifact]
    if missing:
        raise SystemExit(f"Champion file is missing {', '.join(missing)}.")
    features = tuple(artifact["features"])
    scored = {}
    complete = {}
    for quarter in needed:
        if quarter == Q4_QUARTER:
            continue
        rows = score_quarter(fresh, artifact["model"], artifact["iso"], features, quarter)
        scored[quarter] = rows
        complete[quarter] = quarter_is_complete(rows, today)
        print(f"{quarter}: {len(rows)} fresh, complete={complete[quarter]}")
    q4 = score_nowcast_file(Q4_PANEL, artifact["model"], artifact["iso"], features, Q4_QUARTER)
    if len(q4):
        scored[Q4_QUARTER] = q4
        print(f"{Q4_QUARTER}: {len(q4)} fresh from {Q4_PANEL.name}")
    if Q3_QUARTER in scored:
        rebuilt = rebuild_q3_returns(scored[Q3_QUARTER], RAW_Q3_BARS, bars_path, Q3_HORIZON)
        stored = pd.to_numeric(scored[Q3_QUARTER]["forward_return"], errors="coerce")
        scored[Q3_QUARTER]["forward_return"] = rebuilt.where(rebuilt.notna(), stored).to_numpy()
        filled = int(pd.to_numeric(scored[Q3_QUARTER]["forward_return"], errors="coerce").notna().sum())
        print(f"{Q3_QUARTER}: {filled} returns through {Q3_HORIZON.isoformat()}")
    display_scored = [quarter for quarter in needed if quarter in DISPLAY_QUARTERS]
    tickers: set[str] = set()
    for quarter in display_scored:
        tickers.update(scored[quarter]["ticker"].map(canon))
    earliest = min(display_scored, key=quarter_id)
    since = quarter_end(quarter_id(earliest) - 1) - timedelta(days=400)
    bars = load_bars(bars_path, tickers, since=since)
    payload = build_payload(
        scored,
        complete,
        constituents,
        sectors,
        bars,
        exchanges,
        constituents_as_of=constituents_as_of(constituents_dir),
        generated=today.isoformat(),
    )
    if not payload["quarters"]:
        raise SystemExit("None of the display quarters had fresh rows.")
    out_path.write_text(render_html(payload), encoding="utf-8")
    print(f"wrote {out_path}")
    return out_path


def serve_report(html_path: Path, port: int = 8765) -> None:
    """Serve the report on localhost and answer Analyze without sending either API key."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from research.agents.pipeline import analyze_request

    page = html_path.read_bytes()
    cache: dict[tuple[str, str], dict] = {}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path.split("?", 1)[0] not in {"/", "/index.html"}:
                self.send_error(404)
                return
            self._bytes(200, "text/html; charset=utf-8", page)

        def do_POST(self) -> None:
            if self.path.split("?", 1)[0] != "/analyze":
                self.send_error(404)
                return
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length > 4096:
                self._bytes(413, "application/json", b'{"error":"Request is too large."}')
                return
            try:
                body = json.loads(self.rfile.read(length).decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                body = None
            if not isinstance(body, dict):
                self._bytes(400, "application/json", b'{"error":"Send a JSON object with ticker and quarter."}')
                return
            status, payload = analyze_request(body, cache)
            self._bytes(status, "application/json", json.dumps(payload).encode("utf-8"))

        def _bytes(self, status: int, content_type: str, payload: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, fmt: str, *args) -> None:
            # The request line is the path only. Do not log headers or bodies.
            super().log_message(fmt, *args)

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"report at http://127.0.0.1:{port}/")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("stopped")
    finally:
        server.server_close()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Write research/landmine_report_v3.html from the champion and the constituent snapshots.")
    parser.add_argument(
        "--refresh-constituents",
        action="store_true",
        help="Replace research/constituents from the public Wikipedia lists and exit.",
    )
    parser.add_argument(
        "--serve",
        action="store_true",
        help="Write the HTML and serve it on this machine only. Analyze uses the keys in .env.",
    )
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args(argv)
    if args.refresh_constituents:
        refresh_constituents(CONSTITUENTS)
        return
    path = build_report()
    if args.serve:
        serve_report(path, args.port)


if __name__ == "__main__":
    main()
