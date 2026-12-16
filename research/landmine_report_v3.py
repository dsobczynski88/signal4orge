"""Build the v3 landmine report.

The page is one self-contained HTML file. A quarter picker shows how many
index members in each sector sit in the worst tenth of that quarter's fresh
scores. Clicking a sector lists the flagged names and the names that were not
flagged. Two further tables compare median returns. The recommendation block
is a placeholder.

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
SECTORS = Path(r"C:\Users\dsobc\Desktop\signalforge3\notebooks\_yahoo_sector_cache.csv")
CHAMPION = REPO / "models" / "champion" / "model.joblib"
BARS = REPO / "data" / "derived" / "bars.parquet"
OUT = REPO / "research" / "landmine_report_v3.html"

INDICES = ("S&P 500", "Nasdaq-100", "Dow 30")
DISPLAY_QUARTERS = ("2025Q4", "2026Q1", "2026Q2", "2026Q3", "2026Q4")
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
    """Display quarters that have fresh rows, plus the prior quarters the realized view reads."""
    display = [quarter for quarter in DISPLAY_QUARTERS if quarter in available]
    needed = set(display)
    for quarter in display:
        needed.update(prior_quarter_labels(quarter))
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
    """Flagged and unflagged names per sector. A dual-listed ticker appears once."""
    if members.empty:
        return {}
    work = members.sort_values(["score", "rank"], ascending=[False, True], kind="mergesort")
    rows: list[dict] = []
    for (sector, ticker), group in work.groupby(["sector", "ticker"], sort=False):
        best = group.iloc[0]
        rows.append(
            {
                "sector": sector,
                "ticker": ticker,
                "indices": sorted(group["index"].astype(str).unique()),
                "score": float(best["score"]),
                "rank": int(best["rank"]),
                "flagged": bool(group["flagged"].astype(bool).any()),
            }
        )
    frame = pd.DataFrame(rows)
    out: dict[str, dict[str, list[dict]]] = {}
    for sector, group in frame.groupby("sector", sort=False):
        flagged = group[group["flagged"]].sort_values(["rank", "ticker"])
        clear = group[~group["flagged"]].sort_values(["rank", "ticker"])
        columns = ["ticker", "indices", "score", "rank"]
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


def _counts_for(counts: pd.DataFrame, sector: str) -> dict[str, dict[str, int]]:
    cells = {}
    for index in INDICES:
        hit = counts[(counts["sector"] == sector) & (counts["index"] == index)]
        if hit.empty:
            cells[index] = {"flagged": 0, "members": 0}
        else:
            cells[index] = {"flagged": int(hit["flagged_n"].iloc[0]), "members": int(hit["member_n"].iloc[0])}
    return cells


def _sector_order(counts: pd.DataFrame, lists: dict[str, dict]) -> list[str]:
    totals = {sector: int(counts.loc[counts["sector"] == sector, "flagged_n"].sum()) for sector in lists}
    return sorted(lists, key=lambda sector: (-totals[sector], sector))


def build_payload(
    scored_by_quarter: dict[str, pd.DataFrame],
    complete: dict[str, bool],
    constituents: pd.DataFrame,
    sectors: pd.DataFrame,
    bars: pd.DataFrame,
    *,
    display_quarters: tuple[str, ...] = DISPLAY_QUARTERS,
    constituents_as_of: str = "",
    generated: str = "",
) -> dict:
    """JSON the page embeds. Quarters absent from `scored_by_quarter` are skipped."""
    display = [quarter for quarter in display_quarters if quarter in scored_by_quarter and len(scored_by_quarter[quarter])]
    by_quarter = {}
    for quarter in display:
        full = scored_by_quarter[quarter]
        members = attach_membership(full, constituents, sectors)
        counts = sector_index_counts(members)
        lists = sector_lists(members)
        order = _sector_order(counts, lists)
        universe_counts = sector_universe_counts(full, sectors)
        count_order = list(order)
        extras = universe_counts.sort_values(["flagged_n", "sector"], ascending=[False, True])
        for sector in extras["sector"]:
            if sector not in count_order:
                count_order.append(str(sector))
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
            cells = _counts_for(counts, sector)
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
            "trailing": trailing,
            "realized": {"quarters": used, "omitted": omitted, "rows": realized},
        }
    return {
        "generated": generated,
        "constituents_as_of": constituents_as_of,
        "indices": list(INDICES),
        "quarters": display,
        "by_quarter": by_quarter,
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
  main {{ max-width: 1180px; margin: 0 auto; padding: 28px 22px 64px; }}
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
  .lists {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }}
  .scroll {{ max-height: 320px; overflow: auto; border: 1px solid #e7e5e4; background: #fff; }}
  .placeholder {{ background: #fff; border: 1px dashed #a8a29e; padding: 12px 14px; }}
  @media (max-width: 720px) {{ .lists {{ grid-template-columns: 1fr; }} }}
</style>
</head>
<body>
<main>
<p class="kicker">Landmine report v3 · index members · placeholder on the avoid-list</p>
<h1>Flagged names by sector</h1>
<p>A higher score is a larger chance of finishing in the worst 10% of the quarter. A name is flagged when its score is in the highest 10% of the full fresh universe for the quarter you pick. The counts keep members of the S&amp;P 500, the Nasdaq-100, and the Dow, and a Total of every fresh name. A Dow name is flagged only when it is in that broad tenth. A name in two indices is counted in both index columns and listed once below, with both memberships.</p>
<p><label for="quarter">Prediction quarter</label><select id="quarter"></select></p>
<p id="universe" class="note"></p>

<h2>Flagged counts</h2>
<p class="note">Each index cell is flagged names over scored members of that index. Total is every fresh name in the sector, counted once, including names outside the three indices. A name in two indices is counted in both index columns and once in Total.</p>
<table>
  <thead><tr><th>Sector</th><th class="num">S&amp;P 500</th><th class="num">Nasdaq-100</th><th class="num">Dow 30</th><th class="num">Total</th></tr></thead>
  <tbody id="counts"></tbody>
</table>
<div id="lists" hidden>
  <h3 id="list-title"></h3>
  <div class="lists">
    <div>
      <p class="note">Flagged</p>
      <div class="scroll"><table><thead><tr><th>Rank</th><th>Ticker</th><th>Indices</th><th class="num">Score</th></tr></thead><tbody id="flagged"></tbody></table></div>
    </div>
    <div>
      <p class="note">Not flagged</p>
      <div class="scroll"><table><thead><tr><th>Rank</th><th>Ticker</th><th>Indices</th><th class="num">Score</th></tr></thead><tbody id="clear"></tbody></table></div>
    </div>
  </div>
</div>

<h2>Trailing six months, ending at TimePoint A</h2>
<p>Median price return from about 126 trading sessions before each name's TimePoint A through the close on or before A. Both prices were known on the day the score could have been made. Index members are one row per ticker. Total is every fresh name in the sector, counted once, including names outside the three indices. A dash means that group had no names with a return. This is whether today's flags were already the weaker stocks, not what happened after the flag.</p>
<div class="wide">
<table>
  <thead>
    <tr><th rowspan="2">Sector</th><th class="group" colspan="4">Index members</th><th class="group total" colspan="4">Total</th></tr>
    <tr><th class="num">Flagged</th><th class="num">Not flagged</th><th class="num">Gap</th><th class="num">Names</th><th class="num total">Flagged</th><th class="num">Not flagged</th><th class="num">Gap</th><th class="num">Names</th></tr>
  </thead>
  <tbody id="trailing"></tbody>
</table>
</div>

<h2>After the flag, the two prior quarters</h2>
<p id="realized-note">Median rebuilt return from TimePoint A to the quarter end, for the two completed quarters before the one you picked. An unfinished quarter is omitted. Index members are one row per ticker. Total is every fresh name in the sector, counted once, including names outside the three indices. A dash means that group had no names with a return. These flags are the current champion scored on that quarter's features. They are not the walk-forward scores from the 2014–2025 study.</p>
<div class="wide">
<table>
  <thead>
    <tr><th rowspan="2">Sector</th><th class="group" colspan="4">Index members</th><th class="group total" colspan="4">Total</th></tr>
    <tr><th class="num">Flagged</th><th class="num">Not flagged</th><th class="num">Gap</th><th class="num">Names</th><th class="num total">Flagged</th><th class="num">Not flagged</th><th class="num">Gap</th><th class="num">Names</th></tr>
  </thead>
  <tbody id="realized"></tbody>
</table>
</div>

<h2>Where the flags suggest caution</h2>
<div class="placeholder">
<p>This avoid-list is not written yet. No headline is fetched, and nothing below is a recommendation.</p>
<p>When it is written, it should weigh sectors where three readings agree: a high flagged count, a weaker trailing median for the flagged names, and a weaker realized median in the prior quarters. Headlines and filings would then support or challenge that reading. A sector that flags often and has not been the weaker group is a disagreement, and the note should say so.</p>
<p>Two cheap sources cover that check. Recheck the prices before wiring either one.</p>
<ul>
<li><strong>Finnhub company news, free tier.</strong> About 60 calls a minute, and the free plan does not require a card. A quarterly pass is a few dozen flagged tickers, one request each, which the free tier covers.</li>
<li><strong>Tavily search</strong> for a later generative pass over those headlines plus the filing. There is a free credit tier, then on the order of a cent or less per search. A quarterly memo is a handful of searches.</li>
</ul>
<p>Polygon and Benzinga are real news feeds and cost more than this check needs, so they are not the default. Alpha Vantage's news route is a poor fit: the free daily cap is too small for the flagged list.</p>
</div>

<p class="note" id="footer"></p>
</main>
<script id="payload" type="application/json">{blob}</script>
<script>
const DATA = JSON.parse(document.getElementById("payload").textContent);
const INDICES = DATA.indices;

function pct(value) {{
  if (value === null || value === undefined || Number.isNaN(value)) return "—";
  return (value * 100).toFixed(1) + "%";
}}

function cell(text, className) {{
  const node = document.createElement("td");
  if (className) node.className = className;
  node.textContent = text;
  return node;
}}

function fillNames(body, rows) {{
  body.replaceChildren();
  if (!rows.length) {{
    const tr = document.createElement("tr");
    const td = cell("None", "");
    td.colSpan = 4;
    tr.appendChild(td);
    body.appendChild(tr);
    return;
  }}
  for (const row of rows) {{
    const tr = document.createElement("tr");
    tr.appendChild(cell(String(row.rank), "num"));
    tr.appendChild(cell(row.ticker, ""));
    tr.appendChild(cell(row.indices.join(", "), ""));
    tr.appendChild(cell(row.score.toFixed(3), "num"));
    body.appendChild(tr);
  }}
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

function render(quarter) {{
  const block = DATA.by_quarter[quarter];
  document.getElementById("universe").textContent =
    block.flagged_n + " of " + block.universe_n +
    " fresh names are in the worst tenth. Total counts every one of them. The index columns are the subset in each index.";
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
    for (const name of INDICES.concat(["Total"])) {{
      const item = sector.counts[name];
      tr.appendChild(cell(item.flagged + " / " + item.members, "num"));
    }}
    counts.appendChild(tr);
  }});
  document.getElementById("lists").hidden = true;
  fillReturns(document.getElementById("trailing"), block.trailing);
  const realized = block.realized;
  const used = realized.quarters.length ? realized.quarters.join(" and ") : "none";
  const omitted = realized.omitted.length ? " Omitted as unfinished or unscored: " + realized.omitted.join(", ") + "." : "";
  document.getElementById("realized-note").textContent =
    "Pooled medians for " + used + "." + omitted +
    " Index members are one row per ticker. Total is every fresh name in the sector, counted once, including names outside the three indices. A dash means that group had no names with a return." +
    " These flags are the current champion scored on that quarter's features. They are not the walk-forward scores from the 2014–2025 study.";
  fillReturns(document.getElementById("realized"), realized.rows);
}}

function openSector(quarter, index) {{
  const sector = DATA.by_quarter[quarter].sectors[index];
  document.querySelectorAll("#counts tr").forEach((row) => row.classList.remove("on"));
  const selected = document.querySelectorAll("#counts tr")[index];
  if (selected) selected.classList.add("on");
  document.getElementById("lists").hidden = false;
  document.getElementById("list-title").textContent = sector.sector;
  fillNames(document.getElementById("flagged"), sector.flagged);
  fillNames(document.getElementById("clear"), sector.clear);
}}

const select = document.getElementById("quarter");
for (const quarter of DATA.quarters) {{
  const option = document.createElement("option");
  option.value = quarter;
  option.textContent = quarter;
  select.appendChild(option);
}}
select.addEventListener("change", () => render(select.value));
if (DATA.quarters.length) {{
  select.value = DATA.quarters[DATA.quarters.length - 1];
  render(select.value);
}}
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
    from signal4orge.model.spec import ModelSpec, predict

    rows = fresh.loc[fresh["now_q"] == quarter_id(quarter)].copy()
    if rows.empty:
        return rows
    spec = ModelSpec(name="B4", features=features)
    rows["score"] = predict(model, iso, spec, rows)
    rows["flagged"] = flag_worst_tenth(rows["score"]).to_numpy()
    rows["ticker"] = rows["ticker"].where(rows["ticker"].notna(), rows["cik"]).astype(str)
    ordered = rows.sort_values(["score", "ticker"], ascending=[False, True], kind="mergesort")
    ordered["rank"] = np.arange(1, len(ordered) + 1)
    return ordered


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
        rows = score_quarter(fresh, artifact["model"], artifact["iso"], features, quarter)
        scored[quarter] = rows
        complete[quarter] = quarter_is_complete(rows, today)
        print(f"{quarter}: {len(rows)} fresh, complete={complete[quarter]}")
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
        constituents_as_of=constituents_as_of(constituents_dir),
        generated=today.isoformat(),
    )
    if not payload["quarters"]:
        raise SystemExit("None of the display quarters had fresh rows.")
    out_path.write_text(render_html(payload), encoding="utf-8")
    print(f"wrote {out_path}")
    return out_path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Write research/landmine_report_v3.html from the champion and the constituent snapshots.")
    parser.add_argument(
        "--refresh-constituents",
        action="store_true",
        help="Replace research/constituents from the public Wikipedia lists and exit.",
    )
    args = parser.parse_args(argv)
    if args.refresh_constituents:
        refresh_constituents(CONSTITUENTS)
        return
    build_report()


if __name__ == "__main__":
    main()
