"""Build the v4 high-mover report for mid-large NYSE and Nasdaq names.

The page is one self-contained HTML file. The universe is fresh names with a
market cap of at least $2 billion at TimePoint A and a current SEC listing of
NYSE or Nasdaq. Scores are the saved champion. A name is a high-mover when its
score is in the highest tenth of that mid-large quarter.

The first view is every high-mover, highest score first. When the quarter has
finished, the page also lists the top gainers and the top losers among those
high-movers, and the same two tails inside each score band. Band 10 is the
highest score.

The page does not refit the champion. The exchange list is today's SEC file.
"""

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from research.landmine.config import quarter_end, quarter_label
from research.landmine_report_v3 import (
    BARS,
    CHAMPION,
    DISPLAY_QUARTERS,
    EXCHANGES,
    HISTORY_QUARTERS,
    MIN_COMPLETE_ROWS,
    Q3_HORIZON,
    Q3_QUARTER,
    Q4_PANEL,
    Q4_QUARTER,
    RAW_Q3_BARS,
    SECTORS,
    canon,
    flag_worst_tenth,
    load_exchanges,
    load_sectors,
    prior_quarter_labels,
    quarter_id,
    rebuild_q3_returns,
    score_nowcast_file,
    score_quarter,
)
from research.midlarge_return_rank import CAP_FLOOR, LISTINGS, assign_bands

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "research" / "high_mover_report_v4.html"
TOP_N = 10
LARGE_MOVE = 0.20
SERVE_PORT = 8766


def market_cap_series(rows: pd.DataFrame) -> pd.Series:
    """Market cap at TimePoint A. A panel that only kept the log uses the exponential."""
    if rows.empty:
        return pd.Series(dtype=float)
    if "market_cap" in rows.columns:
        cap = pd.to_numeric(rows["market_cap"], errors="coerce")
    else:
        cap = pd.Series(np.nan, index=rows.index, dtype=float)
    if "log_market_cap" in rows.columns:
        logged = pd.to_numeric(rows["log_market_cap"], errors="coerce")
        cap = cap.where(cap.notna() & (cap > 0), np.exp(logged))
    return cap.where(cap > 0)


def price_series(rows: pd.DataFrame) -> pd.Series:
    """As-traded close the model used. Falls back to the exponential of log price."""
    if rows.empty:
        return pd.Series(dtype=float)
    if "price_as_traded" in rows.columns:
        price = pd.to_numeric(rows["price_as_traded"], errors="coerce")
    else:
        price = pd.Series(np.nan, index=rows.index, dtype=float)
    if "log_price" in rows.columns:
        logged = pd.to_numeric(rows["log_price"], errors="coerce")
        price = price.where(price.notna() & (price > 0), np.exp(logged))
    return price.where(price > 0)


def attach_listing(rows: pd.DataFrame, exchanges: pd.DataFrame) -> pd.DataFrame:
    """Add the SEC exchange. A ticker missing from the list stays blank."""
    out = rows.copy()
    if out.empty:
        out["exchange"] = pd.Series(dtype=str)
        return out
    out["ticker"] = out["ticker"].map(canon)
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


def midlarge_universe(scored: pd.DataFrame, exchanges: pd.DataFrame, sectors: pd.DataFrame) -> pd.DataFrame:
    """NYSE and Nasdaq names worth at least $2 billion, ranked inside that set.

    Rank 1 is the highest score. A high-mover is a score above the 90th
    percentile of this quarter's mid-large scores. Score band 10 is the
    highest score band. Return band 1 is the worst realized return, and it is
    filled only for names that have a return.
    """
    columns = [
        "ticker",
        "score",
        "rank",
        "high_mover",
        "score_band",
        "return_band",
        "forward_return",
        "market_cap",
        "price",
        "sector",
        "exchange",
        "timepoint_a",
    ]
    if scored is None or scored.empty:
        return pd.DataFrame(columns=columns)
    listed = attach_listing(scored, exchanges)
    listed["market_cap"] = market_cap_series(listed).to_numpy()
    listed["price"] = price_series(listed).to_numpy()
    keep = listed["exchange"].isin(LISTINGS) & (listed["market_cap"] >= CAP_FLOOR) & listed["score"].notna()
    kept = listed.loc[keep].copy()
    if kept.empty:
        return pd.DataFrame(columns=columns)
    kept = kept.sort_values(["score", "ticker"], ascending=[False, True], kind="mergesort")
    kept = kept.drop_duplicates("ticker", keep="first")
    kept["rank"] = np.arange(1, len(kept) + 1)
    kept["high_mover"] = flag_worst_tenth(kept["score"]).to_numpy()
    if len(kept) >= 10:
        kept["score_band"] = assign_bands(kept["score"]).to_numpy()
    else:
        kept["score_band"] = pd.NA
    returns = pd.to_numeric(kept["forward_return"], errors="coerce") if "forward_return" in kept.columns else pd.Series(np.nan, index=kept.index)
    kept["forward_return"] = returns
    kept["return_band"] = pd.NA
    known = returns.notna()
    if int(known.sum()) >= 10:
        kept.loc[known, "return_band"] = assign_bands(returns.loc[known]).to_numpy()
    sector_map = sectors.copy()
    if sector_map.empty:
        kept["sector"] = "Unknown"
    else:
        sector_map["ticker"] = sector_map["ticker"].map(canon)
        sector_map = sector_map.drop_duplicates("ticker")[["ticker", "sector"]]
        kept = kept.drop(columns=["sector"], errors="ignore").merge(sector_map, on="ticker", how="left")
        kept["sector"] = kept["sector"].fillna("Unknown")
    if "timepoint_a" not in kept.columns:
        kept["timepoint_a"] = pd.NaT
    return kept[columns].reset_index(drop=True)


def quarter_has_returns(rows: pd.DataFrame, quarter: str, as_of: date) -> bool:
    """A quarter can show gainers and losers when it has ended and enough returns are known."""
    if rows.empty:
        return False
    if quarter_end(quarter_id(quarter)) >= as_of:
        return False
    known = pd.to_numeric(rows["forward_return"], errors="coerce").notna()
    return int(known.sum()) >= MIN_COMPLETE_ROWS


def history_status(row: pd.Series | None, complete: bool) -> str:
    """How a past quarter should be painted for a high-mover.

    Worst means the name was a high-mover and finished in the worst return tenth.
    Best means it was a high-mover and finished in the best return tenth.
    Moved means it was a high-mover and finished in neither tail.
    """
    if row is None or not complete or "high_mover" not in row.index:
        return "blank"
    if not bool(row["high_mover"]) or pd.isna(row["high_mover"]):
        return "blank"
    if "return_band" not in row.index or pd.isna(row["return_band"]):
        return "moved"
    band = int(row["return_band"])
    if band == 1:
        return "worst"
    if band == 10:
        return "best"
    return "moved"


def _finite(value: object) -> float | None:
    number = pd.to_numeric(value, errors="coerce")
    if pd.isna(number):
        return None
    return float(number)


def _tail_rows(rows: pd.DataFrame, *, ascending: bool, n: int = TOP_N) -> list[dict]:
    """The n lowest or highest realized returns in `rows`."""
    if rows.empty or "forward_return" not in rows.columns:
        return []
    known = rows.loc[pd.to_numeric(rows["forward_return"], errors="coerce").notna()].copy()
    if known.empty:
        return []
    ordered = known.sort_values(["forward_return", "ticker"], ascending=[ascending, True], kind="mergesort")
    picked = ordered.head(n)
    records = []
    for record in picked.itertuples(index=False):
        records.append(
            {
                "ticker": str(record.ticker),
                "rank": int(record.rank),
                "score": float(record.score),
                "sector": str(record.sector),
                "venue": str(record.exchange),
                "return": float(record.forward_return),
            }
        )
    return records


def band_table(universe: pd.DataFrame, complete: bool) -> list[dict]:
    """One record per score band. Band 10 is the highest score."""
    if universe.empty or universe["score_band"].isna().all():
        return []
    rows = []
    for band, group in universe.groupby("score_band", sort=True):
        returns = pd.to_numeric(group["forward_return"], errors="coerce")
        known = returns.dropna()
        median_return = None if known.empty or not complete else float(known.median())
        median_abs = None if known.empty or not complete else float(known.abs().median())
        large = None if known.empty or not complete else float((known.abs() >= LARGE_MOVE).mean())
        rows.append(
            {
                "band": int(band),
                "n": int(len(group)),
                "high_mover_n": int(group["high_mover"].astype(bool).sum()),
                "median_return": median_return,
                "median_abs_return": median_abs,
                "large_move": large,
                "losers": _tail_rows(group, ascending=True) if complete else [],
                "gainers": _tail_rows(group, ascending=False) if complete else [],
            }
        )
    return rows


def member_rows(universe: pd.DataFrame, complete: bool) -> list[dict]:
    """Every mid-large name, so the page can rebuild tails after a filter."""
    if universe.empty:
        return []
    rows = []
    ordered = universe.sort_values(["rank", "ticker"], kind="mergesort")
    for record in ordered.itertuples(index=False):
        band = None if pd.isna(record.score_band) else int(record.score_band)
        rows.append(
            {
                "ticker": str(record.ticker),
                "rank": int(record.rank),
                "score": float(record.score),
                "sector": str(record.sector),
                "venue": str(record.exchange),
                "score_band": band,
                "high_mover": bool(record.high_mover),
                "return": _finite(record.forward_return) if complete else None,
            }
        )
    return rows


def high_mover_roster(
    quarter: str,
    universes: dict[str, pd.DataFrame],
    complete: dict[str, bool],
) -> list[dict]:
    """High-movers in `quarter`, highest score first, with the four prior quarters."""
    current = universes.get(quarter, pd.DataFrame())
    if current.empty:
        return []
    movers = current.loc[current["high_mover"].astype(bool)].sort_values(["rank", "ticker"], kind="mergesort")
    priors = list(reversed(prior_quarter_labels(quarter, HISTORY_QUARTERS)))
    lookups = {}
    for label in priors:
        prior = universes.get(label, pd.DataFrame())
        lookups[label] = {} if prior.empty else {str(row.ticker): row for row in prior.itertuples(index=False)}
    roster = []
    for record in movers.itertuples(index=False):
        ticker = str(record.ticker)
        history = []
        for label in priors:
            prior_row = lookups[label].get(ticker)
            series = None if prior_row is None else pd.Series(prior_row._asdict())
            history.append({"quarter": label, "status": history_status(series, bool(complete.get(label, False)))})
        roster.append(
            {
                "ticker": ticker,
                "rank": int(record.rank),
                "score": float(record.score),
                "sector": str(record.sector),
                "venue": str(record.exchange),
                "price": _finite(record.price),
                "market_cap": _finite(record.market_cap),
                "return": _finite(record.forward_return) if complete.get(quarter, False) else None,
                "predicted": {"quarter": quarter, "status": "predicted"},
                "history": history,
            }
        )
    return roster


def quarter_summary(universe: pd.DataFrame, complete: bool) -> dict:
    """Counts and, when the quarter has finished, the high-mover outcome rates."""
    movers = universe.loc[universe["high_mover"].astype(bool)] if len(universe) else universe
    summary = {
        "universe_n": int(len(universe)),
        "high_mover_n": int(len(movers)),
        "nyse_n": int((universe["exchange"] == "NYSE").sum()) if len(universe) else 0,
        "nasdaq_n": int((universe["exchange"] == "Nasdaq").sum()) if len(universe) else 0,
        "complete": bool(complete),
        "high_mover_median_return": None,
        "other_median_return": None,
        "high_mover_large_move": None,
        "other_large_move": None,
    }
    if not complete or universe.empty:
        return summary
    mover_ret = pd.to_numeric(movers["forward_return"], errors="coerce").dropna()
    other_ret = pd.to_numeric(universe.loc[~universe["high_mover"].astype(bool), "forward_return"], errors="coerce").dropna()
    if len(mover_ret):
        summary["high_mover_median_return"] = float(mover_ret.median())
        summary["high_mover_large_move"] = float((mover_ret.abs() >= LARGE_MOVE).mean())
    if len(other_ret):
        summary["other_median_return"] = float(other_ret.median())
        summary["other_large_move"] = float((other_ret.abs() >= LARGE_MOVE).mean())
    return summary


def build_payload(
    scored_by_quarter: dict[str, pd.DataFrame],
    exchanges: pd.DataFrame,
    sectors: pd.DataFrame,
    *,
    as_of: date,
    display_quarters: tuple[str, ...] = DISPLAY_QUARTERS,
    generated: str = "",
) -> dict:
    """JSON the page embeds. Quarters absent from `scored_by_quarter` are skipped."""
    universes = {
        quarter: midlarge_universe(rows, exchanges, sectors)
        for quarter, rows in scored_by_quarter.items()
    }
    complete = {
        quarter: quarter_has_returns(universes[quarter], quarter, as_of)
        for quarter in universes
    }
    display = [quarter for quarter in display_quarters if quarter in universes and len(universes[quarter])]
    by_quarter = {}
    for quarter in display:
        universe = universes[quarter]
        finished = bool(complete.get(quarter, False))
        movers = universe.loc[universe["high_mover"].astype(bool)]
        sectors_present = sorted({str(value) for value in universe["sector"]})
        by_quarter[quarter] = {
            **quarter_summary(universe, finished),
            "sectors": sectors_present,
            "roster": high_mover_roster(quarter, universes, complete),
            "members": member_rows(universe, finished),
            "bands": band_table(universe, finished),
            "losers": _tail_rows(movers, ascending=True) if finished else [],
            "gainers": _tail_rows(movers, ascending=False) if finished else [],
        }
    return {
        "generated": generated,
        "cap_floor": CAP_FLOOR,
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
<title>High-mover report v4</title>
<style>
  :root {{
    --ink: #1c1917;
    --muted: #57534e;
    --line: #e7e5e4;
    --paper: #f7f4ef;
    --card: #fff;
    --worst: #fecaca;
    --worst-ink: #7f1d1d;
    --best: #bbf7d0;
    --best-ink: #14532d;
    --moved: #fde68a;
    --moved-ink: #713f12;
    --focus: #9a3412;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; color: var(--ink); background: var(--paper); font: 15px/1.45 Georgia, "Times New Roman", serif; }}
  main {{ max-width: 1180px; margin: 0 auto; padding: 28px 22px 64px; }}
  h1 {{ font-size: 28px; line-height: 1.15; margin: 0 0 6px; }}
  h2 {{ font-size: 18px; margin: 28px 0 8px; }}
  h3 {{ font-size: 15px; margin: 16px 0 6px; }}
  p {{ margin: 8px 0; }}
  .kicker {{ letter-spacing: 0.08em; text-transform: uppercase; font: 12px/1.2 "Segoe UI", sans-serif; color: var(--muted); }}
  label {{ font: 13px/1.2 "Segoe UI", sans-serif; color: #44403c; }}
  select {{ font: 14px/1.2 "Segoe UI", sans-serif; margin-left: 8px; padding: 4px 8px; }}
  table {{ width: 100%; border-collapse: collapse; font: 13px/1.35 "Segoe UI", sans-serif; margin: 10px 0 4px; }}
  th {{ text-align: left; font-weight: 600; color: #44403c; border-bottom: 2px solid var(--ink); padding: 4px 6px; }}
  td {{ border-bottom: 1px solid var(--line); padding: 4px 6px; vertical-align: top; }}
  .num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  .note {{ font: 13px/1.4 "Segoe UI", sans-serif; color: #44403c; }}
  .filters {{ display: flex; gap: 18px; flex-wrap: wrap; align-items: center; margin: 8px 0; }}
  .roster-scroll, .band-scroll {{ max-height: 440px; overflow: auto; border: 1px solid var(--line); background: var(--card); }}
  .band-scroll {{ max-height: 280px; }}
  tr.pick {{ cursor: pointer; }}
  tr.pick:hover, tr.on {{ background: #fde8e4; }}
  tr.band {{ cursor: pointer; }}
  tr.band:hover, tr.band.on {{ background: #efeae3; }}
  td.worst {{ background: var(--worst); color: var(--worst-ink); font-weight: 600; }}
  td.best {{ background: var(--best); color: var(--best-ink); font-weight: 600; }}
  td.moved {{ background: var(--moved); color: var(--moved-ink); font-weight: 600; }}
  td.predicted {{ background: #fff; color: var(--ink); }}
  .tails {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }}
  .card {{ background: var(--card); border: 1px solid var(--line); padding: 10px 12px 6px; }}
  button.analyze {{ font: 14px/1.2 "Segoe UI", sans-serif; background: var(--ink); color: var(--paper); border: 0; padding: 8px 14px; cursor: pointer; }}
  button.analyze:disabled {{ opacity: 0.55; cursor: wait; }}
  button.analyze:focus-visible, select:focus-visible, tr.pick:focus-visible, tr.band:focus-visible {{ outline: 2px solid var(--focus); outline-offset: 2px; }}
  #analyze-result {{ background: var(--card); border: 1px solid var(--line); padding: 12px 14px; margin-top: 8px; }}
  @media (max-width: 800px) {{
    .tails {{ grid-template-columns: 1fr; }}
  }}
</style>
</head>
<body>
<main>
<p class="kicker">High-mover report · mid-large NYSE and Nasdaq · $2 billion</p>
<h1>High-movers</h1>
<p>This page keeps NYSE and Nasdaq names with a market cap of at least $2 billion at TimePoint A. A higher score is a larger chance of a weak quarter. A name is a high-mover when that score is in the highest tenth of this mid-large quarter. Rank 1 is the highest score. High-movers have had larger moves in either direction, and more of those large moves have been losses than gains. The list below is every high-mover. The sector and exchange filters hide rows without renumbering that rank. Last price is the as-traded close on or before TimePoint A. TimePoint A is the later of the quarter start and the filing date. Click a name for the four quarters before the one you picked. Red means the name was a high-mover and finished in the worst return tenth. Green means it was a high-mover and finished in the best return tenth. Yellow means it was a high-mover and finished in neither tail. A blank cell was not a high-mover, or the result is not known yet. The predicted quarter stays black on white.</p>
<p><label for="quarter">Prediction quarter</label><select id="quarter"></select></p>
<p id="universe" class="note"></p>
<p id="outcome" class="note"></p>
<div class="filters">
  <label for="sector-filter">Sector</label><select id="sector-filter"></select>
  <label for="venue-filter">Exchange</label><select id="venue-filter"></select>
</div>
<div class="roster-scroll">
<table>
  <thead><tr><th class="num">Rank</th><th>Ticker</th><th>Sector</th><th>Exchange</th><th class="num">Market cap</th><th class="num">Last price</th><th class="num">Score</th><th class="num">Return</th></tr></thead>
  <tbody id="roster"></tbody>
</table>
</div>
<div id="stock" hidden>
  <h2 id="stock-title"></h2>
  <table>
    <thead><tr id="timeline-head"></tr></thead>
    <tbody><tr id="timeline-body"></tr></tbody>
  </table>
  <p><button id="analyze" class="analyze" type="button">Analyze</button></p>
  <p id="analyze-status" class="note" role="status"></p>
  <div id="analyze-result" hidden></div>
</div>

<h2>Top losers and top gainers among high-movers</h2>
<p class="note" id="tail-note">When the quarter has finished, these are the lowest and highest returns among the high-movers. The return runs from TimePoint A to quarter-end.</p>
<div class="tails">
  <section class="card">
    <h3>Top losers</h3>
    <table>
      <thead><tr><th>Ticker</th><th class="num">Rank</th><th>Sector</th><th class="num">Return</th></tr></thead>
      <tbody id="losers"></tbody>
    </table>
  </section>
  <section class="card">
    <h3>Top gainers</h3>
    <table>
      <thead><tr><th>Ticker</th><th class="num">Rank</th><th>Sector</th><th class="num">Return</th></tr></thead>
      <tbody id="gainers"></tbody>
    </table>
  </section>
</div>

<h2>Score bands</h2>
<p class="note">Band 10 is the highest score. Band 1 is the lowest. Click a band to list its top losers and top gainers. The high-mover cut is the highest tenth of scores, which sits next to band 10 and is not required to match it name for name.</p>
<div class="band-scroll">
<table>
  <thead><tr><th class="num">Band</th><th class="num">Names</th><th class="num">High-movers</th><th class="num">Median return</th><th class="num">Median absolute return</th><th class="num">Move of at least 20%</th></tr></thead>
  <tbody id="bands"></tbody>
</table>
</div>
<p id="band-title" class="note">Band 10 tails</p>
<div class="tails">
  <section class="card">
    <h3>Band top losers</h3>
    <table>
      <thead><tr><th>Ticker</th><th class="num">Rank</th><th>Sector</th><th class="num">Return</th></tr></thead>
      <tbody id="band-losers"></tbody>
    </table>
  </section>
  <section class="card">
    <h3>Band top gainers</h3>
    <table>
      <thead><tr><th>Ticker</th><th class="num">Rank</th><th>Sector</th><th class="num">Return</th></tr></thead>
      <tbody id="band-gainers"></tbody>
    </table>
  </section>
</div>

<p class="note" id="footer"></p>
</main>
<script id="payload" type="application/json">{blob}</script>
<script>
const DATA = JSON.parse(document.getElementById("payload").textContent);

// === STATE ===
let quarter = "";
let sectorFilter = "All";
let venueFilter = "All";
let selectedTicker = "";
let selectedBand = 10;

// === FORMAT ===
function pct(value) {{
  if (value === null || value === undefined || Number.isNaN(value)) return "—";
  return (value * 100).toFixed(1) + "%";
}}

function money(value) {{
  if (value === null || value === undefined || Number.isNaN(value)) return "—";
  const digits = value >= 1 ? 2 : 4;
  return "$" + Number(value).toFixed(digits);
}}

function cap(value) {{
  if (value === null || value === undefined || Number.isNaN(value)) return "—";
  return "$" + (Number(value) / 1e9).toFixed(1) + "B";
}}

function cell(text, className) {{
  const node = document.createElement("td");
  if (className) node.className = className;
  node.textContent = text;
  return node;
}}

function timelineLabel(status) {{
  if (status === "worst") return "Worst tenth";
  if (status === "best") return "Best tenth";
  if (status === "moved") return "High-mover";
  if (status === "predicted") return "High-mover";
  return "";
}}

function visible(row) {{
  if (sectorFilter !== "All" && row.sector !== sectorFilter) return false;
  if (venueFilter !== "All" && row.venue !== venueFilter) return false;
  return true;
}}

function fillSelect(select, values, current) {{
  select.replaceChildren();
  for (const value of values) {{
    const option = document.createElement("option");
    option.value = value;
    option.textContent = value;
    select.appendChild(option);
  }}
  select.value = values.indexOf(current) === -1 ? values[0] : current;
}}

function emptyRow(body, columns, text) {{
  const tr = document.createElement("tr");
  const td = cell(text, "");
  td.colSpan = columns;
  tr.appendChild(td);
  body.appendChild(tr);
}}

// === ROSTER ===
function renderRoster() {{
  const block = DATA.by_quarter[quarter];
  const body = document.getElementById("roster");
  body.replaceChildren();
  const rows = (block.roster || []).filter(visible);
  if (!rows.length) {{
    emptyRow(body, 8, "No high-movers for this filter.");
    return;
  }}
  for (const row of rows) {{
    const tr = document.createElement("tr");
    tr.className = "pick";
    tr.tabIndex = 0;
    if (row.ticker === selectedTicker) tr.classList.add("on");
    tr.appendChild(cell(String(row.rank), "num"));
    tr.appendChild(cell(row.ticker, ""));
    tr.appendChild(cell(row.sector, ""));
    tr.appendChild(cell(row.venue, ""));
    tr.appendChild(cell(cap(row.market_cap), "num"));
    tr.appendChild(cell(money(row.price), "num"));
    tr.appendChild(cell(row.score.toFixed(3), "num"));
    tr.appendChild(cell(pct(row.return), "num"));
    const open = () => showStock(row);
    tr.addEventListener("click", open);
    tr.addEventListener("keydown", (event) => {{
      if (event.key === "Enter" || event.key === " ") {{
        event.preventDefault();
        open();
      }}
    }});
    body.appendChild(tr);
  }}
}}

function tailRows(rows, ascending) {{
  const known = (rows || []).filter((row) => row.return !== null && row.return !== undefined && visible(row));
  known.sort((left, right) => {{
    if (left.return !== right.return) return ascending ? left.return - right.return : right.return - left.return;
    return left.ticker < right.ticker ? -1 : 1;
  }});
  return known.slice(0, 10);
}}

function fillTails(bodyId, rows) {{
  const body = document.getElementById(bodyId);
  body.replaceChildren();
  const shown = rows || [];
  if (!shown.length) {{
    emptyRow(body, 4, DATA.by_quarter[quarter].complete ? "No names with a return for this filter." : "Returns for this quarter are not finished.");
    return;
  }}
  for (const row of shown) {{
    const tr = document.createElement("tr");
    tr.className = "pick";
    tr.tabIndex = 0;
    tr.appendChild(cell(row.ticker, ""));
    tr.appendChild(cell(String(row.rank), "num"));
    tr.appendChild(cell(row.sector, ""));
    tr.appendChild(cell(pct(row.return), "num"));
    const open = () => {{
      const match = (DATA.by_quarter[quarter].roster || []).find((item) => item.ticker === row.ticker);
      if (match) showStock(match);
    }};
    tr.addEventListener("click", open);
    tr.addEventListener("keydown", (event) => {{
      if (event.key === "Enter" || event.key === " ") {{
        event.preventDefault();
        open();
      }}
    }});
    body.appendChild(tr);
  }}
}}

function renderBands() {{
  const block = DATA.by_quarter[quarter];
  const body = document.getElementById("bands");
  body.replaceChildren();
  const bands = block.bands || [];
  if (!bands.length) {{
    emptyRow(body, 6, "No score bands for this quarter.");
    return;
  }}
  if (!bands.some((row) => row.band === selectedBand)) selectedBand = bands[bands.length - 1].band;
  for (const row of bands) {{
    const tr = document.createElement("tr");
    tr.className = "band";
    tr.tabIndex = 0;
    if (row.band === selectedBand) tr.classList.add("on");
    tr.appendChild(cell(String(row.band), "num"));
    tr.appendChild(cell(String(row.n), "num"));
    tr.appendChild(cell(String(row.high_mover_n), "num"));
    tr.appendChild(cell(pct(row.median_return), "num"));
    tr.appendChild(cell(pct(row.median_abs_return), "num"));
    tr.appendChild(cell(pct(row.large_move), "num"));
    const open = () => {{
      selectedBand = row.band;
      renderBands();
      renderBandTails();
    }};
    tr.addEventListener("click", open);
    tr.addEventListener("keydown", (event) => {{
      if (event.key === "Enter" || event.key === " ") {{
        event.preventDefault();
        open();
      }}
    }});
    body.appendChild(tr);
  }}
}}

function renderHighMoverTails() {{
  const members = (DATA.by_quarter[quarter].members || []).filter((row) => row.high_mover);
  fillTails("losers", tailRows(members, true));
  fillTails("gainers", tailRows(members, false));
}}

function renderBandTails() {{
  const bands = DATA.by_quarter[quarter].bands || [];
  const row = bands.find((item) => item.band === selectedBand);
  document.getElementById("band-title").textContent = row
    ? "Band " + row.band + " top losers and top gainers"
    : "Band tails";
  const members = (DATA.by_quarter[quarter].members || []).filter((item) => item.score_band === selectedBand);
  fillTails("band-losers", tailRows(members, true));
  fillTails("band-gainers", tailRows(members, false));
}}

function showStock(row) {{
  selectedTicker = row.ticker;
  renderRoster();
  const panel = document.getElementById("stock");
  panel.hidden = false;
  document.getElementById("stock-title").textContent = row.ticker + " · rank " + row.rank;
  const head = document.getElementById("timeline-head");
  const line = document.getElementById("timeline-body");
  head.replaceChildren();
  line.replaceChildren();
  for (const item of row.history) {{
    const th = document.createElement("th");
    th.textContent = item.quarter;
    head.appendChild(th);
    line.appendChild(cell(timelineLabel(item.status), item.status === "blank" ? "" : item.status));
  }}
  const predictedHead = document.createElement("th");
  predictedHead.textContent = "Predicted quarter";
  head.appendChild(predictedHead);
  line.appendChild(cell(row.predicted.quarter + " · High-mover", "predicted"));
  document.getElementById("analyze-status").textContent = "";
  const result = document.getElementById("analyze-result");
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

function runAnalyze(ticker, label) {{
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
    body: JSON.stringify({{ ticker: ticker, quarter: label }}),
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
      status.textContent = "Analyze runs from the local report server. Start it with: uv run python -m research.high_mover_report_v4 --serve";
    }});
}}

function render(nextQuarter) {{
  quarter = nextQuarter;
  const block = DATA.by_quarter[quarter];
  document.getElementById("universe").textContent =
    block.high_mover_n + " high-movers among " + block.universe_n +
    " mid-large names (" + block.nyse_n + " NYSE, " + block.nasdaq_n + " Nasdaq).";
  if (block.complete) {{
    document.getElementById("outcome").textContent =
      "High-mover median return " + pct(block.high_mover_median_return) +
      ", against " + pct(block.other_median_return) + " for the other mid-large names. " +
      pct(block.high_mover_large_move) + " of high-movers moved at least 20%, against " +
      pct(block.other_large_move) + ".";
    document.getElementById("tail-note").textContent =
      "These are the lowest and highest returns among the high-movers. The return runs from TimePoint A to quarter-end.";
  }} else {{
    document.getElementById("outcome").textContent = "This quarter has not finished, so realized gainers and losers are not shown.";
    document.getElementById("tail-note").textContent = "Returns for this quarter are not finished.";
  }}
  const sectors = ["All"].concat(block.sectors || []);
  fillSelect(document.getElementById("sector-filter"), sectors, sectorFilter);
  sectorFilter = document.getElementById("sector-filter").value;
  fillSelect(document.getElementById("venue-filter"), ["All", "NYSE", "Nasdaq"], venueFilter);
  venueFilter = document.getElementById("venue-filter").value;
  selectedTicker = "";
  document.getElementById("stock").hidden = true;
  selectedBand = 10;
  renderRoster();
  renderHighMoverTails();
  renderBands();
  renderBandTails();
}}

// === INIT ===
const select = document.getElementById("quarter");
for (const label of DATA.quarters) {{
  const option = document.createElement("option");
  option.value = label;
  option.textContent = label;
  select.appendChild(option);
}}
select.addEventListener("change", () => render(select.value));
document.getElementById("sector-filter").addEventListener("change", (event) => {{
  sectorFilter = event.target.value;
  renderRoster();
  renderHighMoverTails();
  renderBandTails();
}});
document.getElementById("venue-filter").addEventListener("change", (event) => {{
  venueFilter = event.target.value;
  renderRoster();
  renderHighMoverTails();
  renderBandTails();
}});
if (DATA.quarters.length) {{
  select.value = DATA.quarters[DATA.quarters.length - 1];
  render(select.value);
}}
document.getElementById("footer").textContent =
  "Generated " + (DATA.generated || "unknown") +
  ". Universe: fresh NYSE and Nasdaq names with a market cap of at least $2 billion. " +
  "The exchange list is the current SEC file. Scores are the saved champion. The page does not refit.";
</script>
</body>
</html>
"""


def quarters_needed(available: set[str]) -> list[str]:
    """Display quarters that have rows, plus four priors for each timeline."""
    display = [quarter for quarter in DISPLAY_QUARTERS if quarter in available]
    needed = set(display)
    for quarter in display:
        needed.update(prior_quarter_labels(quarter, HISTORY_QUARTERS))
    return [quarter for quarter in sorted(needed, key=quarter_id) if quarter in available]


def build_report(
    *,
    champion_path: Path = CHAMPION,
    out_path: Path = OUT,
    as_of: date | None = None,
) -> Path:
    """Score the fresh quarters, keep the mid-large universe, and write the HTML."""
    from signal4orge.data.frame import load_frame
    from signal4orge.serialization import load_object

    today = as_of or date.today()
    sectors = load_sectors(SECTORS)
    exchanges = load_exchanges(EXCHANGES)
    frame = load_frame()
    fresh = frame.loc[frame["fresh_at_a"].fillna(False)].copy()
    available = {quarter_label(int(value)) for value in fresh["now_q"].dropna().unique()}
    if Q4_PANEL.is_file():
        available.add(Q4_QUARTER)
    needed = quarters_needed(available)
    if not needed:
        raise SystemExit("No fresh rows in the display quarters. Rebuild the derived frame before running this report.")
    artifact = load_object(champion_path)
    missing = [key for key in ("model", "iso", "features") if key not in artifact]
    if missing:
        raise SystemExit(f"Champion file is missing {', '.join(missing)}.")
    features = tuple(artifact["features"])
    scored: dict[str, pd.DataFrame] = {}
    for quarter in needed:
        if quarter == Q4_QUARTER:
            continue
        rows = score_quarter(fresh, artifact["model"], artifact["iso"], features, quarter)
        scored[quarter] = rows
        print(f"{quarter}: {len(rows)} fresh")
    q4 = score_nowcast_file(Q4_PANEL, artifact["model"], artifact["iso"], features, Q4_QUARTER)
    if len(q4):
        scored[Q4_QUARTER] = q4
        print(f"{Q4_QUARTER}: {len(q4)} fresh from {Q4_PANEL.name}")
    if Q3_QUARTER in scored:
        rebuilt = rebuild_q3_returns(scored[Q3_QUARTER], RAW_Q3_BARS, BARS, Q3_HORIZON)
        stored = pd.to_numeric(scored[Q3_QUARTER]["forward_return"], errors="coerce")
        scored[Q3_QUARTER]["forward_return"] = rebuilt.where(rebuilt.notna(), stored).to_numpy()
        filled = int(pd.to_numeric(scored[Q3_QUARTER]["forward_return"], errors="coerce").notna().sum())
        print(f"{Q3_QUARTER}: {filled} returns through {Q3_HORIZON.isoformat()}")
    payload = build_payload(scored, exchanges, sectors, as_of=today, generated=today.isoformat())
    if not payload["quarters"]:
        raise SystemExit("None of the display quarters had mid-large NYSE or Nasdaq rows.")
    for quarter in payload["quarters"]:
        block = payload["by_quarter"][quarter]
        print(
            f"{quarter}: {block['universe_n']} mid-large, {block['high_mover_n']} high-movers, "
            f"complete={block['complete']}"
        )
    out_path.write_text(render_html(payload), encoding="utf-8")
    print(f"wrote {out_path}")
    return out_path


def serve_report(html_path: Path, port: int = SERVE_PORT) -> None:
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
    parser = argparse.ArgumentParser(description="Write research/high_mover_report_v4.html for mid-large NYSE and Nasdaq names.")
    parser.add_argument("--serve", action="store_true", help="Write the HTML and serve it on this machine only.")
    parser.add_argument("--port", type=int, default=SERVE_PORT)
    args = parser.parse_args(argv)
    path = build_report()
    if args.serve:
        serve_report(path, args.port)


if __name__ == "__main__":
    main()
