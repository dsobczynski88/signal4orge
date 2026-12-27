"""Build the v5 goldmine report for mid-large NYSE and Nasdaq names.

The page is one self-contained HTML file. The universe is fresh names with a
market cap of at least $2 billion at TimePoint A and a current SEC listing of
NYSE or Nasdaq. The score is the goldmine model's chance of a top-10% return
inside that universe. A name is flagged when its score is in the highest tenth
of that mid-large quarter.

The first view is every flagged name, highest score first. The second view is
last quarter's top-gainer hit rate inside each score band. Band 10 is the
highest score.

Historical display quarters use the walk-forward scores. The live quarter is
scored with the saved goldmine report model. The exchange list is today's SEC
file.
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
)
from research.midlarge_return_rank import CAP_FLOOR, LISTINGS, assign_bands
from research.reports.goldmine.study import (
    MODEL_PATH,
    fit_before,
    prepare_training_frame,
    score_rows,
)
from signal4orge.serialization import load_object

REPO = Path(__file__).resolve().parents[3]
STUDY_DIR = Path(__file__).resolve().parent
OUT = STUDY_DIR / "goldmine_report_v5.html"
WALK_FORWARD = STUDY_DIR / "scored.csv"
SERVE_PORT = 8767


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


def goldmine_universe(scored: pd.DataFrame, exchanges: pd.DataFrame, sectors: pd.DataFrame) -> pd.DataFrame:
    """NYSE and Nasdaq names worth at least $2 billion, ranked inside that set.

    Rank 1 is the highest score. A goldmine flag is a score above the 90th
    percentile of this quarter's mid-large scores. Score band 10 is the
    highest score band. Return band 1 is the worst realized return, and it is
    filled only for names that have a return.
    """
    columns = [
        "ticker",
        "score",
        "rank",
        "goldmine",
        "score_band",
        "return_band",
        "forward_return",
        "top_gainer",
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
    kept["goldmine"] = flag_worst_tenth(kept["score"]).to_numpy()
    if len(kept) >= 10:
        kept["score_band"] = assign_bands(kept["score"]).to_numpy()
    else:
        kept["score_band"] = pd.NA
    returns = pd.to_numeric(kept["forward_return"], errors="coerce") if "forward_return" in kept.columns else pd.Series(np.nan, index=kept.index)
    kept["forward_return"] = returns
    kept["return_band"] = pd.NA
    kept["top_gainer"] = False
    known = returns.notna()
    if int(known.sum()) >= 10:
        kept.loc[known, "return_band"] = assign_bands(returns.loc[known]).to_numpy()
        pct = returns.loc[known].rank(pct=True, method="average")
        kept.loc[known, "top_gainer"] = (pct >= 0.90).to_numpy()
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
    """A quarter can show last-quarter results when it has ended and enough returns are known."""
    if rows.empty:
        return False
    if quarter_end(quarter_id(quarter)) >= as_of:
        return False
    known = pd.to_numeric(rows["forward_return"], errors="coerce").notna()
    return int(known.sum()) >= MIN_COMPLETE_ROWS


def history_status(row: pd.Series | None, complete: bool) -> str:
    """How a past quarter should be painted for a flagged goldmine name.

    Best means the name was flagged and finished in the top return tenth.
    Missed means it was flagged and finished outside that tenth.
    """
    if row is None or not complete or "goldmine" not in row.index:
        return "blank"
    if not bool(row["goldmine"]) or pd.isna(row["goldmine"]):
        return "blank"
    if "top_gainer" in row.index and bool(row["top_gainer"]):
        return "best"
    if "return_band" in row.index and pd.notna(row["return_band"]) and int(row["return_band"]) == 10:
        return "best"
    return "missed"


def _finite(value: object) -> float | None:
    number = pd.to_numeric(value, errors="coerce")
    if pd.isna(number):
        return None
    return float(number)


def gainer_distribution(universe: pd.DataFrame, complete: bool) -> list[dict]:
    """Hit rate of last quarter's top gainers inside each score band.

    A top gainer is a realized return in the top 10% of that quarter's $2
    billion universe. Top gainer share is the band's top-gainer count divided
    by the number of tickers in that band.
    """
    if universe.empty or not complete or universe["score_band"].isna().all():
        return []
    gainers = universe.loc[universe["top_gainer"].astype(bool)]
    rows = []
    bands = sorted({int(value) for value in universe["score_band"].dropna()})
    for band in bands:
        in_band = universe["score_band"] == band
        tickers = int(in_band.sum())
        landed = int((gainers["score_band"] == band).sum())
        rows.append(
            {
                "band": band,
                "gainers_in_band": landed,
                "tickers_in_band": tickers,
                "share": None if tickers == 0 else float(landed / tickers),
            }
        )
    return rows


def goldmine_roster(
    quarter: str,
    universes: dict[str, pd.DataFrame],
    complete: dict[str, bool],
) -> list[dict]:
    """Flagged goldmine names in `quarter`, highest score first, with the four prior quarters."""
    current = universes.get(quarter, pd.DataFrame())
    if current.empty:
        return []
    flagged = current.loc[current["goldmine"].astype(bool)].sort_values(["rank", "ticker"], kind="mergesort")
    priors = list(reversed(prior_quarter_labels(quarter, HISTORY_QUARTERS)))
    lookups = {}
    for label in priors:
        prior = universes.get(label, pd.DataFrame())
        lookups[label] = {} if prior.empty else {str(row.ticker): row for row in prior.itertuples(index=False)}
    roster = []
    for record in flagged.itertuples(index=False):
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
    """Counts and, when the quarter has finished, the flagged outcome rates."""
    flagged = universe.loc[universe["goldmine"].astype(bool)] if len(universe) else universe
    summary = {
        "universe_n": int(len(universe)),
        "goldmine_n": int(len(flagged)),
        "nyse_n": int((universe["exchange"] == "NYSE").sum()) if len(universe) else 0,
        "nasdaq_n": int((universe["exchange"] == "Nasdaq").sum()) if len(universe) else 0,
        "complete": bool(complete),
        "goldmine_median_return": None,
        "other_median_return": None,
        "goldmine_hit": None,
    }
    if not complete or universe.empty:
        return summary
    flag_ret = pd.to_numeric(flagged["forward_return"], errors="coerce").dropna()
    other_ret = pd.to_numeric(universe.loc[~universe["goldmine"].astype(bool), "forward_return"], errors="coerce").dropna()
    if len(flag_ret):
        summary["goldmine_median_return"] = float(flag_ret.median())
        summary["goldmine_hit"] = float(flagged.loc[flagged["forward_return"].notna(), "top_gainer"].mean())
    if len(other_ret):
        summary["other_median_return"] = float(other_ret.median())
    return summary


def last_quarter_block(
    quarter: str,
    universes: dict[str, pd.DataFrame],
    complete: dict[str, bool],
) -> dict:
    """Last quarter's top-gainer distribution for the selected prediction quarter."""
    prior = prior_quarter_labels(quarter, 1)[0]
    universe = universes.get(prior, pd.DataFrame())
    finished = bool(complete.get(prior, False))
    return {
        "quarter": prior,
        "complete": finished,
        "bands": gainer_distribution(universe, finished),
        "gainers_total": int(universe["top_gainer"].astype(bool).sum()) if finished and len(universe) else 0,
    }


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
        quarter: goldmine_universe(rows, exchanges, sectors)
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
        sectors_present = sorted({str(value) for value in universe["sector"]})
        by_quarter[quarter] = {
            **quarter_summary(universe, finished),
            "sectors": sectors_present,
            "roster": goldmine_roster(quarter, universes, complete),
            "last_quarter": last_quarter_block(quarter, universes, complete),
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
<title>signal4orge: Quarterly goldmining results</title>
<style>
  :root {{
    --ink: #1c1917;
    --muted: #57534e;
    --line: #e7e5e4;
    --paper: #f7f4ef;
    --card: #fff;
    --best: #bbf7d0;
    --best-ink: #14532d;
    --missed: #fde68a;
    --missed-ink: #713f12;
    --focus: #9a3412;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; color: var(--ink); background: var(--paper); font: 15px/1.45 Georgia, "Times New Roman", serif; }}
  main {{ max-width: 1180px; margin: 0 auto; padding: 28px 22px 64px; }}
  h1 {{ font-size: 28px; line-height: 1.15; margin: 0 0 6px; }}
  h2 {{ font-size: 18px; margin: 28px 0 8px; }}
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
  .band-scroll {{ max-height: 360px; }}
  tr.pick {{ cursor: pointer; }}
  tr.pick:hover, tr.on {{ background: #fde8e4; }}
  td.best {{ background: var(--best); color: var(--best-ink); font-weight: 600; }}
  td.missed {{ background: var(--missed); color: var(--missed-ink); font-weight: 600; }}
  td.predicted {{ background: #fff; color: var(--ink); }}
  button.analyze {{ font: 14px/1.2 "Segoe UI", sans-serif; background: var(--ink); color: var(--paper); border: 0; padding: 8px 14px; cursor: pointer; }}
  button.analyze:disabled {{ opacity: 0.55; cursor: wait; }}
  button.analyze:focus-visible, select:focus-visible, tr.pick:focus-visible {{ outline: 2px solid var(--focus); outline-offset: 2px; }}
  #analyze-result {{ background: var(--card); border: 1px solid var(--line); padding: 12px 14px; margin-top: 8px; }}
</style>
</head>
<body>
<main>
<p class="kicker">Goldmine report · mid-large NYSE and Nasdaq · $2 billion</p>
<h1>signal4orge: Quarterly goldmining results</h1>
<p>This page keeps NYSE and Nasdaq names with a market cap of at least $2 billion at TimePoint A. The model is a histogram gradient-boosting tree with an isotonic calibration, fit to a goldmine label: a return in the top 10% of that quarter's $2 billion universe. The inputs are the 39 B4 columns and one-hot sector. Score is the predicted chance of that top-10% finish. A higher score is a stronger goldmine candidate. Rank 1 is the highest score. A name is flagged when its score is in the highest tenth of this mid-large quarter. TimePoint A is the later of the quarter start and the filing date. The list below is every flagged name. The sector and exchange filters hide rows without renumbering that rank. Last price is the as-traded close on or before TimePoint A. Click a name for the four quarters before the one you picked. Green means the name was flagged and finished in the top return tenth. Yellow means it was flagged and finished outside that tenth. A blank cell was not flagged, or the result is not known yet. The predicted quarter stays black on white.</p>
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

<h2>Last quarter's results: Top Gainers Distribution</h2>
<p class="note" id="last-note">A top gainer is a realized return in the top 10% of last quarter's $2 billion universe. Band 10 is the highest goldmine score. Top gainer share is the number of top gainers in that band divided by the number of tickers in that band.</p>
<div class="band-scroll">
<table>
  <thead><tr><th class="num">Band</th><th class="num">Top gainers in band</th><th class="num">Total tickers in band</th><th class="num">Top gainer share</th></tr></thead>
  <tbody id="gainers"></tbody>
</table>
</div>

<p class="note" id="footer"></p>
</main>
<script id="payload" type="application/json">{blob}</script>
<script>
const DATA = JSON.parse(document.getElementById("payload").textContent);

let quarter = "";
let sectorFilter = "All";
let venueFilter = "All";
let selectedTicker = "";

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
  if (status === "best") return "Top tenth";
  if (status === "missed") return "Flagged";
  if (status === "predicted") return "Goldmine";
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

function renderRoster() {{
  const block = DATA.by_quarter[quarter];
  const body = document.getElementById("roster");
  body.replaceChildren();
  const rows = (block.roster || []).filter(visible);
  if (!rows.length) {{
    emptyRow(body, 8, "No goldmine flags for this filter.");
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

function renderGainers() {{
  const last = DATA.by_quarter[quarter].last_quarter || {{}};
  const body = document.getElementById("gainers");
  const note = document.getElementById("last-note");
  body.replaceChildren();
  if (!last.complete) {{
    note.textContent = (last.quarter || "Last quarter") + " does not have finished returns yet, so the top-gainer distribution is not shown.";
    emptyRow(body, 4, "Last quarter's returns are not finished.");
    return;
  }}
  note.textContent = "Last quarter is " + last.quarter + ". A top gainer is a realized return in the top 10% of that quarter's $2 billion universe. Band 10 is the highest goldmine score. Top gainer share is the number of top gainers in that band divided by the number of tickers in that band.";
  const bands = last.bands || [];
  if (!bands.length) {{
    emptyRow(body, 4, "No score bands for last quarter.");
    return;
  }}
  for (const row of bands) {{
    const tr = document.createElement("tr");
    tr.appendChild(cell(String(row.band), "num"));
    tr.appendChild(cell(String(row.gainers_in_band), "num"));
    tr.appendChild(cell(String(row.tickers_in_band), "num"));
    tr.appendChild(cell(pct(row.share), "num"));
    body.appendChild(tr);
  }}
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
  line.appendChild(cell(row.predicted.quarter + " · Goldmine", "predicted"));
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
      status.textContent = "Analyze runs from the local report server. Start it with: uv run python -m research.reports.goldmine.report_v5 --serve";
    }});
}}

function render(nextQuarter) {{
  quarter = nextQuarter;
  const block = DATA.by_quarter[quarter];
  document.getElementById("universe").textContent =
    block.goldmine_n + " goldmine flags among " + block.universe_n +
    " mid-large names (" + block.nyse_n + " NYSE, " + block.nasdaq_n + " Nasdaq).";
  if (block.complete) {{
    document.getElementById("outcome").textContent =
      "Flagged median return " + pct(block.goldmine_median_return) +
      ", against " + pct(block.other_median_return) + " for the other mid-large names. " +
      pct(block.goldmine_hit) + " of flagged names finished in the top return tenth.";
  }} else {{
    document.getElementById("outcome").textContent = "This quarter has not finished, so realized returns are not shown.";
  }}
  const sectors = ["All"].concat(block.sectors || []);
  fillSelect(document.getElementById("sector-filter"), sectors, sectorFilter);
  sectorFilter = document.getElementById("sector-filter").value;
  fillSelect(document.getElementById("venue-filter"), ["All", "NYSE", "Nasdaq"], venueFilter);
  venueFilter = document.getElementById("venue-filter").value;
  selectedTicker = "";
  document.getElementById("stock").hidden = true;
  renderRoster();
  renderGainers();
}}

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
}});
document.getElementById("venue-filter").addEventListener("change", (event) => {{
  venueFilter = event.target.value;
  renderRoster();
}});
if (DATA.quarters.length) {{
  select.value = DATA.quarters[DATA.quarters.length - 1];
  render(select.value);
}}
document.getElementById("footer").textContent =
  "Generated " + (DATA.generated || "unknown") +
  ". Universe: fresh NYSE and Nasdaq names with a market cap of at least $2 billion. " +
  "The exchange list is the current SEC file. Historical quarters use walk-forward goldmine scores. The live quarter uses the saved goldmine model.";
</script>
</body>
</html>
"""


def quarters_needed(available: set[str]) -> list[str]:
    """Display quarters that have rows, plus four priors for each timeline and last-quarter table."""
    display = [quarter for quarter in DISPLAY_QUARTERS if quarter in available]
    needed = set(display)
    for quarter in display:
        needed.update(prior_quarter_labels(quarter, HISTORY_QUARTERS))
        needed.update(prior_quarter_labels(quarter, 1))
    return [quarter for quarter in sorted(needed, key=quarter_id) if quarter in available]


def _walk_forward_scores() -> pd.DataFrame:
    if not WALK_FORWARD.is_file():
        raise SystemExit(f"Missing {WALK_FORWARD}. Run: uv run python -m research.reports.goldmine.study")
    scored = pd.read_csv(WALK_FORWARD)
    scored["ticker"] = scored["ticker"].map(canon)
    return scored


def _attach_walk_forward(rows: pd.DataFrame, walk: pd.DataFrame, quarter: str) -> pd.DataFrame:
    scores = walk.loc[walk["quarter"] == quarter, ["ticker", "score"]].drop_duplicates("ticker")
    out = rows.copy()
    out["ticker"] = out["ticker"].map(canon)
    merged = out.drop(columns=["score"], errors="ignore").merge(scores, on="ticker", how="inner")
    return merged


def build_report(
    *,
    model_path: Path = MODEL_PATH,
    out_path: Path = OUT,
    as_of: date | None = None,
) -> Path:
    """Score the display quarters, keep the mid-large universe, and write the HTML."""
    from signal4orge.data.frame import load_frame

    today = as_of or date.today()
    sectors = load_sectors(SECTORS)
    exchanges = load_exchanges(EXCHANGES)
    frame = load_frame()
    walk = _walk_forward_scores()
    artifact = load_object(model_path)
    missing = [key for key in ("model", "iso", "features", "sector_columns") if key not in artifact]
    if missing:
        raise SystemExit(f"Goldmine model file is missing {', '.join(missing)}.")
    available = {quarter_label(int(value)) for value in frame["now_q"].dropna().unique()}
    available.update(walk["quarter"].astype(str).unique())
    if Q4_PANEL.is_file():
        available.add(Q4_QUARTER)
    needed = quarters_needed(available)
    if not needed:
        raise SystemExit("No rows in the display quarters. Rebuild the derived frame before running this report.")

    q3_artifact = None
    scored: dict[str, pd.DataFrame] = {}
    walk_quarters = set(walk["quarter"].astype(str))
    for quarter in needed:
        if quarter == Q4_QUARTER:
            continue
        fresh = frame.loc[frame["fresh_at_a"].fillna(False)].copy()
        rows = fresh.loc[fresh["now_q"] == quarter_id(quarter)].copy()
        if quarter in walk_quarters:
            scored[quarter] = _attach_walk_forward(rows, walk, quarter)
            print(f"{quarter}: {len(scored[quarter])} walk-forward scores")
            continue
        if q3_artifact is None:
            universe, spec, sector_names, _features = prepare_training_frame()
            q3_artifact = fit_before(universe, spec, sector_names, quarter)
            print(f"fit through {q3_artifact['train_through']} to score {quarter}")
        scored[quarter] = score_rows(rows, q3_artifact)
        print(f"{quarter}: {len(scored[quarter])} scored with a fit through {q3_artifact['train_through']}")

    if Q4_PANEL.is_file():
        panel = pd.read_parquet(Q4_PANEL)
        if "fresh_at_a" in panel.columns:
            panel = panel.loc[panel["fresh_at_a"].fillna(False)].copy()
        q4 = score_rows(panel, artifact)
        if len(q4):
            scored[Q4_QUARTER] = q4
            print(f"{Q4_QUARTER}: {len(q4)} fresh from {Q4_PANEL.name}")

    if Q3_QUARTER in scored:
        rebuilt = rebuild_q3_returns(scored[Q3_QUARTER], RAW_Q3_BARS, BARS, Q3_HORIZON)
        stored = pd.to_numeric(scored[Q3_QUARTER]["forward_return"], errors="coerce") if "forward_return" in scored[Q3_QUARTER].columns else pd.Series(np.nan, index=scored[Q3_QUARTER].index)
        scored[Q3_QUARTER]["forward_return"] = rebuilt.where(rebuilt.notna(), stored).to_numpy()
        filled = int(pd.to_numeric(scored[Q3_QUARTER]["forward_return"], errors="coerce").notna().sum())
        print(f"{Q3_QUARTER}: {filled} returns through {Q3_HORIZON.isoformat()}")

    payload = build_payload(scored, exchanges, sectors, as_of=today, generated=today.isoformat())
    if not payload["quarters"]:
        raise SystemExit("None of the display quarters had mid-large NYSE or Nasdaq rows.")
    for quarter in payload["quarters"]:
        block = payload["by_quarter"][quarter]
        last = block["last_quarter"]
        print(
            f"{quarter}: {block['universe_n']} mid-large, {block['goldmine_n']} goldmine flags, "
            f"complete={block['complete']}, last={last['quarter']} complete={last['complete']}"
        )
    out_path.write_text(render_html(payload), encoding="utf-8")
    print(f"wrote {out_path}")
    return out_path


def serve_report(html_path: Path, port: int = SERVE_PORT) -> None:
    """Serve the report on localhost and answer Analyze without sending either API key."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from research.agents.pipeline import analyze_goldmine_request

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
            status, payload = analyze_goldmine_request(body, cache)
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
    parser = argparse.ArgumentParser(description="Write research/reports/goldmine/goldmine_report_v5.html.")
    parser.add_argument("--serve", action="store_true", help="Write the HTML and serve it on this machine only.")
    parser.add_argument("--port", type=int, default=SERVE_PORT)
    args = parser.parse_args(argv)
    path = build_report()
    if args.serve:
        serve_report(path, args.port)


if __name__ == "__main__":
    main()
