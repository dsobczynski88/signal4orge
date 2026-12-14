"""Build the two-page landmine HTML report from the champion and the Q3 score file.

Holdings are the State Street Select Sector SPDR top 10 as of 11 Dec 2026
(published weights, via stockanalysis.com / Finnhub, checked 14 Dec 2026).
The same list is applied to every quarter. The champion is not refit.
"""

from __future__ import annotations

import html
from pathlib import Path

import pandas as pd

from signal4orge.data.frame import load_frame
from signal4orge.model.spec import ModelSpec, flag_riskiest_fifth, predict, quarter_index
from signal4orge.serialization import load_object

REPO = Path(__file__).resolve().parents[1]
SCORES = REPO / "data" / "scores" / "2026Q3.csv"
SECTORS = Path(r"C:\Users\dsobc\Desktop\signalforge3\notebooks\_yahoo_sector_cache.csv")
CHAMPION = REPO / "models" / "champion" / "model.joblib"
OUT = REPO / "research" / "landmine_report.html"

# ticker, name, weight as a fraction of the ETF. Top 10 lines as of 11 Dec 2026.
HOLDINGS: dict[str, tuple[str, list[tuple[str, str, float]]]] = {
    "XLC": (
        "Communication Services",
        [
            ("META", "Meta Platforms", 0.2190),
            ("GOOGL", "Alphabet Class A", 0.0948),
            ("GOOG", "Alphabet Class C", 0.0756),
            ("APP", "AppLovin", 0.0683),
            ("DIS", "Walt Disney", 0.0587),
            ("TTWO", "Take-Two Interactive", 0.0510),
            ("CMCSA", "Comcast", 0.0498),
            ("VZ", "Verizon", 0.0447),
            ("T", "AT&T", 0.0416),
            ("TMUS", "T-Mobile", 0.0414),
        ],
    ),
    "XLY": (
        "Consumer Discretionary",
        [
            ("AMZN", "Amazon", 0.2234),
            ("TSLA", "Tesla", 0.1639),
            ("HD", "Home Depot", 0.0575),
            ("MCD", "McDonald's", 0.0489),
            ("TJX", "TJX", 0.0392),
            ("LOW", "Lowe's", 0.0337),
            ("SBUX", "Starbucks", 0.0308),
            ("BKNG", "Booking", 0.0307),
            ("MAR", "Marriott", 0.0235),
            ("RCL", "Royal Caribbean", 0.0216),
        ],
    ),
    "XLP": (
        "Consumer Staples",
        [
            ("WMT", "Walmart", 0.1128),
            ("COST", "Costco", 0.0948),
            ("PG", "Procter & Gamble", 0.0820),
            ("KO", "Coca-Cola", 0.0744),
            ("PM", "Philip Morris", 0.0570),
            ("MO", "Altria", 0.0457),
            ("CL", "Colgate-Palmolive", 0.0452),
            ("TGT", "Target", 0.0429),
            ("MDLZ", "Mondelez", 0.0426),
            ("PEP", "PepsiCo", 0.0403),
        ],
    ),
    "XLE": (
        "Energy",
        [
            ("XOM", "Exxon Mobil", 0.2363),
            ("CVX", "Chevron", 0.1840),
            ("COP", "ConocoPhillips", 0.0724),
            ("WMB", "Williams", 0.0455),
            ("PSX", "Phillips 66", 0.0451),
            ("MPC", "Marathon Petroleum", 0.0433),
            ("VLO", "Valero", 0.0425),
            ("EOG", "EOG Resources", 0.0411),
            ("SLB", "SLB", 0.0366),
            ("TRGP", "Targa Resources", 0.0349),
        ],
    ),
    "XLF": (
        "Financials",
        [
            ("BRK-B", "Berkshire Hathaway", 0.1364),
            ("JPM", "JPMorgan Chase", 0.1052),
            ("V", "Visa", 0.0956),
            ("MA", "Mastercard", 0.0699),
            ("BAC", "Bank of America", 0.0385),
            ("GS", "Goldman Sachs", 0.0302),
            ("WFC", "Wells Fargo", 0.0299),
            ("MS", "Morgan Stanley", 0.0253),
            ("C", "Citigroup", 0.0236),
            ("AXP", "American Express", 0.0207),
        ],
    ),
    "XLV": (
        "Health Care",
        [
            ("LLY", "Eli Lilly", 0.1692),
            ("JNJ", "Johnson & Johnson", 0.0958),
            ("ABBV", "AbbVie", 0.0790),
            ("MRK", "Merck", 0.0528),
            ("UNH", "UnitedHealth", 0.0472),
            ("AMGN", "Amgen", 0.0393),
            ("TMO", "Thermo Fisher", 0.0382),
            ("GILD", "Gilead", 0.0317),
            ("ABT", "Abbott", 0.0277),
            ("PFE", "Pfizer", 0.0244),
        ],
    ),
    "XLI": (
        "Industrials",
        [
            ("GE", "GE Aerospace", 0.0691),
            ("RTX", "RTX", 0.0534),
            ("CAT", "Caterpillar", 0.0469),
            ("GEV", "GE Vernova", 0.0351),
            ("UNP", "Union Pacific", 0.0328),
            ("DE", "Deere", 0.0304),
            ("BA", "Boeing", 0.0243),
            ("ETN", "Eaton", 0.0239),
            ("LMT", "Lockheed Martin", 0.0239),
            ("ADP", "ADP", 0.0238),
        ],
    ),
    "XLB": (
        "Materials",
        [
            ("LIN", "Linde", 0.1341),
            ("NEM", "Newmont", 0.0657),
            ("VMC", "Vulcan Materials", 0.0560),
            ("ECL", "Ecolab", 0.0540),
            ("MLM", "Martin Marietta", 0.0537),
            ("SHW", "Sherwin-Williams", 0.0533),
            ("CRH", "CRH", 0.0491),
            ("APD", "Air Products", 0.0484),
            ("NUE", "Nucor", 0.0473),
            ("PPG", "PPG", 0.0427),
        ],
    ),
    "XLRE": (
        "Real Estate",
        [
            ("WELL", "Welltower", 0.1205),
            ("PLD", "Prologis", 0.0792),
            ("EQIX", "Equinix", 0.0647),
            ("AMT", "American Tower", 0.0586),
            ("PSA", "Public Storage", 0.0502),
            ("SPG", "Simon Property", 0.0499),
            ("VMRK", "Vivmark Residential", 0.0456),
            ("VTR", "Ventas", 0.0444),
            ("O", "Realty Income", 0.0438),
            ("CBRE", "CBRE", 0.0428),
        ],
    ),
    "XLK": (
        "Information Technology",
        [
            ("AAPL", "Apple", 0.1727),
            ("MSFT", "Microsoft", 0.1142),
            ("NVDA", "NVIDIA", 0.1078),
            ("AVGO", "Broadcom", 0.0583),
            ("AMD", "AMD", 0.0434),
            ("MU", "Micron", 0.0396),
            ("CSCO", "Cisco", 0.0328),
            ("PLTR", "Palantir", 0.0293),
            ("PANW", "Palo Alto Networks", 0.0254),
            ("INTC", "Intel", 0.0192),
        ],
    ),
    "XLU": (
        "Utilities",
        [
            ("NEE", "NextEra Energy", 0.1283),
            ("SO", "Southern Company", 0.0817),
            ("DUK", "Duke Energy", 0.0760),
            ("CEG", "Constellation Energy", 0.0572),
            ("AEP", "American Electric Power", 0.0507),
            ("D", "Dominion Energy", 0.0431),
            ("SRE", "Sempra", 0.0385),
            ("XEL", "Xcel Energy", 0.0362),
            ("ETR", "Entergy", 0.0360),
            ("EXC", "Exelon", 0.0346),
        ],
    ),
}

HISTORY = ("2025Q4", "2026Q1", "2026Q2", "2026Q3")
ALIASES = {"BRK.B": "BRK-B", "BRK/B": "BRK-B", "GOOGL": "GOOG"}


def canon(ticker: str) -> str:
    text = str(ticker).upper().strip()
    return ALIASES.get(text, text.replace(".", "-"))


def quarter_flags(frame: pd.DataFrame, model, iso, spec: ModelSpec, quarter: str) -> pd.DataFrame:
    rows = frame.loc[(frame["now_q"] == quarter_index(quarter)) & frame["fresh_at_a"].fillna(False)].copy()
    rows["score"] = predict(model, iso, spec, rows)
    rows["weak_flag"] = flag_riskiest_fifth(rows["score"]).to_numpy()
    rows["key"] = rows["ticker"].map(canon)
    grouped = rows.groupby("key", as_index=False).agg(score=("score", "max"), weak_flag=("weak_flag", "max"))
    return grouped.set_index("key")


def q3_flags(path: Path) -> pd.DataFrame:
    scores = pd.read_csv(path)
    scores["key"] = scores["ticker"].map(canon)
    scores["weak_flag"] = scores["weak_flag"].astype(str).str.lower().eq("true")
    grouped = scores.groupby("key", as_index=False).agg(
        score=("score", "max"), weak_flag=("weak_flag", "max"), rank=("rank", "min"), ticker=("ticker", "first")
    )
    return grouped.set_index("key")


def landmine(flags: pd.DataFrame, names: list[tuple[str, str, float]]) -> tuple[float, list[dict]]:
    rows = []
    total = 0.0
    for ticker, name, weight in names:
        key = canon(ticker)
        hit = flags.loc[key] if key in flags.index else None
        flagged = bool(hit["weak_flag"]) if hit is not None else False
        score = float(hit["score"]) if hit is not None else None
        if flagged:
            total += weight
        rows.append(
            {
                "ticker": ticker,
                "name": name,
                "weight": weight,
                "score": score,
                "flagged": flagged,
                "in_file": hit is not None,
            }
        )
    return total, rows


def main() -> None:
    artifact = load_object(CHAMPION)
    spec = ModelSpec(name="B4", features=tuple(artifact["features"]))
    frame = load_frame()
    by_quarter = {
        quarter: quarter_flags(frame, artifact["model"], artifact["iso"], spec, quarter)
        for quarter in HISTORY
        if quarter != "2026Q3"
    }
    by_quarter["2026Q3"] = q3_flags(SCORES)

    sectors = pd.read_csv(SECTORS)
    sectors["key"] = sectors["ticker"].map(canon)
    sector_map = sectors.drop_duplicates("key").set_index("key")["sector"].to_dict()

    board = []
    for etf, (label, names) in HOLDINGS.items():
        scores = {quarter: landmine(by_quarter[quarter], names)[0] for quarter in HISTORY}
        _, detail = landmine(by_quarter["2026Q3"], names)
        board.append({"etf": etf, "label": label, "scores": scores, "detail": detail})
    board.sort(key=lambda row: row["scores"]["2026Q3"], reverse=True)

    q3 = pd.read_csv(SCORES)
    q3["weak_flag"] = q3["weak_flag"].astype(str).str.lower().eq("true")
    top = q3.nsmallest(15, "rank").copy()
    top["sector"] = top["ticker"].map(canon).map(sector_map)

    OUT.write_text(render(board, top), encoding="utf-8")
    print(f"wrote {OUT}")
    for row in board:
        cells = "  ".join(f"{quarter}={row['scores'][quarter]:.3f}" for quarter in HISTORY)
        flagged = [item["ticker"] for item in row["detail"] if item["flagged"]]
        missing = [item["ticker"] for item in row["detail"] if not item["in_file"]]
        prior = []
        for quarter in HISTORY:
            if quarter == "2026Q3":
                continue
            _, detail = landmine(by_quarter[quarter], HOLDINGS[row["etf"]][1])
            names = [item["ticker"] for item in detail if item["flagged"]]
            if names:
                prior.append(f"{quarter}:{','.join(names)}")
        print(f"{row['etf']:4} {cells}  q3={flagged or '-'}  prior={prior or '-'}  missing={missing or '-'}")
    print(top[["rank", "ticker", "score", "sector"]].to_string(index=False))


def render(board: list[dict], top: pd.DataFrame) -> str:
    shift = _shift_sentence(board)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Landmine report, Q3 2026</title>
<style>
  body {{ font: 15px/1.45 Georgia, "Times New Roman", serif; color: #1c1917; background: #faf8f5; margin: 0; }}
  main {{ max-width: 760px; margin: 0 auto; padding: 28px 22px 48px; }}
  h1 {{ font-size: 28px; line-height: 1.15; margin: 0 0 6px; }}
  h2 {{ font-size: 18px; margin: 28px 0 8px; }}
  p {{ margin: 8px 0; }}
  .kicker {{ letter-spacing: 0.08em; text-transform: uppercase; font: 12px/1.2 "Segoe UI", sans-serif; color: #78716c; }}
  table {{ width: 100%; border-collapse: collapse; font: 13px/1.35 "Segoe UI", sans-serif; margin: 10px 0 4px; }}
  th {{ text-align: left; font-weight: 600; color: #44403c; border-bottom: 2px solid #1c1917; padding: 4px 6px; }}
  td {{ border-bottom: 1px solid #e7e5e4; padding: 4px 6px; vertical-align: top; }}
  .num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  .high {{ background: #fde8e4; }}
  .note {{ font: 13px/1.4 "Segoe UI", sans-serif; color: #44403c; }}
  ul {{ margin: 6px 0 0; padding-left: 18px; }}
</style>
</head>
<body>
<main>
<p class="kicker">Landmine report · 14 December 2026 · preliminary</p>
<h1>Where the model sees the weak spots</h1>
<p>A higher score means a larger chance of finishing in the worst 10% of the quarter. The weak flag is the riskiest fifth of that quarter. This note uses the saved champion, fit through Q1 2026. It does not refit, and it does not claim those flags came true.</p>

<h2>Sector ETFs</h2>
<p>Each score is the share of the ETF sitting in flagged names, using today's top 10 holdings. A holding counts only when the model flagged it. Names missing from that quarter add nothing. The holdings list is State Street's top 10 as of 11 December 2026, applied unchanged to every quarter, so this is today's large positions looked up in older scores.</p>
{etf_table(board)}
<p>{html.escape(shift)}</p>
<p class="note">Flagged holdings in Q3, and only those: {flagged_line(board)}</p>

<h2>The weakest names this quarter</h2>
<p>The top 15 of 4,764 fresh Q3 2026 names. Rank 1 is the weakest. The full riskiest fifth runs to rank 951, ZURA, at 0.182. The next name, AADX, at 0.160, is the first one left unflagged. Sector is the Yahoo label when we have it.</p>
{top_table(top)}

<h2>How this sits against the tape</h2>
<p>Through the close on 14 December the S&amp;P 500 was only about 2% higher for the year and down roughly 7% over the past month. Energy is the year's leader, up about 30%, but it gave back about 10% over that month. Health care and consumer staples are both up about 15% for the year. Technology is up for the year and down about 10% over the month. Financials are slightly negative for the year and down about 8% over the month. Communication services is the year's laggard. The week of 7 December was sold on AI-financing worries and a widely expected Federal Reserve rate hike. Oil fell and the dollar rose.</p>
<p>{html.escape(_tape_sentence(board))} This is a preliminary read of a Q3 ranking set beside a December market. It is not a check of which flagged names actually finished in the worst 10%.</p>
<p class="note">Sources: Q3 ranks from data/scores/2026Q3.csv. Earlier quarters scored with models/champion/model.joblib on fresh names only. Holdings from stockanalysis.com (Finnhub), State Street top 10 as of 11 December 2026, checked 14 December 2026. Sector tape from Select Sector SPDR price changes reported for 14 December 2026. Yahoo sector labels from the signalforge3 cache.</p>
</main>
</body>
</html>
"""


def _shift_sentence(board: list[dict]) -> str:
    return (
        "Where the top holdings are in the file, ten of the eleven sectors stayed outside the riskiest fifth in every quarter shown. "
        "Technology is the exception. AMD, Micron, and Intel are flagged in Q3, so XLK's landmine score is 10%, "
        "up from 0% in Q2 and 6% in Q1, when Micron and Intel were flagged. "
        "Staples touched 4% in Q1, on Target alone, and has been 0% since. "
        "A zero is not a clean bill of health when a large holding is missing. "
        "NextEra, Southern, Berkshire, Visa, and Citigroup are not in the Q3 fresh file, so those weights add nothing. "
        "Alphabet Class A is scored with the Class C line, the share that is in the file."
    )


def _tape_sentence(board: list[dict]) -> str:
    del board
    return (
        "That pattern does not line up with a story that says the year's winning sector is the risky one. "
        "Energy led the year, up about 30%, and then fell about 10% over the past month, but Exxon, Chevron, and the other large XLE holdings were not in the riskiest fifth in any of these quarters. "
        "The same is true of the big banks, the big drugmakers, and Apple, Microsoft, and Nvidia. "
        "The flags inside XLK are the smaller chip names, which fits a tape worried about AI financing better than a blanket technology warning. "
        "The weakest fifteen names in the whole quarter are small stocks, not the index heavyweights. "
        "A December selloff in technology and financials can happen while those sectors' largest holdings still sit outside the model's riskiest fifth."
    )


def etf_table(board: list[dict]) -> str:
    head = "".join(f"<th class=\"num\">{html.escape(quarter)}</th>" for quarter in HISTORY)
    body = []
    for row in board:
        cells = "".join(
            f"<td class=\"num\">{row['scores'][quarter]:.0%}</td>" for quarter in HISTORY
        )
        shade = " class=\"high\"" if row["scores"]["2026Q3"] > 0 else ""
        body.append(
            f"<tr{shade}><td>{html.escape(row['etf'])}</td><td>{html.escape(row['label'])}</td>{cells}</tr>"
        )
    return (
        "<table><thead><tr><th>ETF</th><th>Sector</th>"
        + head
        + "</tr></thead><tbody>"
        + "".join(body)
        + "</tbody></table>"
    )


def flagged_line(board: list[dict]) -> str:
    bits = []
    missing = []
    for row in board:
        names = [f"{item['ticker']} {item['weight']:.0%}" for item in row["detail"] if item["flagged"]]
        if names:
            bits.append(f"{row['etf']}: {', '.join(names)}")
        for item in row["detail"]:
            if not item["in_file"]:
                missing.append(f"{item['ticker']} ({row['etf']})")
    flagged = "; ".join(bits) if bits else "none of the top holdings were flagged"
    absent = ", ".join(missing) if missing else "none"
    return html.escape(f"{flagged}. Not in the Q3 fresh file, so they add zero: {absent}.")


def top_table(top: pd.DataFrame) -> str:
    rows = []
    for record in top.itertuples(index=False):
        sector = record.sector if isinstance(record.sector, str) and record.sector.strip() else "—"
        rows.append(
            "<tr>"
            f"<td class=\"num\">{int(record.rank)}</td>"
            f"<td>{html.escape(str(record.ticker))}</td>"
            f"<td class=\"num\">{float(record.score):.2f}</td>"
            f"<td>{html.escape(sector)}</td>"
            "</tr>"
        )
    return (
        "<table><thead><tr><th class=\"num\">Rank</th><th>Ticker</th>"
        "<th class=\"num\">Score</th><th>Sector</th></tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table>"
    )


if __name__ == "__main__":
    main()
