# User guide

signal4orge now has two quarterly readings. The current product is goldmine. The landmine report remains available as the historical warning screen.

## Goldmine

Goldmine keeps fresh NYSE and Nasdaq names worth at least $2 billion at TimePoint A. The score is the calibrated chance that the name finishes in the top 10% of that quarter's $2 billion universe. A higher score is a stronger goldmine candidate. Rank 1 is the highest score. A name is flagged when its score percentile inside that quarter is strictly above 0.90.

```powershell
uv run python -m research.reports.goldmine.study
uv run python -m research.reports.goldmine.report_v5 --serve
```

Open `http://127.0.0.1:8767/`. Pick a prediction quarter. The first view is every flagged name, highest score first. Click a name for the prior-quarter timeline and Analyze. Analyze asks whether the name shows financial promise, high growth potential, and looks like gold rather than a landmine.

The second view is last quarter's top-gainer distribution. Band 10 is the highest score. Top gainer share is the number of top gainers in that band divided by the number of tickers in that band.

The training notebooks are in `research/reports/goldmine/notebooks/`. Start with `research/reports/goldmine/training_guide.md`.

## Landmine

The landmine model estimates the chance a stock finishes in the worst 10% of the full quarter. A higher score is a weaker name.

```powershell
uv run signal4orge extract --quarter 2026Q3
uv run signal4orge train
uv run signal4orge score
uv run python -m research.landmine_report_v3 --serve
```

Open `http://127.0.0.1:8765/`. Analyze on that page still asks whether the flagged name is likely to be a landmine.

## Keys

Copy `.env.example` to `.env`. Analyze needs `TAVILY_API_KEY` and `OPENAI_API_KEY`. Extract needs `SEC_EDGAR_USER_AGENT`. The report servers read the keys. They are not written into the HTML.
