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

Historical display quarters come from the walk-forward scores on `data/derived/`. The live nowcast is scored from the raw quarter panel. For 2026Q4, that panel lives under `data/raw/2026Q3/`.

The training notebooks are in `research/reports/goldmine/notebooks/`. Start with `research/reports/goldmine/training_guide.md`. The EDA notebook is `notebooks/01_eda_goldmine.ipynb`.

## Daily goldmine ranking

Each trading day after the cash close, extract the live post quarter. Newly filed $2 billion names merge into `data/raw/<post>/`. Then rebuild the goldmine report if a ranking is needed.

```powershell
$env:SEC_EDGAR_USER_AGENT = "signal4orge you@email"
uv run signal4orge extract --quarter 2026Q3
uv run python -m research.reports.goldmine.report_v5 --serve
```

Windows Task Scheduler can run `scripts/run_extract.ps1 -Quarter 2026Q3 -Report`. Pass `-Quarter 2026Q3` through the 2026Q4 filing season, then `-Quarter 2026Q4` for 2027Q1. Keep one run at a time.

Daily extract does not rewrite `data/derived/`. After the nowcast quarter ends, fold that raw quarter into derived:

```powershell
uv run signal4orge mature --quarter 2026Q3
```

Then rerun the goldmine study if that finished quarter should enter training. The daily walkthrough is [research/docs/daily-pull.md](../research/docs/daily-pull.md).

From 2012 on, derived fundamentals were rebuilt from the local EDGAR facts after the period-end rule stopped using cover-page share dates. That repair is [research/docs/fundamentals-rebuild.md](../research/docs/fundamentals-rebuild.md).

## Landmine

The landmine model estimates the chance a stock finishes in the worst 10% of the full quarter. A higher score is a weaker name.

```powershell
uv run signal4orge extract --quarter 2026Q3
uv run signal4orge train
uv run signal4orge score
uv run python -m research.landmine_report_v3 --serve
```

Open `http://127.0.0.1:8765/`. Analyze on that page still asks whether the flagged name is likely to be a landmine. Landmine `score` still reads derived and `models/champion/`.

## Keys

Copy `.env.example` to `.env`. Analyze needs `TAVILY_API_KEY` and `OPENAI_API_KEY`. Extract needs `SEC_EDGAR_USER_AGENT`. The report servers read the keys. They are not written into the HTML.
