# User guide

signal4orge ranks mid-large NYSE and Nasdaq names each quarter. **Goldmine** is a coined label: using historical quarter returns, a name is labeled when it finishes in the top 10% of that quarter's $2 billion universe. The model estimates which current names are likely to land in that tenth.

The universe is fresh names worth at least $2 billion at TimePoint A. The score is the calibrated chance of that top-tenth finish. A higher score is a stronger candidate. Rank 1 is the highest score. A name is flagged when its score percentile inside that quarter is strictly above 0.90.

## Daily ranking

Copy `.env.example` to `.env`. Analyze needs `TAVILY_API_KEY` and `OPENAI_API_KEY`. Extract needs `SEC_EDGAR_USER_AGENT`. The report server reads the keys. They are not written into the HTML.

Each trading day after the cash close, extract the live post quarter. Newly filed $2 billion names merge into `data/raw/<post>/`. Then score the live nowcast if a ranking is needed.

```powershell
$env:SEC_EDGAR_USER_AGENT = "signal4orge you@email"
uv run signal4orge extract --quarter 2026Q3
uv run python -m research.reports.goldmine.report_v5 --serve
```

Open `http://127.0.0.1:8767/`. Pick a prediction quarter. The first view is every flagged name, highest score first. Click a name for the prior-quarter timeline and Analyze.

Historical display quarters come from the walk-forward scores on `data/derived/`. The live nowcast is scored from the raw quarter panel. For 2026Q4, that panel lives under `data/raw/2026Q3/`. Scoring loads `research/reports/goldmine/model.joblib` and does not refit.

Windows Task Scheduler can run `scripts/run_extract.ps1 -Quarter 2026Q3 -Report`. Pass `-Quarter 2026Q3` through the 2026Q4 filing season, then `-Quarter 2026Q4` for 2027Q1. Keep one run at a time.

Daily extract does not rewrite `data/derived/`. After the nowcast quarter ends, fold that raw quarter into derived:

```powershell
uv run signal4orge mature --quarter 2026Q3
```

Then rerun the study if that finished quarter should enter training:

```powershell
uv run python -m research.reports.goldmine.study
```

The daily walkthrough is [research/docs/daily-pull.md](../research/docs/daily-pull.md). From 2012 on, derived fundamentals were rebuilt from the local EDGAR facts. That repair is [research/docs/fundamentals-rebuild.md](../research/docs/fundamentals-rebuild.md).

The training notebooks are in `research/reports/goldmine/notebooks/`. Start with `research/reports/goldmine/training_guide.md`. The EDA notebook is `notebooks/01_eda_goldmine.ipynb`.
