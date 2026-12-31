# User guide

signal4orge ranks mid-large NYSE and Nasdaq names each quarter. **Goldmine** is a coined label: using historical quarter returns, a name is labeled when it finishes in the top 10% of that quarter's $2 billion universe. The model estimates which current names are likely to land in that tenth.

The universe is fresh names worth at least $2 billion at TimePoint A. The score is the uncalibrated logistic probability of that top-tenth finish. A higher score is a stronger candidate. Rank 1 is the highest score. A name is flagged when its score percentile inside that quarter is strictly above 0.90.

## Daily ranking

Copy `.env.example` to `.env`. Extract needs `SEC_EDGAR_USER_AGENT`. Analyze needs `TAVILY_API_KEY` and `OPENAI_API_KEY`. The API reads the keys. They are not written into saved notes.

Train and score need local `data/derived/` history and `models/champion/model.joblib`. Git does not store those files.

Each trading day after the cash close, extract the live post quarter, then score that same post quarter. Newly filed $2 billion names merge into `data/raw/<post>/`. Scoring writes the nowcast ranking.

```powershell
$env:SEC_EDGAR_USER_AGENT = "signal4orge you@email"
uv run signal4orge extract --quarter 2026Q3
uv run signal4orge score --quarter 2026Q3
```

Scoring loads `models/champion/model.joblib`, keeps fresh NYSE and Nasdaq names worth at least $2 billion whose TimePoint A is known, and writes `data/goldmine/scores/2026Q4.parquet`. Rank 1 is the highest score. A flag is a within-quarter score percentile strictly above 0.90. Scoring does not refit.

Windows Task Scheduler can run `scripts/run_extract.ps1 -Quarter 2026Q3`. That script extracts, then scores. Pass `-Quarter 2026Q3` through the 2026Q4 filing season, then `-Quarter 2026Q4` for 2027Q1. Keep one run at a time.

## Read saved scores

```powershell
uv run uvicorn app.main:app --host 127.0.0.1 --port 8000
```

`GET /goldmine/scores?quarter=2026Q4` returns the saved quarter file. `GET /goldmine/scores/AAPL?quarter=2026Q4` returns one name. A missing quarter or ticker is not found. The API does not score and does not start extract.

## Analyze

`POST /goldmine/analyze` with `{"ticker":"AAPL","quarter":"2026Q4"}` writes a note the first time. Later `GET /goldmine/analyze?quarter=2026Q4` or `GET /goldmine/analyze/AAPL?quarter=2026Q4` reads that saved note and does not search again. Notes live under `data/goldmine/analyze/`. Automatic Analyze after the daily score job is not in this cut.

## After the quarter ends

Daily extract does not rewrite `data/derived/`. After the nowcast quarter ends, fold that raw quarter into derived:

```powershell
uv run signal4orge mature --quarter 2026Q3
```

Then retrain if that finished quarter should enter the champion:

```powershell
uv run signal4orge train
```

The command list is [commands.md](commands.md). Setup and the gap to a production-like stack are in the [README](../README.md).
