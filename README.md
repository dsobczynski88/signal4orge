# signal4orge

Quarterly ranking of mid-large NYSE and Nasdaq names. **Goldmine** is a coined label: using historical quarter returns, a name is labeled when it finishes in the top 10% of that quarter's $2 billion universe. The model estimates which current names are likely to land in that tenth.

The universe is fresh names worth at least $2 billion at TimePoint A. TimePoint A is the later of the quarter start and the periodic filing date. A higher score is a stronger candidate for a top-tenth finish. Rank 1 is the highest score. A name is flagged when its score percentile inside that quarter is strictly above 0.90.

This repository is the first-pass local app: extract, score, train, mature, and a localhost API that reads saved scores and Analyze notes.

## Setup

Install with uv, then copy `.env.example` to `.env`.

```powershell
uv sync
copy .env.example .env
```

Extract needs `SEC_EDGAR_USER_AGENT` set to a real contact string. EDGAR rejects a placeholder address. Analyze needs `TAVILY_API_KEY` and `OPENAI_API_KEY`. The API reads those keys. They are not written into saved notes.

Train and score also need two local artifacts that git does not store:

- `data/derived/` — the labeled history (`panel.parquet`, `labels.parquet`, `size_features.parquet`, `size_validation.json`, and the bars and facts files)
- `models/champion/model.joblib` — the promoted fit. Run `uv run signal4orge train` after derived history is in place if that file is missing.

Listings come from `src/signal4orge/resources/exchanges.csv`. Sector labels come from `src/signal4orge/resources/yahoo_sectors.csv`. Set `SIGNAL4ORGE_SECTOR_CACHE` to point at a different Yahoo sector file.

## Daily landing

Each trading day after the cash close, extract the live post quarter. Newly filed $2 billion names merge into `data/raw/<post>/`. Then score the live nowcast.

The `--quarter` flag is the post quarter: the quarter whose 10-Q or 10-K dates TimePoint A. The feature file is named for the nowcast quarter that follows. Extracting `2026Q3` writes the 2026Q4 panel.

```powershell
$env:SEC_EDGAR_USER_AGENT = "signal4orge you@email"
uv run signal4orge extract --quarter 2026Q3
uv run signal4orge score --quarter 2026Q3
```

Scoring loads `models/champion/model.joblib`, keeps fresh NYSE and Nasdaq names worth at least $2 billion, and writes `data/goldmine/scores/2026Q4.parquet`. Scoring does not refit.

```powershell
uv run uvicorn app.main:app --host 127.0.0.1 --port 8000
```

`GET /goldmine/scores?quarter=2026Q4` returns the saved ranking. The API does not score. `POST /goldmine/analyze` writes a note the first time; later `GET /goldmine/analyze` reads that saved note.

Windows Task Scheduler can run `scripts/run_extract.ps1` after the cash close. That script extracts, then scores. Pass `-Quarter 2026Q3` through the 2026Q4 filing season, then `-Quarter 2026Q4` for 2027Q1. Keep one run at a time.

The command list is [docs/commands.md](docs/commands.md). The daily walkthrough is [docs/user-guide.md](docs/user-guide.md).

## Create a new quarter, then score

Extract calls EDGAR and Yahoo for one post quarter and writes that quarter's files under `data/raw/`. The company list starts from the CIKs already in `data/derived/panel.parquet`, then keeps names that can meet the $2 billion cutoff.

```powershell
$env:SEC_EDGAR_USER_AGENT = "signal4orge you@email"
uv run signal4orge extract --quarter 2026Q3
```

That run writes:

- `data/raw/2026Q3/panel.parquet` — one row per company, with the 29 filing and price features known at TimePoint A
- `data/raw/2026Q3/bars.parquet` — daily bars downloaded for those names, plus SPY and VIX
- `data/raw/2026Q3/shares.parquet` — share-count facts used for size
- `data/raw/2026Q3/facts.parquet` — EDGAR facts from that pull, so a later correction does not need another download
- `data/raw/2026Q3/quarterly_feature_panel_4_2026.parquet` — one row per company for the 2026Q4 nowcast, with the 39 goldmine columns

`fresh_at_a` on that last file is true when the last close is within 7 days of TimePoint A. The nowcast panel keeps a row only when market cap at A is at least $2 billion. A company with no periodic filing for the quarter is skipped. A daily run also skips a CIK that already has a row in that quarter's raw panel. `--limit 1` tries a single CIK. `--force` replaces that quarter's folder. A different post quarter gets its own folder. Extract leaves `data/derived/` as it found it. A pull error for one CIK is written to `data/state/failed_extractions.jsonl`, and the next run retries that name.

Then score:

```powershell
uv run signal4orge score --quarter 2026Q3
```

Score keeps fresh NYSE and Nasdaq names whose TimePoint A is on or before today. Rank 1 is the highest score.

After the nowcast quarter ends, fold that raw quarter into derived:

```powershell
uv run signal4orge mature --quarter 2026Q3
```

`mature` rebuilds labels and size features. Retrain if that finished quarter should enter the champion:

```powershell
uv run signal4orge train
```

| Command | Result |
|---|---|
| `extract --quarter 2026Q3` | Filings and prices for the post quarter, written under `data/raw/2026Q3/`. Daily runs merge newly filed $2 billion names. The feature file is the 2026Q4 nowcast. |
| `signal4orge score --quarter 2026Q3` | Scores fresh live goldmine names with the champion and writes `data/goldmine/scores/2026Q4`. Does not refit. |
| `uvicorn app.main:app --host 127.0.0.1 --port 8000` | Serves saved scores and Analyze notes on this machine only. |
| `mature --quarter 2026Q3` | After the nowcast quarter ends, folds that raw quarter into derived and rebuilds labels and size features. |
| `signal4orge train` | Evaluates the newest finished quarter, then saves a serving fit on all completed quarters. Promotes the champion if it clears. |
| `scripts/run_extract.ps1` | Task Scheduler entry for the daily extract and score. Pass the live post quarter. |

## What the model is asked to do

A row is one company in one quarter. The clock starts at TimePoint A: the later of the quarter's first day and the day the company files its 10-Q or 10-K. The model may use only prices, filings, and fundamentals known that day. Features stop at A so later prices and later filings stay out of the inputs. The label is the return from A to quarter-end.

The label is relative inside the $2 billion universe. Take every usable NYSE and Nasdaq name worth at least $2 billion in that quarter, rank them by return from A to quarter-end, and label the top 10%. Every other stock is labeled no. Each quarter needs at least 50 usable names before labels are applied.

Picture 100 stocks in the second quarter of 2025. Line up their returns from TimePoint A through June 30. The 10 best get a 1. The other 90 get a 0. If the whole market rises, only those 10 are marked. A stock that is up 8% stays unlabeled when most names are up more. A market-wide rally leaves the goldmine count at one tenth of the usable names.

## Models

The ranking model is L1 logistic regression. It reads 51 columns: the 39 goldmine inputs and 12 one-hot Yahoo sector dummies. Sector comes from the packaged Yahoo cache. Before the logit, a fold-local transformer clips each column at the training 1st and 99th percentiles, fills missing values with the training median, adds missing flags, and scales the filled columns.

The score is the uncalibrated logistic probability of a top-tenth finish inside that quarter's $2 billion universe. Rank 1 and score band 10 are the highest scores. A flag is a within-quarter rank cut: the name is flagged when its average-rank score percentile is strictly above 0.90. A score sitting exactly on 0.90 stays unflagged.

The logit settings are `C=0.2`, `solver="saga"`, and L1 penalty.

## How it is trained

Training history starts in 2010. Training reads `data/derived/` through `load_frame()`, then keeps fresh NYSE and Nasdaq names worth at least $2 billion with a realized return.

`signal4orge train` holds out the newest finished quarter, fits on the earlier completed quarters, and records holdout metrics. If that challenger clears the champion, the command refits on every completed quarter and writes `models/champion/model.joblib`. Scoring loads that champion, applies the saved transformer, and does not refit.

A row's answer is known only after that quarter ends. Inside each fit, clip bounds, medians, and scales are learned from that fit's training rows only. The logistic score stays uncalibrated.

## Project layout

These are the folders the commands use.

```
src/signal4orge/          the extract, train, score, and mature commands
  extract/                calls EDGAR and Yahoo and writes the feature panel
  pipeline/               one runner for each command
  model/                  the goldmine feature list and the logistic fit
  data/                   reads derived history and the live nowcast panel
  stages/                 fits a challenger on completed quarters
  resources/              SEC exchange list and Yahoo sector cache
  analyze.py              Tavily search, then an OpenAI note, for one name
  labels.py               rebuilds forward returns after a mature fold
  size_features.py        size and liquidity features, including split correction
app/                      the local read API for saved scores and Analyze notes
scripts/                  Task Scheduler entry for the daily extract and score
docs/                     commands and the user guide
data/
  derived/                the labeled history that train reads
  raw/                    one folder per extracted quarter, including the live nowcast
  goldmine/scores/        the ranking written by score
  goldmine/analyze/       Analyze notes saved by POST /goldmine/analyze
  state/                  per-CIK extract failures for the next daily retry
models/
  champion/               a saved fit kept by the train command
  challenger/             the latest train, kept until it replaces the champion
tests/                    checks for extract, train, score, mature, and the API
```

`src/signal4orge/` is the program you run. `extract/` fetches filings and prices. `pipeline/` is `extract`, `train`, `score`, and `mature`. `model/` holds the 39 goldmine columns and the logistic fit. `registry.py` and `serialization.py`, next to those folders, save and load a fitted model. `analyze.py` is the Analyze pipeline: search, then a short written conclusion.

`data/derived/` is the labeled history. A new extract lands beside it, in `data/raw/2026Q3/`, and stays there until `mature` after the nowcast quarter ends. Live ranking loads `models/champion/model.joblib` and writes `data/goldmine/scores/`.

## Gap to a production-like stack

This first pass runs on one machine, with parquet files and a localhost API. A production-like stack still needs:

- Postgres for scores, Analyze notes, the model registry, and derived tables, in place of local parquet
- Alembic migrations and a real `alembic/env.py`. The package already depends on Alembic. No revisions exist yet.
- Docker Compose or a hosted Postgres instance
- Auth, HTTPS, and a bind beyond `127.0.0.1`
- An artifact store for `models/champion/model.joblib` and `data/derived/`. Both are gitignored today.
- CI that runs the tests
- Automatic Analyze after the daily score job
- Outcome fill and monitoring after the quarter ends
- A ranking UI that reads the saved scores and notes
- Secrets handling, structured logs, and metrics beyond `logs/signal4orge.log`
