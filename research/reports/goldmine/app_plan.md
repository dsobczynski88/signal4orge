# Daily goldmine scoring and Analyze API

This is the architecture plan for a basic goldmine app. It is not built yet. The current product jobs in `src/signal4orge/` still extract, train, and score the landmine champion. The FastAPI read API in `app/main.py` is still `NotImplementedError`. Goldmine scoring today lives in the research study and the v5 HTML server.

The later app scores names as their TimePoint A becomes known, stores those scores, and serves read and Analyze endpoints. It does not retrain on the daily path.

```mermaid
flowchart TD
  daily[Daily background job]
  filings[New filings and prices]
  timeA[TimePoint A ready for a ticker]
  features[Build 39 features plus sector]
  score[Score with goldmine model]
  store[Write quarter score file]
  flag[Recompute highest-tenth flags]
  api[Read API]
  analyze[POST Analyze]
  daily --> filings --> timeA --> features --> score --> store --> flag
  api --> store
  analyze --> api
```

## What the current code already has

- Universe, label, features, walk-forward, and the saved report model live under `research/reports/goldmine/`.
- `model.joblib` is the goldmine fit through 2026Q3. Scoring with that file does not refit.
- The v5 page already ranks a quarter, flags the highest score tenth, and calls the goldmine Analyze prompt.
- Extract already knows TimePoint A. The landmine `score` command still loads `models/champion/` and writes `data/scores/`.

## Daily job

A daily command finds fresh NYSE and Nasdaq names with a market cap of at least $2 billion whose TimePoint A is now known and who do not yet have a goldmine score for that nowcast quarter.

For each such name the job:

1. Builds the 39 B4 features as of that TimePoint A day, using only filings and prices known that day.
2. Joins today's Yahoo sector cache and the 12 one-hot sector columns.
3. Scores the row with `research/reports/goldmine/model.joblib`.
4. Writes the score. Realized return stays empty until quarter-end.

Scoring does not refit. A later quarterly or yearly train can replace `model.joblib`. The daily job only loads it.

## Incremental scoring and flags

A name can be scored on its own TimePoint A day. Other names in the same quarter may still be waiting on a later filing.

The goldmine flag is a within-quarter rank, not a fixed score threshold. After each new score arrives, recompute ranks and flags for every name already scored in that quarter:

- Rank 1 is the highest score.
- A name is flagged when its average-rank score percentile is strictly above 0.90.
- Score bands stay equal-count deciles, with band 10 as the highest score.

Until the quarter's TimePoint A set is complete, ranks and flags can move as later names arrive. The stored file should keep the latest rank and flag, plus the TimePoint A used for that score.

## Stored scores

Persist goldmine scores under a goldmine scores directory, separate from `data/scores/` and `models/champion/`. Each row should keep:

- ticker
- nowcast quarter
- TimePoint A
- score
- rank
- goldmine flag
- score band
- feature snapshot
- model version
- as-of time
- realized return, left empty until quarter-end

## Read API

The read API does not score and does not start the daily job.

- `GET /health`
- `GET /goldmine/scores?quarter=2026Q4`
- `GET /goldmine/scores/{ticker}?quarter=2026Q4`

Those endpoints return the saved quarter file. A missing quarter or ticker is a not-found response, not a live score.

## Analyze endpoint

`POST /goldmine/analyze` takes a ticker and a quarter. It reads the saved score if present, then runs the goldmine search-and-note workflow already used by the v5 server: filings, growth, financial condition, and a Gold or Landmine decision. It does not train or score. The Tavily and OpenAI keys stay on the server.

## Process split

Keep extract, train, score, and Analyze as separate processes.

- Extract fills filings, prices, and features.
- Train may later refit the goldmine model.
- The daily score job loads `model.joblib` and writes the quarter file.
- The API reads that file and, on Analyze, searches and writes a note.

The API never starts the daily job. A local scheduler is enough for a basic app: a daily command or a Windows Task Scheduler entry. No production deploy in the first cut.

## Out of scope for the first cut

- Replacing the landmine champion or the v3/v4 reports
- Building a production host, auth, or multi-user store
- Retraining inside the daily score job
- Filling realized returns before quarter-end
