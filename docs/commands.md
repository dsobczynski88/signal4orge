# Commands

| Command | Result |
|---|---|
| `uv run signal4orge extract --quarter 2026Q3` | Daily live pull for the 2026Q4 nowcast. Merges newly filed $2 billion names into `data/raw/2026Q3/`. |
| `uv run signal4orge score --quarter 2026Q3` | Scores fresh NYSE and Nasdaq $2 billion names with `models/champion/model.joblib` and writes `data/goldmine/scores/2026Q4.parquet`. Does not refit. |
| `uv run signal4orge train` | Evaluates the newest finished quarter, then saves a serving fit on all completed quarters before the live nowcast. Promotes the champion if it clears. |
| `uv run signal4orge mature --quarter 2026Q3` | After the nowcast quarter ends, folds that raw quarter into derived and rebuilds labels and size features. |
| `powershell -File scripts/run_extract.ps1 -Quarter 2026Q3` | Task Scheduler entry: extract, then score, for the same post quarter. |
| `uv run uvicorn app.main:app --host 127.0.0.1 --port 8000` | Serves the local read API. It reads saved scores and Analyze notes. It does not score. |
| `uv run python -m signal4orge.labels` | Rebuild `forward_return` from bars after a mature fold. `mature` already runs this. |
| `uv run python -m signal4orge.size_features` | Rebuild size columns and the split-corrected book-to-market and earnings yield. `mature` already runs this. |

The `--quarter` flag on extract and score is the post quarter. Extracting or scoring `2026Q3` fills or ranks the 2026Q4 nowcast.

Train and score read `data/derived/` and the packaged SEC exchange list. After a mature fold, rerun `signal4orge train` if that finished quarter should enter the champion. Package scoring does not refit.

## Read API

Start the API, then read saved files. A missing quarter or ticker is a not-found response.

| Call | Result |
|---|---|
| `GET /health` | `{"status": "ok"}` |
| `GET /goldmine/scores?quarter=2026Q4` | Saved scores for that nowcast quarter |
| `GET /goldmine/scores/{ticker}?quarter=2026Q4` | One saved score |
| `GET /goldmine/analyze?quarter=2026Q4` | Saved Analyze notes for that quarter |
| `GET /goldmine/analyze/{ticker}?quarter=2026Q4` | One saved Analyze note |
| `POST /goldmine/analyze` | Writes a note the first time for that ticker and quarter, then returns the saved note. Body: `{"ticker":"AAA","quarter":"2026Q4"}` |

Automatic Analyze after the daily score job is not in this cut.

The daily landing path is [user-guide.md](user-guide.md). Setup, local artifacts, and the production gap are in the [README](../README.md).
