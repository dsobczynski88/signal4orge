# Files from the file-backed Q3 plan

This page is a guide to every file the file-backed Q3 plan added or filled in. The plan keeps the original four-job layout and implements only train and score. Those two jobs read the tables the landmine study already built. They do not use Postgres.

The control flow, including the live Q3 2026 ranking, is in [control_flow.md](control_flow.md). How the frozen model was chosen is in [b4_build.md](b4_build.md).

## New source files

### `src/signal4orge/model/spec.py`

The frozen B4 definition the jobs actually fit. It is a copy of the study's settings, so a train run does not import `research/landmine`.

It holds:

- The 29 panel features and the 10 size features.
- The tree settings: 300 iterations, learning rate 0.05, 31 leaves, at least 200 rows per leaf, L2 penalty 1.0, random seed 0.
- `SCORE_QUARTER = "2026Q3"`. Train refuses to learn from this quarter. Score ranks this quarter. Changing the quarter later is this one line.
- `fit_model`, which fits the tree on the training rows, builds the isotonic map on the last four training quarters, and returns both.
- `predict`, which turns a row into a probability and then passes it through the map.
- `flag_riskiest_fifth`, which marks the highest fifth of scores in one quarter.

`src/signal4orge/model/__init__.py` re-exports the pieces other modules import.

### `src/signal4orge/data/frame.py`

The file reader that stands in for the database. `load_frame` joins `data/derived/labels.parquet`, `panel.parquet`, and `size_features.parquet` into one row per company and quarter.

When `size_validation.json` says the split correction passed, book-to-market and earnings yield are replaced by the corrected columns. The original panel values are kept under a `_panel` suffix. `fresh_at_a` is true when the price date is within 7 days of TimePoint A.

If any of the four derived files is missing, the reader stops and names the three study commands that build them (`prepare`, `labels`, `size_features`).

`src/signal4orge/data/__init__.py` re-exports `load_frame` and the validation flag.

### `tests/signal4orge/test_train_and_score.py`

Synthetic checks that do not load the 189,269-row panel and do not use the real champion. A tiny tree (`max_iter` 8) is fit on made-up quarters from 2024Q1 through 2026Q3.

The tests check four behaviors:

- The holdout is Q2 2026, and Q3 2026 never enters the fit.
- The first train writes a champion. A later challenger with worse rank correlation, precision, and median gap does not replace it.
- Score loads that champion. If the fit function is called during score, the test fails.
- The ranking is sorted from the highest score, flags about one fifth of the names, and leaves the realized return empty.

`tests/signal4orge/__init__.py` marks the folder as a test package.

### `research/reports/control_flow.md`

The end-to-end walkthrough of train, then score, written after the Q3 2026 ranking existed. It uses the real holdout (Q2 2026) and the real top of `data/scores/2026Q3.csv`.

## Files that were stubs and now run

### `src/signal4orge/serialization.py`

`save_object` and `load_object` write and read a joblib file. The object they store is a dictionary: the tree, the isotonic map, the feature names, and a small record of the holdout. The score job loads the copy under `models/champion/`.

### `src/signal4orge/stages/model_trainer.py`

The train stage. `initiate_model_trainer` loads the frame, holds out the newest labeled quarter before Q3 2026, fits B4 on the rest, and scores the holdout. It returns three numbers, all defined so that larger is better:

- `rank_correlation`: Spearman correlation of the score with minus the forward return.
- `precision`: among the riskiest fifth, the share that truly finished in the worst 10%.
- `median_gap`: median return of the unflagged names minus the median return of the flagged names.

It stores the fitted artifact on the trainer. It does not promote and it does not write the ranking. `evaluate_models` checks that the holdout and the current champion both have those three keys, then returns the holdout numbers. The promotion decision stays in the registry.

### `src/signal4orge/registry.py`

`ModelRegistry.promote_if_clears` is the only code that may replace `models/champion/`. If `record.json` is absent, the challenger is promoted. If a record exists, all three holdout numbers must be strictly higher. A promotion copies the challenger to `models/champion/model.joblib` and writes `record.json` with the train-through quarter, the artifact path, the three numbers, and the time.

### `src/signal4orge/pipeline/train_pipeline.py`

`TrainPipeline.run` is the train command. It configures logging, runs the trainer, writes `models/challenger/<train-through quarter>.joblib`, and then calls the registry. It does not extract, score, mature, or call the API.

### `src/signal4orge/pipeline/predict_pipeline.py`

`PredictPipeline.run` is the score command. It loads the champion, keeps fresh Q3 2026 rows, scores them, flags the riskiest fifth, and writes:

- `data/scores/2026Q3.parquet`, one prediction-log row per name, with the 39 features as JSON and an empty realized return.
- `data/scores/2026Q3.csv`, rank, ticker, score, and weak flag, highest score first.

The model version string is `B4-` plus the train-through quarter, for this champion `B4-2026Q1`. If the champion file is missing, the command stops and says to train first.

### `src/signal4orge/__init__.py`

The console script. `uv run signal4orge train` and `uv run signal4orge score` are the two subcommands. This file used to print a hello line.

## Docs and ignore rules

### `README.md`

The "Where it stands" section now describes the file-backed train and score path and points at `research/reports/control_flow.md`. The earlier sections still describe the Postgres design. Extract, mature, and the API remain unimplemented.

### `.gitignore`

`models/champion/*` was already ignored, except `.gitkeep`. The plan added `models/challenger/` so a fitted tree is not committed. `data/` was already ignored, which covers `data/scores/`.

## Files the jobs wrote when they ran

These are outputs, not source. They are gitignored.

| File | What it is |
|---|---|
| `models/challenger/2026Q1.joblib` | The fitted tree, the calibration map, the 39 feature names, and the Q2 2026 holdout numbers. |
| `models/champion/model.joblib` | The promoted copy of that same file. |
| `models/champion/record.json` | Train-through quarter `2026Q1`, the three holdout numbers (rank correlation 0.201, precision 0.302, median gap 0.124), and the promotion time. |
| `data/scores/2026Q3.csv` | 4,764 fresh names, highest score first, 951 flagged. |
| `data/scores/2026Q3.parquet` | The same scores plus the feature snapshot, model version `B4-2026Q1`, and empty outcomes. |
| `logs/signal4orge.log` | The log line each job appends when it starts. |

`models/champion/.gitkeep` was already in the repo. The plan did not replace it.

## Left as they were

Extract, mature, the monitor stage, the Postgres models and repositories, the FastAPI routes, Alembic, Docker, and the four GitHub workflow stubs still raise `NotImplementedError` or remain placeholders. `research/landmine/` is still the study. The jobs do not import it.
