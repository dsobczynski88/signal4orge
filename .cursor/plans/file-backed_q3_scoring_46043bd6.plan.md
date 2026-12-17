---
name: File-backed Q3 scoring
overview: Port the frozen landmine model into the existing train and score jobs so they read the study’s derived files, promote a champion, and write a 2026Q3 ranking. Postgres, extract, mature, and the API stay unimplemented.
todos:
  - id: model-and-frame
    content: Step 1 — Add the frozen B4 spec, joblib save/load, and the derived-parquet frame reader. Stop and report for review before step 2.
    status: completed
  - id: train-job
    content: Step 2 — Implement ModelTrainer, registry promotion, and TrainPipeline against the file frame. Stop and report for review before step 3.
    status: completed
  - id: score-job
    content: Step 3 — Implement PredictPipeline for fresh 2026Q3 rows and write the parquet log plus ranked CSV. Stop and report for review before step 4.
    status: completed
  - id: cli-readme-tests
    content: Step 4 — Add train/score CLI, update the README status, and cover holdout, promotion, and score-without-refit with synthetic tests. Report the finished step.
    status: completed
isProject: false
---

# File-backed train and score for 2026Q3

## How the project works after this

Two commands do the work. Everything else in the main layout stays in place and unused.

1. `uv run signal4orge train` reads the tables already built from the landmine CSVs, fits the model on older quarters, checks it on the newest finished quarter, and saves that model as the champion.
2. `uv run signal4orge score` loads that champion, scores each fresh stock in Q3 2026, and writes a ranking. It does not fit again.

A stock’s score is the model’s probability that the stock finishes in the worst 10% of Q3 2026. A score of 0.40 means the model assigns a 40% chance of that outcome. Higher means weaker. The riskiest fifth of names are flagged.

The files the jobs read already exist under `data/derived/` (`panel.parquet`, `labels.parquet`, `size_features.parquet`, `size_validation.json`). Those files came from the three CSVs via the landmine prepare steps. Train and score do not rebuild them and do not use Postgres.

### A small example

Suppose the labeled history before Q3 2026 ends at Q2 2026, and five names are fresh in Q3. Train treats Q2 2026 as the holdout. The fit uses only quarters before Q2. The model then scores the Q2 names it was not fit on. On that check, three numbers are saved with the champion:

- Rank correlation: do higher scores line up with worse Q2 returns?
- Precision: of the names flagged as the riskiest fifth in Q2, what share actually landed in the worst 10%?
- Median gap: how much worse was the median return of flagged Q2 names than the median return of the rest?

The first train has no previous champion, so this model is promoted. A later train replaces it only when all three numbers are better than the ones on file.

Score then applies that saved model to Q3. It does not look at Q3 returns. A ranking file might look like this:

- Rank 1, ACME, score 0.41, weak flag yes
- Rank 2, BETA, score 0.28, weak flag yes
- Rank 3, CERO, score 0.11, weak flag no
- Rank 4, DELTA, score 0.07, weak flag no
- Rank 5, ECHO, score 0.04, weak flag no

With five names, the riskiest fifth is the top name (one fifth of five, rounded in the same way as a full quarter). ACME is the name to treat as weakest. ECHO is the name the model considers safest. The real Q3 file has one row per fresh name, on the order of the 4,764 fresh names already in the derived panel, sorted the same way: highest score first.

Q3 2026 is never part of the fit, even if some Q3 labels already exist. The holdout is the newest labeled quarter before Q3 2026. That is why this champion will differ from `reports/landmine/tables/latest_scores.csv`, which was fit on every labeled quarter before Q3, including the holdout.

What you get on disk:

- `models/champion/` — the promoted model and a small record of the three holdout numbers and the last quarter included in the fit
- `data/scores/2026Q3.csv` — the ranking you open (rank, ticker, score, weak flag)
- `data/scores/2026Q3.parquet` — the same scores plus the feature values, model version, and as-of time, with the realized return left empty

Extract, mature, the database, and the API are unchanged and still unimplemented. Nothing in this path serves HTTP or writes Postgres.

## Review between steps

Implement in four steps. After each step, stop and report what changed, how it was checked, and what the next step will do. Do not start the next step until you say to continue.

1. Model spec, joblib save/load, and the derived-file reader.
2. Trainer, promotion, and the train pipeline.
3. Score pipeline and the Q3 ranking files.
4. CLI, README status, and synthetic tests.

Keep the four-job layout in [src/signal4orge](src/signal4orge). Implement only train and score. [ExtractPipeline](src/signal4orge/pipeline/extract_pipeline.py), [MaturePipeline](src/signal4orge/pipeline/mature_pipeline.py), the Postgres repositories, and the FastAPI routes stay `NotImplementedError`.

The production model is the study’s frozen **B4**: histogram gradient boosting on 39 features, with isotonic calibration, predicting `y_bottom10` (probability of finishing in the worst 10% of that quarter). Higher score means weaker. `research/landmine` stays the study and is not imported by the jobs.

```mermaid
flowchart LR
  derived[data/derived parquet] --> train[TrainPipeline]
  train --> trainer[ModelTrainer]
  trainer --> challenger[models/challenger]
  challenger --> registry[ModelRegistry]
  registry --> champion[models/champion]
  champion --> score[PredictPipeline]
  derived --> score
  score --> ranking[data/scores/2026Q3]
```

## Data the jobs read

Train and score load the frame the study already built from the CSVs, under [data/derived](data/derived): `panel.parquet`, `labels.parquet`, `size_features.parquet`, and `size_validation.json`. They do not read Postgres and do not re-run prepare, labels, or size features.

A new file reader, `src/signal4orge/data/frame.py`, joins those files the same way as `load_frame` in [research/landmine/models.py](research/landmine/models.py): split-corrected `book_to_market` and `earnings_yield` when `size_validation.json` says the correction validated, and `fresh_at_a` when TimePoint A is within 7 days of the price date. If those files are missing, the job fails with an error that names the three study commands (`prepare`, `labels`, `size_features`).

**2026Q3 is never training data.** Completed quarters are labeled, eligible rows with `now_q` before 2026Q3. The newest of those is the holdout and stays out of the fit. The study’s `latest_scores.csv` was fit on every labeled quarter before 2026Q3, including that holdout, so this champion will not match that file.

## Model code inside signal4orge

New `src/signal4orge/model/spec.py` holds a frozen copy of the B4 settings from [research/landmine/config.py](research/landmine/config.py) and [research/landmine/models.py](research/landmine/models.py): the 29 panel features plus the 10 size features, `HistGradientBoostingClassifier` params (`max_iter=300`, `learning_rate=0.05`, `max_leaf_nodes=31`, `min_samples_leaf=200`, `l2_regularization=1.0`, `random_state=0`), and calibration on the last 4 training quarters. Fit returns the refit model plus the isotonic map. HistGradientBoosting is the only estimator; the B0–B3 ladder is not ported.

[serialization.py](src/signal4orge/serialization.py) `save_object` / `load_object` use joblib. The artifact is one dict: model, isotonic map, feature list, and the registry record.

## Train

[ModelTrainer.initiate_model_trainer](src/signal4orge/stages/model_trainer.py) fits B4 on completed quarters except the holdout. It returns the three keys the stage already declares, defined so larger is better:

- `rank_correlation`: Spearman correlation of score with minus forward return on the holdout
- `precision`: share of the holdout’s riskiest fifth (top 20% of scores) that actually has `y_bottom10`
- `median_gap`: holdout median return of unflagged names minus median return of flagged names

`evaluate_models` checks that both dicts have those keys and returns the holdout metrics. It does not promote.

[TrainPipeline.run](src/signal4orge/pipeline/train_pipeline.py) calls `configure_logging`, fits, writes the challenger under `models/challenger/`, then [ModelRegistry.promote_if_clears](src/signal4orge/registry.py). The first run has no champion, so it promotes. A later run promotes only when all three holdout metrics are strictly above the record in `models/champion/record.json`. The record stores `train_through_quarter` (last quarter inside the fit), artifact path, the three metrics, and promoted time.

## Score

[PredictPipeline.run](src/signal4orge/pipeline/predict_pipeline.py) loads `models/champion/` and does not refit. It scores fresh 2026Q3 rows only. `weak_flag` is true for the riskiest fifth inside that quarter. Each row matches [PredictionLog](src/signal4orge/db/models.py): ticker, quarter, score, weak flag, JSON snapshot of the 39 features, model version (`B4` plus the train-through quarter), and as-of time. Outcomes stay empty.

Writes:

- `data/scores/2026Q3.parquet` — the prediction log
- `data/scores/2026Q3.csv` — rank, ticker, score, weak flag, sorted by score descending

The score quarter is the constant `2026Q3` in the predict pipeline. Changing it later is a one-line edit, not a new job.

## How you run it

[src/signal4orge/__init__.py](src/signal4orge/__init__.py) becomes two subcommands instead of the hello line:

- `uv run signal4orge train`
- `uv run signal4orge score`

Update the “Where it stands” section of [README.md](README.md) so it describes this file-backed train/score path and states that extract, mature, Postgres, and the API are still unimplemented. Leave the GitHub workflow files as placeholders.

## Tests

`tests/signal4orge/` uses a tiny synthetic frame and a small tree (`max_iter` well below 300), not the full derived panel:

- Holdout is the newest labeled quarter before 2026Q3, and 2026Q3 rows are absent from the fit
- First promotion writes the champion; a worse challenger does not replace it
- Score loads the champion and does not call fit
- The ranking flags about one fifth of the names and sorts high score first
