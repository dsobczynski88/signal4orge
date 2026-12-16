# Control flow: train, then score Q3 2026

Two commands run. The database, the extract job, and the mature job stay in the project and are not on this path.

```mermaid
flowchart LR
  csvs[Landmine CSVs] --> derived[data/derived]
  derived --> train[signal4orge train]
  train --> trainer[ModelTrainer]
  trainer --> challenger[models/challenger]
  challenger --> registry[ModelRegistry]
  registry --> champion[models/champion]
  champion --> score[signal4orge score]
  derived --> score
  score --> ranking[data/scores/2026Q3]
```

A score is the champion's probability that a stock finishes in the worst 10% of its quarter. A score of 0.40 means a 40% chance. Higher means weaker. The riskiest fifth of the names in the quarter are flagged.

## What has to exist first

Train and score do not read the CSVs and do not rebuild tables. They read the four files already produced from those CSVs:

- `data/derived/panel.parquet`
- `data/derived/labels.parquet`
- `data/derived/size_features.parquet`
- `data/derived/size_validation.json`

Those files are built, when they are missing, by:

```bash
uv run python -m research.landmine.prepare
uv run python -m research.landmine.labels
uv run python -m research.landmine.size_features
```

The reader joins them into one row per company and quarter. Because `size_validation.json` says the split correction checked out, book-to-market and earnings yield are the corrected values. A row is fresh when the price date is within 7 days of TimePoint A, the filing date or the quarter start, whichever is later.

## Train

```bash
uv run signal4orge train
```

`TrainPipeline.run` is the only entry. It logs to `logs/signal4orge.log`, then hands the work to `ModelTrainer`. It does not extract, score, mature, or call the API.

1. Load the derived frame.
2. Keep labeled quarters before Q3 2026. On the current files that history runs through Q2 2026.
3. Hold out the newest of those quarters. That is Q2 2026, 4,846 stocks. Their outcomes are the check, so they stay out of the fit.
4. Fit B4 on the remaining 142,575 rows, 64 quarters, through Q1 2026. B4 is a gradient-boosted tree on 39 features, plus a calibration map. The map is learned on the last four quarters of that fit (Q2 2025 through Q1 2026): a preview tree scores those quarters, and the map rescales a raw score toward the share of similar names that really did land in the worst 10%.
5. Score the Q2 2026 holdout with the fitted model. The trainer returns three numbers. Larger is better.
   - Rank correlation 0.201. Higher scores lined up with worse Q2 returns.
   - Precision 30.2%. Of the Q2 names in the riskiest fifth, 30.2% finished in that quarter's worst 10%. A flag with no skill would land near 10%.
   - Median gap 0.124. The median return of the unflagged Q2 names was 12.4 percentage points higher than the median return of the flagged names.
6. Write the challenger to `models/challenger/2026Q1.joblib`. The file holds the tree, the calibration map, the 39 feature names, and those three numbers.
7. `ModelRegistry.promote_if_clears` is the only step that may copy a challenger into `models/champion/`. Nothing had been promoted yet, so this model became the champion. The record is `models/champion/record.json`. A later train replaces it only when all three holdout numbers are strictly higher than the ones in that file.

Q3 2026 is never part of the fit, even where a Q3 label already exists. The study file `research/reports/landmine/tables/latest_scores.csv` was fit on every labeled quarter before Q3, including the Q2 holdout, so its scores are not this champion's scores.

## Score

```bash
uv run signal4orge score
```

`PredictPipeline.run` loads `models/champion/model.joblib` and does not fit again. If that file is missing, the command stops and tells you to train first.

1. Load the derived frame again.
2. Keep fresh Q3 2026 rows only. The current run scored 4,764 names.
3. Apply the champion. The saved version string is `B4-2026Q1`, the model fit through Q1 2026.
4. Flag the riskiest fifth inside this quarter. That flag is 951 names, 20.0% of the list.
5. Write two files. Realized returns stay empty, because this job does not mature the quarter.
   - `data/scores/2026Q3.csv` — the ranking to open
   - `data/scores/2026Q3.parquet` — the same scores, the JSON snapshot of the 39 features, the model version, and the time the score was written

The CSV is sorted by score from high to low. Equal scores are ordered by ticker. The top of the current file:

| rank | ticker | score | weak flag |
|---|---|---|---|
| 1 | ARAI | 1.000 | yes |
| 2 | DFNS | 1.000 | yes |
| 3 | JAGX | 1.000 | yes |
| 4 | PARA | 1.000 | yes |
| 5 | SDOT | 1.000 | yes |
| 6 | SKYI | 0.938 | yes |
| 951 | ZURA | 0.182 | yes |
| 952 | AADX | 0.160 | no |
| 4764 | WTFC | 0.000 | no |

ARAI through SDOT are tied at a calibrated probability of 1. Rank numbers among a tie follow the ticker. ZURA is the last flagged name. AADX is the first name outside the riskiest fifth. WTFC is the last row in the file.

On a five-name quarter the same rule flags only the top name, because one fifth of five is a single stock. The Q3 file is that rule applied to 4,764 names.

## What this path does not call

Extract, mature, the Postgres repositories, and the FastAPI routes are still unimplemented. A score does not start a train, and a train does not write the ranking. The GitHub workflow files remain manual placeholders.
