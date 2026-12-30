# signal4orge

Quarterly ranking of mid-large NYSE and Nasdaq names. **Goldmine** is a coined label: using historical quarter returns, a name is labeled when it finishes in the top 10% of that quarter's $2 billion universe. The model estimates which current names are likely to land in that tenth.

The universe is fresh names worth at least $2 billion at TimePoint A. TimePoint A is the later of the quarter start and the periodic filing date. A higher score is a stronger candidate for a top-tenth finish. Rank 1 is the highest score. A name is flagged when its score percentile inside that quarter is strictly above 0.90.

## Daily landing

Copy `.env.example` to `.env`. EDGAR needs `SEC_EDGAR_USER_AGENT`. Analyze needs `TAVILY_API_KEY` and `OPENAI_API_KEY`. The report server reads those keys. They are not written into the HTML.

Each trading day after the cash close, extract the live post quarter. Newly filed $2 billion names merge into `data/raw/<post>/`. Then score the live nowcast if a ranking is needed.

The `--quarter` flag is the post quarter: the quarter whose 10-Q or 10-K dates TimePoint A. The feature file is named for the nowcast quarter that follows. Extracting `2026Q3` writes the 2026Q4 panel.

```powershell
$env:SEC_EDGAR_USER_AGENT = "signal4orge you@email"
uv run signal4orge extract --quarter 2026Q3
uv run python -m research.reports.goldmine.report_v5 --serve
```

Open `http://127.0.0.1:8767/`. Historical display quarters use the walk-forward scores from derived. The live nowcast is scored from `data/raw/2026Q3/` through `load_live_features("2026Q3")` with `research/reports/goldmine/model.joblib`. Scoring does not refit.

Windows Task Scheduler can run `scripts/run_extract.ps1` after the cash close. Pass `-Quarter 2026Q3` through the 2026Q4 filing season, then `-Quarter 2026Q4` for 2027Q1. Add `-Report` to rebuild the ranking page after extract. Keep one run at a time.

The daily walkthrough is [research/docs/daily-pull.md](research/docs/daily-pull.md).

## Create a new quarter, then score

Extract calls EDGAR and Yahoo for one post quarter and writes that quarter's files under `data/raw/`. The company list starts from the CIKs already in `data/derived/panel.parquet`, then keeps names that can meet the $2 billion cutoff. Set `SEC_EDGAR_USER_AGENT` to a real contact string first. EDGAR rejects a placeholder address.

```powershell
$env:SEC_EDGAR_USER_AGENT = "signal4orge you@email"
uv run signal4orge extract --quarter 2026Q3
```

That run writes:

- `data/raw/2026Q3/panel.parquet` — one row per company, with the 29 filing and price features known at TimePoint A
- `data/raw/2026Q3/bars.parquet` — daily bars downloaded for those names, plus SPY and VIX
- `data/raw/2026Q3/shares.parquet` — share-count facts used for size
- `data/raw/2026Q3/facts.parquet` — EDGAR facts from that pull, so a later correction does not need another download
- `data/raw/2026Q3/quarterly_feature_panel_4_2026.parquet` — one row per company for the 2026Q4 nowcast, with the 39 B4 columns

`fresh_at_a` on that last file is true when the last close is within 7 days of TimePoint A. The nowcast panel keeps a row only when market cap at A is at least $2 billion. A company with no periodic filing for the quarter is skipped. A daily run also skips a CIK that already has a row in that quarter's raw panel. `--limit 1` tries a single CIK. `--force` replaces that quarter's folder. A different post quarter gets its own folder. Extract leaves `data/derived/` as it found it. A pull error for one CIK is written to `data/state/failed_extractions.jsonl`, and the next run retries that name.

Then score:

```powershell
uv run python -m research.reports.goldmine.report_v5 --serve
```

The live report scores fresh $2 billion names whose TimePoint A is on or before today. Rank 1 is the highest score. Without `--serve`, the same command writes `research/reports/goldmine/goldmine_report_v5.html`.

After the nowcast quarter ends, fold that raw quarter into derived:

```powershell
uv run signal4orge mature --quarter 2026Q3
```

`mature` rebuilds labels and size features. Rerun the study if that finished quarter should enter training:

```powershell
uv run python -m research.reports.goldmine.study
```

The study writes tables and `model.joblib` under `research/reports/goldmine/`. From 2012 on, panel fundamentals were rebuilt from the local EDGAR facts. That repair is [research/docs/fundamentals-rebuild.md](research/docs/fundamentals-rebuild.md). The last published study tables were written before that rebuild; rerun the study before treating `model.joblib` as trained on the restored ratios.

The learning notebooks are in `research/reports/goldmine/notebooks/`. The training walkthrough is `research/reports/goldmine/training_guide.md`. The EDA notebook is `notebooks/01_eda_goldmine.ipynb`.

| Command | Result |
|---|---|
| `extract --quarter 2026Q3` | Filings and prices for the post quarter, written under `data/raw/2026Q3/`. Daily runs merge newly filed $2 billion names. The feature file is the 2026Q4 nowcast. |
| `report_v5 --serve` | Scores the live nowcast and serves the ranking page at `http://127.0.0.1:8767/` on this machine only. |
| `mature --quarter 2026Q3` | After the nowcast quarter ends, folds that raw quarter into derived and rebuilds labels and size features. |
| `research.reports.goldmine.study` | Walk-forward scores and the saved report model. |
| `scripts/run_extract.ps1` | Task Scheduler entry for the daily extract. Pass the live post quarter. |

## What the model is asked to do

A row is one company in one quarter. The clock starts at TimePoint A: the later of the quarter's first day and the day the company files its 10-Q or 10-K. The model may use only prices, filings, and fundamentals known that day. Features stop at A so later prices and later filings stay out of the inputs. The label is the return from A to quarter-end.

The label is relative inside the $2 billion universe. Take every usable NYSE and Nasdaq name worth at least $2 billion in that quarter, rank them by return from A to quarter-end, and label the top 10%. Every other stock is labeled no. Each quarter needs at least 50 usable names before labels are applied.

Picture 100 stocks in the second quarter of 2025. Line up their returns from TimePoint A through June 30. The 10 best get a 1. The other 90 get a 0. If the whole market rises, only those 10 are marked. A stock that is up 8% stays unlabeled when most names are up more. A market-wide rally leaves the goldmine count at one tenth of the usable names.

## Models

The ranking model is a histogram gradient-boosting tree plus an isotonic map. It reads 51 columns: the 39 frozen B4 features and 12 one-hot Yahoo sector dummies. Sector comes from today's cache. Missing numeric values stay missing. The tree can split on missingness.

The score is the calibrated probability of a top-tenth finish inside that quarter's $2 billion universe. Rank 1 and score band 10 are the highest scores. A flag is a within-quarter rank cut: the name is flagged when its average-rank score percentile is strictly above 0.90. A score sitting exactly on 0.90 stays unflagged.

The tree settings are 300 iterations, learning rate 0.05, 31 leaves, and at least 200 rows per leaf.

## How it was trained

Training history starts in 2010. The walk-forward test window is 2019 through 2025, plus 2026Q1 and 2026Q2. Training reads `data/derived/` through `load_frame()`, then keeps fresh NYSE and Nasdaq names worth at least $2 billion with a realized return.

For a test year such as 2023, training uses only quarters that had already ended before 2023 started, so the model is graded on a year whose answers it has not seen. The walk-forward is expanding: one new fit per test year, always trained only on quarters that had already finished, with every earlier year kept in the training set.

A row's answer is known only after that quarter ends. The model that scores 2023 trains on 2010 through 2022, scores all four quarters of 2023, and is thrown away. The 2024 model is a new fit on 2010 through 2023. The window grows by one year each time. 2010 stays in. The refit is yearly. The same 2023 model scores 2023 Q1, Q2, Q3, and Q4.

```
2010 -------- 2022 | 2023 Q1  Q2  Q3  Q4 | 2024 ...
[  train the 2023 model ] [ score these four quarters ] [ next model ]
```

Take 2023 and three stocks. By 1 January 2023, every 2010–2022 quarter has ended, so those top-tenth labels are known. The model fits on that history. During 2023, each stock is scored on the day its TimePoint A is known, using only information from that day. The 2023 outcome joins the training set when 2024's turn comes.

Inside each of those fits, the last four training quarters draw the probability map. For the 2023 model, a preview tree is fit on 2010–2021, scored on 2022, and an isotonic curve is fit on those 2022 scores. The tree that scores 2023 is then refit on all of 2010–2022, and the 2022 curve rescales its raw scores into probabilities. 2022 stays inside the training window for that fold.

A raw score of 0.40 is rescaled by that curve. The fit looks at the last four training quarters, sees how often each raw score was actually a top-tenth finish, and draws a curve that only stays flat or rises.

The saved report model is one later fit on labeled quarters before `2026Q4`. That file is `research/reports/goldmine/model.joblib`. Live scoring loads it and does not refit.

From 2012 on, derived fundamentals were rebuilt from the local EDGAR facts after the period-end rule stopped using cover-page share dates. The last published study tables were written before that rebuild. The procedure above is the current training recipe. Rerun `research.reports.goldmine.study` so the saved model trains on the restored ratios.

## Project layout

These are the folders the commands use.

```
src/signal4orge/          the extract, train, score, and mature commands
  extract/                calls EDGAR and Yahoo and writes the feature panel
  pipeline/               one runner for each command
  model/                  the frozen B4 feature list and the fit
  data/                   reads derived history and the live nowcast panel
  stages/                 fits a challenger on completed quarters
research/                 the study, the HTML report, and the notes
  agents/                 Tavily search, then an OpenAI note, for one flagged name
  landmine/               historical frame rebuild, including fundamentals, labels, and size
  constituents/           S&P 500, Nasdaq-100, and Dow 30 membership for the report
  docs/                   daily pull, fundamentals rebuild, and fold notes
  notebooks/              a walkthrough of the saved study
  learn/                  training notes and lab notebooks
  reports/                the written record: summary, tables, and figures
  reports/goldmine/       the ranking study, notebooks, saved model, and v5 report
notebooks/                the EDA teaching notebook
scripts/                  Task Scheduler entry for the daily extract
data/
  derived/                the labeled history that the study reads
  raw/                    one folder per extracted quarter, including the live nowcast
  scores/                 the ranking written by score
  state/                  per-CIK extract failures for the next daily retry
models/
  champion/               a saved fit kept by the train command
  challenger/             the latest train, kept until it replaces the champion
tests/                    checks for extract, train, score, and mature
```

`src/signal4orge/` is the program you run. `extract/` fetches filings and prices. `pipeline/` is `extract`, `train`, `score`, and `mature`. `model/` holds the 39 columns and the tree settings. `registry.py` and `serialization.py`, next to those folders, save and load a fitted model.

`research/` is everything around that program. `agents/` is the Analyze pipeline: search, then a short written conclusion. `landmine/` rebuilds the historical frame, including `recompute_fundamentals`, labels, and size features. `reports/goldmine/` holds the ranking study, notebooks, saved model, and v5 report. `constituents/` is the index lists that page counts. `research/docs/` holds the daily-pull, fundamentals-rebuild, and fold notes. GitHub's language bar skips `research/`; the application code is `src/signal4orge/`.

`notebooks/01_eda_goldmine.ipynb` inspects the training table after today's prep. Extra cleaning ideas in that notebook are marked as currently not part of the data prep pipeline.

`data/derived/` is the labeled history. A new extract lands beside it, in `data/raw/2026Q3/`, and stays there until `mature` after the nowcast quarter ends. Live ranking loads `research/reports/goldmine/model.joblib`.
