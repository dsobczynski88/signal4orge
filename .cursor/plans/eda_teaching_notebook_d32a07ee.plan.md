---
name: EDA teaching notebook
overview: Create a top-level `notebooks/` folder and one executed EDA notebook that traces extract-to-training handoff, then inspects the goldmine training table using today's prep steps. Extra cleaning ideas stay labeled as currently not part of the data prep pipeline.
todos:
  - id: create-notebooks-folder
    content: Create top-level notebooks/ and 01_eda_goldmine.ipynb that follows today's goldmine prep, with later ideas labeled as not part of the pipeline
    status: completed
  - id: execute-notebook
    content: Run the notebook against current derived data so tables and visual outputs are saved in the file
    status: completed
isProject: false
---

# Goldmine EDA notebook

## Scope

Create [`notebooks/`](notebooks/) at the repo root and one teaching notebook:

- [`notebooks/01_eda_goldmine.ipynb`](notebooks/01_eda_goldmine.ipynb)

This pass covers notebook 1 only. Later modeling notebooks stay out of scope.

The notebook will be simple, visual, and executed so tables and plots are already in the file. Each code cell gets a markdown explanation of what the next lines do and how to read the output.

Do not change the production goldmine fit, derived parquet files, or the existing research notebooks under [`research/reports/goldmine/notebooks/`](research/reports/goldmine/notebooks/).

## Rule: today's prep first, later ideas labeled

The notebook follows the goldmine prep that [`prepare_training_frame()`](research/reports/goldmine/study.py) actually runs today:

1. [`load_frame()`](src/signal4orge/data/frame.py): join derived panel, labels, and size features; use split-corrected book-to-market and earnings yield; parse dates; set `fresh_at_a`.
2. [`labeled_universe()`](research/reports/goldmine/study.py): keep fresh NYSE/Nasdaq names with market cap at least $2 billion, `now_year >= 2010`, and a realized return.
3. [`add_goldmine_label()`](research/reports/goldmine/study.py): top 10% of `forward_return` inside that quarter's $2 billion universe; drop unlabeled rows.
4. [`add_sector()`](research/reports/goldmine/study.py): join today's Yahoo sector, fill missing with `Unknown`, one-hot to dummy columns.
5. Model inputs: the 39 B4 columns plus those sector dummies. [`fit_model()`](src/signal4orge/model/spec.py) reads those columns as stored. Missing values stay missing. No imputation, no scaling, no outlier clip, no dropping of correlated columns.

EDA steps such as `df.info()`, `df.describe()`, missing-rate charts, distribution plots, and correlation heatmaps inspect that prepared table. They do not rewrite it.

When a textbook improvement is useful to discuss, the notebook will show it as a diagnostic or a what-if, and the heading or note will include the exact phrase **(currently not part of data prep pipeline)**.

The original request asked for 2012–2026. Today's goldmine prep starts at `TRAIN_START_YEAR = 2010`. The notebook will build the training table the study builds, then use 2012–2026 for the heavier missingness and rebuild discussion.

## Data movement the notebook will describe first

The top of the notebook will explain how filings become the training table this EDA reads. Source for that story: the incremental extract cadence plan, plus the files that actually exist today.

Two stores stay separate:

- [`data/raw/<post>/`](data/raw) is the live extract landing zone. `--quarter 2026Q3` fills the **2026Q4** nowcast. Daily extract, once the cadence is running, appends only here.
- [`data/derived/`](data/derived) is the labeled study history. Goldmine train, walk-forward, and this EDA read that history through [`load_frame()`](src/signal4orge/data/frame.py). Daily extract does not rewrite derived.

```mermaid
flowchart TD
  edgar[EDGAR companyfacts]
  yahoo[Yahoo bars]
  extract["extract --quarter post"]
  raw["data/raw/postQuarter"]
  livePanel[quarterly feature panel]
  liveScore[goldmine live ranking]
  quarterEnd[nowcast quarter ends]
  mature[mature folds raw into derived]
  labels[labels rebuild forward_return]
  size[size_features split-corrected size]
  derived[data/derived labeled history]
  load[load_frame]
  universe["$2B NYSE Nasdaq from 2010"]
  target[y_goldmine]
  eda[this EDA notebook]
  edgar --> extract
  yahoo --> extract
  extract --> raw
  raw --> livePanel
  livePanel --> liveScore
  livePanel --> quarterEnd
  quarterEnd --> mature
  mature --> derived
  derived --> labels
  derived --> size
  labels --> load
  size --> load
  load --> universe --> target --> eda
```

### What extract writes

[`extract --quarter <post>`](src/signal4orge/extract/run.py) pulls EDGAR facts and Yahoo bars for names whose TimePoint A is known. A feature row exists only after A: the later of the nowcast-quarter start and the periodic filing date.

For post quarter `2026Q3`, the live folder currently holds:

- `panel.parquet`: 29 panel features as of A
- `bars.parquet`, `shares.parquet`, `facts.parquet`
- `quarterly_feature_panel_4_2026.parquet`: the 39 B4 columns plus `fresh_at_a` for the 2026Q4 nowcast

That nowcast panel is a **scoring** input. It has no realized `forward_return` and no `y_goldmine`. The goldmine v5 report ranks fresh names from this live file. This EDA notebook does not train on it.

`--quarter 2026Q4` writes the 2027Q1 nowcast under [`data/raw/2026Q4/`](data/raw/2026Q4). That folder still has no `facts.parquet` as of this plan.

### How a finished quarter becomes training data

A live row can enter training only after the nowcast quarter ends and the return from A to quarter-end is known.

The cadence plan’s handoff is:

1. Daily extract keeps appending new filings to `data/raw/<post>/`. Derived stays frozen.
2. After the nowcast quarter ends, `mature --quarter <post>` appends that quarter’s panel, bars, shares, and facts into the rebuilt derived files.
3. [`research.landmine.labels`](research/landmine/labels.py) rebuilds `forward_return` from bars and writes `labels.parquet`.
4. [`research.landmine.size_features`](research/landmine/size_features.py) rebuilds the 10 size columns and the split-corrected `book_to_market_fixed` / `earnings_yield_fixed`.
5. [`load_frame()`](src/signal4orge/data/frame.py) joins `panel.parquet`, `labels.parquet`, and `size_features.parquet`. Goldmine then keeps the $2 billion NYSE/Nasdaq universe and builds `y_goldmine`.

That joined frame is the final training dataset. This notebook starts there.

### What is already true, and what is still planned

The notebook will say this plainly so the reader does not look for a command that is not wired yet.

Already on disk:

- Historical 2012+ fundamentals were repaired in derived by [`recompute_fundamentals`](research/landmine/recompute_fundamentals.py), then labels and size features were rebuilt. That is why this EDA can read restored `roa` and related ratios.
- `extract --quarter` already writes `data/raw/<post>/`.
- Goldmine study and this EDA already read derived through `load_frame()`.

Still planned in the cadence work, and not required for this EDA:

- Daily Task Scheduler extract
- `load_live_features()` for the live report
- `mature --quarter` as the derived write. [`MaturePipeline`](src/signal4orge/pipeline/mature_pipeline.py) still raises `NotImplementedError`.

Until mature exists, a newly extracted live quarter can be ranked, but it is not yet the labeled training table.

The opening cells will list the raw and derived files that exist, print row counts, and show that the live nowcast panel has features without labels, while `load_frame()` has labels.

## Data the notebook will use

The full panel already fits in memory: [`load_frame()`](src/signal4orge/data/frame.py) returns 189,269 rows and about 116 MB.

The goldmine training slice is built with the same helpers the study uses:

- [`prepare_training_frame()`](research/reports/goldmine/study.py) is the source of truth for the model-ready table
- that path keeps fresh NYSE/Nasdaq names with market cap at least $2 billion, `now_year >= 2010`, a realized return, and a goldmine label
- 2012–2026 remains the window for rebuild and missingness discussion; the 2012–2026 labeled slice is about 48,500 rows across 59 quarters

Load path: derived parquet under [`data/derived/`](data/derived/), exchange list [`research/constituents/exchanges.csv`](research/constituents/exchanges.csv), Yahoo sector cache used by [`add_sector()`](research/reports/goldmine/study.py).

## Notebook walkthrough

### 0. Pipeline landing and handoff

This is the new opening section, before EDA tables.

- Markdown plus a mermaid or ASCII diagram of extract → raw → live score, then quarter-end → derived → labels → size features → `load_frame()` → goldmine universe.
- A short file inventory of `data/raw/2026Q3`, `data/raw/2026Q4`, and `data/derived`.
- One live nowcast row versus one labeled derived row, so the missing return on the live file is obvious.
- A sentence that this notebook’s training set is the derived labeled history, not the live raw panel.

### 1. Load and row meaning

- Find the repo the same way the existing goldmine notebooks do.
- Load the full derived panel with `load_frame()`, print shape and memory.
- Apply today's goldmine filters and show one company-quarter so TimePoint A, features, and the later return are visible.
- Note that the study starts at 2010, and 2012–2026 is the rebuilt fundamentals window used in later missingness plots.

### 2. Feature types and units

A markdown table of the 39 B4 columns plus sector, grouped as price/risk, fundamentals, filing overlay, and size/liquidity. Units come from the builders:

- returns and margins as fractions, despite some `_pct` names ([`technicals.py`](src/signal4orge/extract/features/technicals.py), [`fundamentals.py`](src/signal4orge/extract/features/fundamentals.py))
- `net_profit_margin` is a quarter-to-quarter margin change; `net_profit_margin_post` is the level
- `filing_delay_days` is calendar days; form flags are 0/1
- size columns are already logs or shares ([`size_features.py`](research/landmine/size_features.py))
- Yahoo sector is today’s cache, not the historical TimePoint A sector

### 3. Types: `df.info()` and mixed-type checks

- Run `df.info()`.
- Confirm numeric model inputs are numeric, dates are datetime, identifiers stay strings.
- Flag any object column that should be numeric. Current files already store the 39 inputs as floats or ints.

### 4. `df.describe()` and outliers

- `describe()` on the numeric predictors.
- Simple histograms / boxplots for a few representative columns.
- Call out heavy tails: a handful of price-feature blow-ups (for example PPCB in 2025), and many extreme `book_to_market`, `earnings_yield`, and growth ratios from tiny denominators.
- Note that raw Pearson correlation is unsafe until those tails are shown.
- Improvement note **(currently not part of data prep pipeline)**: clip or winsorize extreme ratios before a linear model, and consider a quality screen for broken price rows. Today's goldmine tree sees the raw stored values.

### 5. Feature engineering already used by goldmine

Show, with small before/after tables, only the engineering the study already applies:

- dates parsed in `load_frame()`
- `fresh_at_a` from TimePoint A versus price date
- split-corrected `book_to_market` and `earnings_yield` when [`size_validation.json`](data/derived/size_validation.json) says the correction passed
- log size and liquidity columns already built upstream
- filing-form one-hots already present
- Yahoo sector filled with `Unknown`, then one-hot to 12 dummy columns

Markdown cells will say when a textbook step is unnecessary because today's prep already did it. Example: filing form is already one-hot, so the notebook will not encode it again.

Any extra transform, such as creating interaction columns or replacing a raw ratio with a rank, is labeled **(currently not part of data prep pipeline)**.

### 6. Columns the model does not read

Today's prep does not drop columns from `load_frame()`. It selects the 39 B4 inputs plus sector dummies at fit time. The notebook will show that selection and list the unused columns with a one-line reason:

- keys and clocks: `cik`, `ticker`, dates, `now_q`
- labels and future prices: `forward_return`, `close_end`, `y_bottom10`, `r_clipped`, landmine targets
- audit / repair leftovers: `label_status`, `stored_forward_return`, `book_to_market_panel`, `market_cap_naive`, split factors
- study helpers that are not in the 51-column recipe: `era`, `vix_regime`

`forward_return` stays available as the label source. It is not a model input.

A permanent drop of unused columns from the stored frame is **(currently not part of data prep pipeline)**. The study simply does not pass those columns to `fit_model`.

### 7. Duplicate or highly dependent features

Show a correlation heatmap on the prepared predictors and name the tight groups:

- `log_dollar_volume_30d` / `60d` / `120d` (about 0.99)
- `volatility_30d` and `idio_vol` (about 0.96 after a diagnostic winsorize)
- `filing_form_10q` and `filing_form_10k` (almost complementary)
- `book_to_market` and `earnings_yield` (about 0.90 after a diagnostic winsorize)

Today's goldmine recipe keeps all of these columns. Combining or dropping one column from each tight pair is **(currently not part of data prep pipeline)**. A later linear model might do that; the current tree can keep all 39 plus sector.

Winsorizing before the heatmap is also **(currently not part of data prep pipeline)**. It is only so the plot is readable.

### 8. Missing values: rates, then MCAR / MAR / MNAR

- Missing-rate table and bar chart for every predictor.
- Missingness by year and by sector.

Working classification, grounded in the dataset rebuild and the current files:

- **MNAR / structural:** `gross_margin` missing on about 90% of Financial Services and Utilities rows, because banks and similar firms often do not report `GrossProfit`. `debt_to_assets` is also higher-missing in Financials and Real Estate. 20-F / IFRS names miss US-GAAP ratios. These gaps depend on the unreported value’s business type.
- **MAR:** older years still miss more `roa` and `earnings_yield` than recent years; missingness tracks year, form, tag count, and sector, which are observed.
- **Not MCAR:** price-feature gaps from short history or `lookback_gap` depend on listing age and bar coverage.
- Rebuild note: the cover-page period-end bug described in the goldmine dataset rebuild left 2012–2024 fundamentals thin. After the local recompute, 2012–2026 goldmine `roa` missingness is about 5%, not the old ~72%. Remaining holes stay null; the rebuild plan said not to fill genuine gaps with zeros.
- Today's prep leaves those nulls in place. The tree can split on missingness.

### 9. Imputation exploration

Today's goldmine prep does **not** impute. This section is a diagnostic labeled **(currently not part of data prep pipeline)**.

- Compare mean, median, and mode on a few columns with different shapes: a near-symmetric return, a skewed ratio, a 0/1 flag.
- Show histograms before and after a median fill so the spike at the fill value is visible.
- Recommend median for skewed numeric columns, mode only for categoricals, and no mean fill on heavy-tailed ratios.
- State that mean/median fill matters for logistic or linear models. The landmine B0/B1 ladder uses median fill plus missing flags in [`ClipImputeScale`](research/landmine/models.py). Histogram gradient boosting can split on missingness, which is why goldmine does not impute.

### 10. Correlation and further engineering

- Heatmap of numeric predictors, with a diagnostic winsorize labeled **(currently not part of data prep pipeline)**.
- Target correlation only after `y_goldmine` exists, as a later check, not as a feature-selection step that peeks at test years.
- Conclusion: dollar-volume windows are redundant; volatility and idiosyncratic volatility overlap; raw Pearson without outlier handling is misleading.
- Dropping or combining those overlapping columns remains **(currently not part of data prep pipeline)**.

### 11. Build the goldmine target

Rebuild `y_goldmine` in the notebook with the study rule from [`add_goldmine_label()`](research/reports/goldmine/study.py):

- inside each quarter of this $2 billion universe, rank `forward_return`
- label 1 when the percentile rank is at least 0.90
- leave the label missing when the quarter has fewer than 50 names

Show the base rate near 10%, a small quarter table, and a bar chart of names versus goldmine labels by year. Keep the label, the later score flag, and the landmine `y_bottom10` distinct.

### 12. Feature scaling

- Show unscaled ranges: VIX near 10–80, log market cap near 21+, margins near 0–1, growth ratios in the hundreds.
- Today's goldmine histogram booster does not scale. Scaling is **(currently not part of data prep pipeline)**.
- Standard scaling or robust scaling would matter for a later logistic regression, SVM, kNN, or PCA.
- If that later model is fit, scale on training rows only, after clipping and imputation, matching the landmine `ClipImputeScale` pattern. That clip-impute-scale path is also **(currently not part of data prep pipeline)** for goldmine.

### Closing note

End with a short two-column recap: what today's goldmine prep does, and which improvements were discussed but labeled **(currently not part of data prep pipeline)**.

## Execution and checks

- Write the notebook with markdown plus code.
- Execute it with the repo venv so outputs and plots are saved in the `.ipynb`.
- Confirm it runs from the repo root against the current derived files.
- Leave README and production training unchanged unless a one-line pointer is needed later.

## Out of scope

- Notebooks 2+
- Refitting `model.joblib`
- Changing the 51-column goldmine feature list
- Filling missing fundamentals in the stored panel
- Applying imputation, scaling, outlier clips, or correlated-feature drops to the production training table
