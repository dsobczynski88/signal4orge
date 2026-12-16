# How the frozen B4 model was built

This is the use case for a revised model. It follows the landmine study from the signalforge3 tables to the specification that was frozen on 7 December 2026, then notes how the current train job applies that specification. The study record is [research/landmine/PROTOCOL.md](../landmine/PROTOCOL.md) and [research/reports/landmine/frozen_model.json](landmine/frozen_model.json). The protocol was written before any model was fit. The target, the windows, the hyperparameters, and the go/no-go bars were not changed after screening started.

A revised model should copy that discipline: write the comparison down first, fit it only on the screening years, and look at the later years once.

## The question

Using only information known at TimePoint A, rank stocks by the chance they finish in the worst 10% of their nowcast quarter. The score is a probability of a bad relative outcome. It is not a forecast of the return itself.

TimePoint A is the later of two dates: the start of the nowcast quarter, and the day the company filed the periodic report for the quarter before. An example from signalforge3: the post quarter is 2024Q1, the nowcast quarter starts 2024-04-01, and the 10-Q files on 2024-04-15. A is 2024-04-15. If the filing had been 2024-03-20, A would still be 2024-04-01, because the nowcast quarter has not started.

## Source data in signalforge3

signalforge3 keeps the raw extracts in Postgres and can dump every public table to `data/postgres/*.csv`. The landmine study reads three of those dumps. The path used here is `C:\Users\dsobc\Desktop\signalforge3\data\postgres`.

| Dump | Postgres table | What a row is | What the study uses it for |
|---|---|---|---|
| `feature_panel.csv` | `feature_panel` | One company (CIK) and one post quarter, with features as of TimePoint A | The 29 panel features, the filing form, and the keys that line a row up with prices |
| `market_daily_bars.csv` | `market_daily_bars` | One ticker and one trading day | Rebuilt labels, liquidity, market cap, and the SPY and VIX series |
| `fundamentals_facts.csv` | `fundamentals_facts` | One EDGAR fact: concept, unit, value, period, filed date | As-reported share counts, used to rebuild market cap and to correct book-to-market and earnings yield |

Other signalforge3 tables are not inputs to B4. `news` and the sentiment columns are not in the 39 features. `raw_landing` is the vendor payload before parsing. `cik_ticker` is already applied inside the panel. `auth_users` is account data.

The panel's own `forward_return` and tercile `label` are stored and then set aside. The study rebuilds the return from the bars so a label with a hole in the price history is not treated as a real outcome.

Daily bars are the yfinance series with `adjusted = false`. In this dump that series is split-adjusted to the download date and is not dividend-adjusted. That split adjustment is the reason the size correction exists: a 2021 price has already been divided by splits that had not happened yet, while the EDGAR share count is the count the company reported at the time.

## From the CSVs to the modeling table

Three commands stream the dumps into `data/derived/`. Train and score do not repeat them.

```bash
uv run python -m research.landmine.prepare
uv run python -m research.landmine.labels
uv run python -m research.landmine.size_features
```

`prepare` writes three Parquet files.

- `panel.parquet` keeps panel rows with a ticker and `end_year >= 2010`. The pre-2010 Apple rows are dropped here. `now_q` is the nowcast quarter, the quarter after the filing's post quarter: `end_year * 4 + end_quarter`.
- `bars.parquet` keeps yfinance rows with a positive close.
- `shares_facts.parquet` keeps positive share counts for `CommonStockSharesOutstanding`, `EntityCommonStockSharesOutstanding`, and `WeightedAverageNumberOfSharesOutstandingBasic`.

`labels` rebuilds the return as the last close on or before the nowcast quarter end, divided by the last close on or before A, minus one. Only two statuses keep a label: `ok` (the horizon is complete) and `ended_early` (trading stopped inside the horizon, so the return runs to the last close). The other statuses are dropped from the target: no bars, a price at A more than 7 days old, an unfinished horizon, a split-adjustment break inside the horizon, a download hole, or a download window that ended before the quarter did. A quarter needs at least 50 usable names before anyone in it receives a target.

`size_features` adds the ten size and liquidity columns from bars on or before A and from share counts filed on or before A. It also writes `size_validation.json`.

## The target

`y_bottom10` is 1 when a stock's rebuilt return is in the lowest 10% of its nowcast quarter, among eligible names. It is 0 otherwise. The cut is inside the quarter, so a market crash does not turn the whole universe into positives.

Two other targets were scored and then ignored for the go/no-go decision: `y_loss25` (a loss of 25% or worse) and `y_excess_loss25` (the same loss versus SPY over the same dates). A revised model that changes the target is a new study, not a refit of B4.

## The 39 features

B4 reads four groups. The first three come from the panel. The fourth is built by `size_features`.

**Price and risk (11).** Distance from the 52-week high, price versus the 200-day average, relative volume, the 3-month price change, beta, 30-day volatility, the VIX level, the 1-month return, 12-minus-1 momentum, idiosyncratic volatility, and the return around the filing.

**Fundamentals (12).** Margins, revenue acceleration, growth, return on assets, accruals, debt to assets, book-to-market, and earnings yield. Book-to-market and earnings yield are the split-corrected values. The panel originals stay in the frame with a `_panel` suffix and are not model inputs.

**Filing (6).** Days from the quarter start to the filing, how many GAAP tags were present, and dummies for 10-Q, 10-K, 20-F, and 40-F.

**Size and liquidity (10).** Log dollar volume over 30, 60, and 120 days, log Amihud illiquidity, the share of zero-volume days, the dollar-volume trend, log market cap, log price, a price-under-$5 flag, and turnover.

HistGradientBoosting leaves a missing value as missing. It does not median-fill, and it does not add a missingness column. The frozen JSON sets `missing_flags` to true because that is the dataclass default. The tree estimator ignores the flag. The logistic models B0 and B1 are the ones that clip, median-fill, and add missingness columns.

The split correction matters. Nvidia on 1 July 2021 had a market cap of about $500 billion. Rebuilding the cap with a split factor gives $501 billion. Multiplying the stored price by the raw EDGAR share count gives $13 billion, because later 4-for-1 and 10-for-1 splits had already been divided out of the 2021 price. Book value over that shrunken cap makes the stock look cheap, and "cheap" mostly means "this company splits later." `size_validation.json` records that the correction matched eight known mega-cap splits and six published market caps, so the corrected columns are the ones B4 uses. The check also moved book-to-market's mean rank correlation with the forward return from +0.071 to +0.048.

## The machine-learning strategy

The strategy is a fixed ladder inside an expanding walk-forward, not a search over hyperparameters.

**One row, one company-quarter.** The model sees the features known at A and predicts `y_bottom10`. Training rows for a test year must have a nowcast quarter that ended before that test year started, so the label was finished before the first test row's TimePoint A. Training starts in 2010.

**Screen, then seal, then confirm.** Test years 2014 through 2023 are the screening window. Test years 2024 and 2025 stay sealed until the frozen model is written down. Nowcast year 2026 is never a test year in the study. The production score of Q3 2026 is a separate, later step.

**A ladder of five models, same settings for every fold.** Each test year gets its own refit. Nothing is chosen by looking across a grid.

| Model | Estimator | Features | What it is there to answer |
|---|---|---|---|
| B0 | Logistic regression | `volatility_30d` only | Does recent volatility already rank the worst tenth? |
| B1 | Logistic regression | The five risk features: volatility, idiosyncratic volatility, beta, distance from the 52-week high, 3-month price change | Do the obvious risk features add anything? |
| B2 | Histogram gradient boosting | All 29 panel features | Does the full filing panel beat the small logistic models? |
| B3 | Histogram gradient boosting | The 29 panel features plus the 10 size features | Are size and liquidity worth keeping? |
| B4 | Whichever of B2 and B3 wins, plus isotonic calibration | The winner's features | Are the probabilities close to the rates that actually happen? |

Logistic settings, used only by B0 and B1: `C = 1.0`, `max_iter = 1000`. Inputs are clipped at the training 1st and 99th percentiles, filled with the training median, and standardized. B1 also appends a 0/1 column for each input that was missing. B0 does not.

Tree settings, used by B2, B3, and B4, and copied into `src/signal4orge/model/spec.py`:

| Parameter | Value | Role |
|---|---|---|
| `max_iter` | 300 | Maximum number of trees |
| `learning_rate` | 0.05 | How far each new tree moves the prediction |
| `max_leaf_nodes` | 31 | How wide one tree is allowed to grow |
| `min_samples_leaf` | 200 | A leaf must cover at least 200 training rows |
| `l2_regularization` | 1.0 | Penalty on large leaf values |
| `random_state` | 0 | Fixes the tie-breaking so a rerun matches |

The protocol does not set `early_stopping`. scikit-learn's default is `"auto"`, which turns early stopping on once a fit has more than 10,000 rows. The production champion, fit on 142,575 rows, stopped at 273 of the 300 allowed trees. A revised spec should set `early_stopping` explicitly so that choice is part of the written protocol rather than a library default.

**How B4's calibration is fit.** For a test window that starts at quarter Q:

1. Fit a preview tree on all training quarters before the last four.
2. Score those last four quarters with the preview tree. Those rows were not in the preview fit.
3. Fit an isotonic regression of the true `y_bottom10` on those raw scores. The map is clipped to stay between 0 and 1, and it is only allowed to stay flat or rise.
4. Fit the tree that will be saved on all of the training rows, including those four quarters.
5. At prediction time, the saved tree produces a raw score and the map rescales it.

The map is there because a raw tree score of 0.40 is not automatically "40% of similar stocks finished in the worst 10%." The last four training quarters supply that rate. In the current production fit the four quarters are Q2 2025 through Q1 2026, and the holdout those quarters sit in front of is Q2 2026.

**The selection rule.** Freeze B4 on B3 if B3's mean per-quarter screening AUC is higher than B2's. Otherwise freeze B4 on B2. There is no other knob. On 7 December 2026 the screening means were B2 0.7847 and B3 0.7879, so the frozen model is B4 built on B3: the tree, the 39 features, and the isotonic map.

Screening also reported, and did not use for the freeze:

- Dropping one feature group at a time. Dropping price and risk hurt. Dropping fundamentals did not. Dropping the filing overlay and the size group hurt by smaller amounts.
- Permutation importance on test year 2023, on a 20,000-row sample. Idiosyncratic volatility was the largest drop in AUC.
- The two secondary targets, on B3 only.

## What "good" meant

Confirmation was a single pass over 2024 and 2025 after the freeze. Go required the first four bars. The fifth bar only decides whether the size features stay.

| Bar | Requirement | Frozen B4 on 2024–2025 |
|---|---|---|
| 1 | Pooled AUC at least 0.75, and no non-crash quarter below 0.65 | AUC 0.823. Lowest non-crash quarter 0.783 |
| 2 | Riskiest tenth lands in the worst 10% at least 30% of the time | 37.0% |
| 3 | Brier skill above 0, against the training base rate | +0.148 |
| 4 | Dropping the riskiest two tenths from random 20-stock portfolios cuts the spread between portfolios by at least 25%, and mean log growth falls by no more than 0.2 percentage points per quarter | Spread cut 28.7%. Log growth changed by +0.40 points |
| 5 | B3's mean per-quarter AUC beats B2's. Does not block a go | Confirmation means were B3 0.828 and B2 0.827. The freeze itself used the screening means above |

The verdict was go. On the 34,526 confirmation rows, B4's pooled AUC was 0.823, the riskiest fifth's hit rate was 29.8%, and the lowest quarter AUC was 0.783. Calibration lowered AUC slightly versus the uncalibrated B3 (0.826) and raised the Brier skill. That trade is what the ladder is for: B3 asks whether the ranking is strong, B4 asks whether the probability can be believed.

Returns in the investor tables are clipped to the range −100% to +500% before the averages. A crash quarter, for the exception in bar 1, is a nowcast quarter in which SPY returned −15% or worse.

## What the production champion is

The study's B4 is a specification plus a stack of walk-forward fits, one per test year. The file in `models/champion/model.joblib` is one later fit of that same specification.

`uv run signal4orge train` loads the derived frame, holds out the newest labeled quarter before Q3 2026, and fits B4 on everything older. On the current files the holdout is Q2 2026 (4,846 stocks) and the fit runs through Q1 2026 (142,575 stocks, 64 quarters). Q3 2026 is not in the fit. The champion's holdout numbers are rank correlation 0.201, precision 30.2% on the riskiest fifth, and a median-return gap of 12.4 percentage points.

`uv run signal4orge score` loads that file and ranks the 4,764 fresh Q3 2026 names. It does not refit. The study file `research/reports/landmine/tables/latest_scores.csv` was fit on every labeled quarter before Q3, including Q2 2026, so it will not match this ranking.

Promotion of a later challenger uses the three holdout numbers, and all three must be strictly better. Those three numbers are not the study's go/no-go bars. A revised model that is meant to replace this champion needs both: a protocol for whether the specification is acceptable, and a holdout rule for whether a new fit replaces the file on disk.

## Building a revised model from this case

Keep the pieces that stop the study from grading itself, and change them in writing before the fit.

1. Start from the same three dumps, or say which table you are adding. Sentiment, news, and sector were available in signalforge3 and were left out.
2. Rebuild labels from bars. Decide which `label_status` values are usable before looking at accuracy.
3. Keep the split correction, or show a new check that replaces `size_validation.json`. A model that goes back to the panel's book-to-market is using future split information.
4. Name the target. `y_bottom10` is a within-quarter rank. A loss threshold or an excess return is a different problem and needs its own bars.
5. Write the ladder, the windows, and the hyperparameters in a protocol file before fitting. The B0 and B1 rungs are the baseline a more complicated model has to beat.
6. Use an expanding walk-forward whose training labels are finished before the test quarter starts. Screening years and confirmation years should be named in advance.
7. Freeze one specification on the screening window. Score the confirmation window once.
8. If the new specification clears its bars, fit the production champion the way `ModelTrainer` does: one fit through the quarter before the holdout, hold out the newest finished quarter, and score the live quarter only after the champion is saved.

Changing `max_iter` or the feature list inside `spec.py` and rerunning `signal4orge train` produces a new fit of a different model. It does not repeat the screen-and-confirm argument that justified B4.
