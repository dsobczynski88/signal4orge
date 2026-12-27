# How B4 was trained, from B0

This is the walkthrough for the landmine study. It is written so you can explain the workflow after one read: what the model is asked to do, which earlier signalforge3 results shaped that question, what had to be repaired in the data, why each rung from B0 to B4 stayed, and how the production champion differs from the study.

The current quarterly product is goldmine. Those notebooks live in [research/reports/goldmine/notebooks/](../reports/goldmine/notebooks/), and the goldmine training walkthrough is [research/reports/goldmine/training_guide.md](../reports/goldmine/training_guide.md). This guide stays the landmine lab.

The lab is five notebooks in [notebooks/](notebooks/):

1. [01_row_and_labels.ipynb](notebooks/01_row_and_labels.ipynb) reads one company-quarter, the label statuses, and the split-correction check.
2. [02_ladder_what_worked.ipynb](notebooks/02_ladder_what_worked.ipynb) loads the saved screening and confirmation tables.
3. [03_refit_one_year.ipynb](notebooks/03_refit_one_year.ipynb) refits B0 and B4 for 2023 only and compares them with the saved quarter AUCs.
4. [04_train_b0.ipynb](notebooks/04_train_b0.ipynb) walks B0 training step by step: the 2023 fold in detail, then the ten screening years.
5. [05_train_b0_high_mover.ipynb](notebooks/05_train_b0_high_mover.ipynb) walks the same B0 fit on the high-mover universe: mid-large NYSE and Nasdaq names, then the highest-tenth flag.

The existing artifact browser, [research/notebooks/landmine_explore.ipynb](../notebooks/landmine_explore.ipynb), still opens the figures and the latest-quarter scores. This guide does not repeat it.

The protocol was written before any fit. The record is [research/landmine/PROTOCOL.md](../landmine/PROTOCOL.md), the build note is [research/reports/b4_build.md](../reports/b4_build.md), and the verdict is [research/reports/landmine/summary.md](../reports/landmine/summary.md). The numbers below are those published tables, rounded the same way the summary rounds them.

```mermaid
flowchart TD
  sf3[signalforge3 panel and bars]
  dumps[CSV dumps]
  derived[prepare labels size_features]
  screen[B0 to B3 on 2014-2023]
  rule{B3 mean quarter AUC greater than B2}
  b4[B4 isotonic on B3]
  confirm[2024-2025 confirmation GO]
  champ[One production fit]
  sf3 --> dumps --> derived --> screen --> rule --> b4 --> confirm
  derived --> champ
```

## What you should be able to explain

- TimePoint A is the later of the nowcast-quarter start and the periodic filing date. The model sees only what was known that day.
- The label is relative. A name is positive when its return from A to the quarter end is in the worst 10% of that quarter.
- signalforge3's sector forests did not beat a one-month return, and its tercile ranker asked a different question. The study stayed at the stock and changed the target.
- Stored returns and the panel's book-to-market were repaired before any model was fit.
- B0 through B3 are one fixed ladder. B2 is the large step. B3 wins by a small margin. B4 is B3 plus an isotonic map.
- Confirmation on 2024–2025 was a single look, after the freeze, and it cleared the first four bars.
- The file in `models/champion/` is one later fit of that same specification. It is a different ranking from the study's walk-forward.

## 1. The question

Using only information known at TimePoint A, rank stocks by the chance they finish in the worst 10% of their nowcast quarter. The score is a probability of a bad relative outcome. It is a forecast of the return itself only in the weak sense that the worst tenth of scores also has a worse median return. The study does not claim the score raises the average return. In confirmation, the riskiest tenth had a negative median and a fat right tail.

A row is one company and one nowcast quarter. The panel's post quarter is the fiscal period that was just filed. The nowcast quarter is the calendar quarter after that. TimePoint A is

```text
A = max(start of the nowcast quarter, earliest periodic filing date)
```

Periodic forms are 10-Q, 10-K, 20-F, and 40-F. An amendment uses the base form. An 8-K does not set A.

Example, taken from signalforge3. The post quarter is 2024Q1. The nowcast quarter starts on 2024-04-01. The 10-Q files on 2024-04-15. A is 2024-04-15. If that filing had been 2024-03-20, A would be 2024-04-01, because the nowcast quarter has not started and a feature dated in March would be scoring a quarter that has not opened.

A second, live row is in the feature-panel doc: AAR Corp, CIK `0000001750`, ticker `AIR`, post quarter 2025Q1, TimePoint A `2025-04-01`. The nowcast quarter is 2025Q2. `filing_form_10q` is 1 and `filing_delay_days` is 0, so A is the quarter start. The extraction guide walks that row command by command.

The primary target `y_bottom10` is 1 when the rebuilt return sits in the lowest 10% of eligible names in that nowcast quarter, and 0 otherwise. A quarter needs at least 50 usable names before anyone in it receives a target. The cut is inside the quarter, so a market-wide crash does not turn the whole universe into positives.

Two other targets were scored and then left out of the go/no-go decision: `y_loss25` (a loss of 25% or worse) and `y_excess_loss25` (the same loss versus SPY). Changing the target is a new study.

## 2. What signalforge3 tried first

signalforge3 builds the panel. It also holds the experiments that explain why this study looks the way it does. Those notebooks are in `signalforge3/notebooks/`. They are findings, not failed code.

**Sector ranking did not beat a simple return.** `sector_rank_features.ipynb` reports a sector-quarter forest with mean rank IC about +0.033 (IC divided by its standard error about 0.42). The median IC of `ret_1m` on the same rows is about +0.142. `sector_forest_demo.ipynb` is in the same range: forest mean IC about +0.089 against a `ret_1m` median of about +0.142. `sector_model_pilot.ipynb` finds a ridge rollup of stock scores with mean IC about −0.14, while the univariate `filing_return` on those sector-quarters is about +0.18. The useful sentence is: a model that ranks sectors from the same features does not beat knowing last month's return. B4 is a stock-level downside ranker. The v3 report groups those stock flags by sector afterward. Sector is not one of the 39 inputs.

**The stock-rank notebooks asked for a different label.** `stock_rank_experiment.ipynb` measures cross-sectional Spearman IC of a predicted rank. One value-plus-ridge setup reaches IC about +0.067 with IC/SE about 3.09. Forests on a broad universe rank are weak, and several ridge setups are negative. signalforge3's own labeling job writes a tercile `Buy` / `Hold` / `Sell` from the stored forward return. The landmine study sets that tercile aside. A tercile asks "is this name in the top, middle, or bottom third?" B4 asks "is this name in the worst tenth?" Those are different classification problems, and the second one is the investor question in the protocol: avoid or size down the names with the worst typical outcome.

**News and sentiment were available and were left out.** signalforge3 can land a Gemini summary and an OpenAI sentiment score. Neither column is in the 39 features. Putting them in would be a new protocol, a new screen, and a new confirmation. The v3 report's news section is a later, separate reading of the flags. It is not a feature.

## 3. What had to be fixed before any fit

Three signalforge3 dumps feed the study. The path used here is `C:\Users\dsobc\Desktop\signalforge3\data\postgres`.

| Dump | One row is | What the study keeps |
|---|---|---|
| `feature_panel.csv` | One company and one post quarter, features as of A | 29 panel features, the filing form, and the keys |
| `market_daily_bars.csv` | One ticker and one trading day, yfinance, `adjusted = false` | Rebuilt labels, liquidity, the price side of size, SPY, and VIX |
| `fundamentals_facts.csv` | One EDGAR fact | Share counts, used to rebuild market cap and to correct book-to-market and earnings yield |

`prepare`, `labels`, and `size_features` stream those dumps into `data/derived/`. Train and score do not repeat them. The commands are in the [extraction guide](extraction_pipeline.md).

### Labels were rebuilt from bars

The return is the last close on or before the nowcast quarter end, divided by the last close on or before A, minus one. Only two statuses keep a target: `ok` (the horizon is complete) and `ended_early` (trading stopped inside the horizon, so the return runs to the last close). Everything else is dropped: no bars, a price at A more than 7 days old, an unfinished horizon, a split-adjustment break inside the horizon, a download hole, or a download window that ended before the quarter did.

On the rows where both the stored return and the rebuilt return exist, they agree. The rebuild still drops 6,854 stored labels. 3,060 of them are 2022Q3 and 2022Q4. About 2,000 tickers have no bars from mid-June 2022, so the stored "zero" return is a hole, and the price features at A are missing too. The audit is [research/reports/landmine/label_audit.md](../reports/landmine/label_audit.md). After the drop, 147,940 rows carry a usable label. Notebook 01 prints the status counts from `labels.parquet` when that file is present.

### The split leak

Yahoo's `adjusted = false` series in this dump is split-adjusted to the download date and is not dividend-adjusted. EDGAR share counts are the counts the company reported at the time. Multiplying a 2021 price by the 2021 share count is wrong, because later splits have already been divided out of the price.

Nvidia on 1 July 2021 had a market cap of about $500 billion. Rebuilding the cap with a split factor gives $501 billion. Multiplying the stored price by the raw share count gives $13 billion, because the later 4-for-1 and 10-for-1 splits had already been divided out of the 2021 price. Book value over that shrunken cap makes the stock look cheap, and "cheap" mostly means "this company splits later."

`size_validation.json` records that the correction matched eight known mega-cap splits and six published market caps within 1%. Book-to-market's mean rank correlation with the forward return moved from +0.0707 to +0.0478. B4 uses the corrected book-to-market and earnings yield. The panel originals stay on the frame with a `_panel` suffix and are not model inputs. A model that goes back to the panel's book-to-market is using future split information.

## 4. The ladder, and why each rung stayed

The strategy is a fixed ladder inside an expanding walk-forward. There is no hyperparameter search. Each test year gets its own refit. Training rows for test year Y must have a nowcast quarter that ended before Y Q1, so every training label had finished before the first test row's TimePoint A. Training starts in 2010. Screening test years are 2014 through 2023 (89,342 rows). Confirmation years 2024 and 2025 stayed sealed until the frozen model was written down on 7 December 2026. Nowcast year 2026 is never a test year in the study.

| Model | Estimator | Features | Screening mean quarter AUC | What the rung answers |
|---|---|---|---|---|
| B0 | Logistic regression | `volatility_30d` only | 0.746 | Does recent volatility already rank the worst tenth? |
| B1 | Logistic regression | Five risk features | 0.764 | Do the obvious risk features add anything? |
| B2 | Histogram gradient boosting | 29 panel features | 0.785 | Does the filing panel beat the small logits? |
| B3 | Histogram gradient boosting | 39 features, panel plus size | 0.788 | Are size and liquidity worth the extra plumbing? |
| B4 | B3 plus isotonic calibration | The same 39 | 0.786 | Are the probabilities close to the rates that happen? |

The five B1 features are `volatility_30d`, `idio_vol`, `beta`, `dist_52w_high_pct`, and `price_3m_change_pct`. Logistic inputs are clipped at the training 1st and 99th percentiles, filled with the training median, and standardized. B1 also appends a missingness flag per input. B0 does not.

Tree settings, shared by B2, B3, and B4, and copied into `src/signal4orge/model/spec.py`: 300 trees, learning rate 0.05, 31 leaves, at least 200 rows per leaf, L2 penalty 1.0, `random_state` 0. HistGradientBoosting leaves a missing value as missing. It does not median-fill. The production champion, fit on 142,575 rows, stopped at 273 of the 300 allowed trees because scikit-learn turns early stopping on once a fit has more than 10,000 rows. That default was not written into the protocol. A revised spec should set `early_stopping` explicitly.

### What actually moved

**B0 already ranks.** Mean quarter AUC 0.746 and a riskiest-tenth hit rate of 29.7%, against a 10% base rate. Volatility is a real baseline. Every later rung has to beat it, not a coin flip.

**B1 is a small, real step.** Mean quarter AUC 0.764, hit rate 31.1%. Distance from the high, idiosyncratic volatility, beta, and the three-month change add something the single volatility number misses. The step is about two points of AUC. It is enough to keep the five-feature logit as the baseline a tree has to clear.

**B2 is the large step.** Mean quarter AUC 0.785, hit rate 33.0%, Brier skill 0.095. The full panel and the tree are doing the work the logits cannot: interactions, and the filing fields, with missing values left missing. This is the rung that justifies the panel.

**B3 wins the selection rule by a small margin.** Mean quarter AUC 0.788, hit rate 33.6%. The precise screening means used for the freeze are B2 0.7847 and B3 0.7879. The rule is: freeze B4 on B3 if B3's mean per-quarter screening AUC is higher than B2's. Otherwise freeze B4 on B2. There is no other knob. On 7 December 2026 that comparison selected B3, so the frozen model is B4 built on B3: the tree, the 39 features, and the isotonic map. Bar 5 of confirmation later agreed, barely: B3 0.828 versus B2 0.827. The size features stay. They are not the reason the model works.

**The ablation says where the signal sits.** Dropping one group from B3, screening mean quarter AUC versus B3:

| Group removed | Change in mean quarter AUC |
|---|---|
| Price and risk (11 features) | −0.0279 |
| Filing overlay (6) | −0.0102 |
| Size and liquidity (10) | −0.0032 |
| Fundamentals (12) | +0.0001 |

Price and risk carry the ranking. The filing overlay is the next piece, mostly how late the filing is. Size is a small, consistent edge and the reason those columns stay in the extract. Fundamentals, as a block, do not move screening AUC. They stay because the protocol froze the full B3 list. Dropping them after seeing this table would be a new study.

Permutation importance on test year 2023, 20,000-row sample, tells the same story at the column level. `idio_vol` drops AUC by 0.0885. `dist_52w_high_pct` drops it by 0.0277. `filing_delay_days` drops it by 0.0188. The next columns, including `log_price` and `n_gaap_tags_present`, are under 0.01. Idiosyncratic volatility is the feature you would mention first if someone asks what the model is looking at. It is the part of volatility that SPY does not explain, which is why B1's extra risk features beat B0 and why the price-and-risk ablation hurts.

**B4 trades a little rank AUC for a probability you can read.** Screening mean quarter AUC falls from 0.788 (B3) to 0.786 (B4). Pooled AUC falls from 0.781 to 0.769. That is expected. Isotonic regression is a monotone map from raw scores to observed frequencies. It is fit like this, for a test window that starts at quarter Q:

1. Fit a preview tree on all training quarters before the last four.
2. Score those last four quarters with the preview tree. Those rows were not in the preview fit.
3. Fit an isotonic regression of the true `y_bottom10` on those raw scores. The map stays between 0 and 1, and it may only stay flat or rise.
4. Refit the tree that will be saved on all of the training rows, including those four quarters.
5. At prediction time, the saved tree produces a raw score and the map rescales it.

A raw tree score of 0.40 is not automatically "40% of similar stocks finished in the worst 10%." The last four training quarters supply that rate. Confirmation is where this trade pays: B4's pooled AUC is 0.823 against uncalibrated B3 at 0.826, and B4's Brier skill is +0.148 against B3's +0.137. The reliability table on 2024–2025 tracks the diagonal: the top probability tenth has a mean prediction of 0.353 and an observed rate of 0.369.

Notebook 02 loads these tables. Notebook 03 refits only B0 and B4 on 2023, so you can see one fold of `walk_forward_predict` without replaying the ten-year screen. Notebook 04 walks the B0 fit itself: the split, the clip-fill-scale prep, the logistic regression, and the ten screening years.

## 5. Confirmation, scored once

Go requires bars 1 through 4 on the frozen model, 2024–2025, 34,526 rows. Bar 5 only decides whether the size features stay.

| Bar | Requirement | Frozen B4 | Passed |
|---|---|---|---|
| 1 | Pooled AUC at least 0.75, and no non-crash quarter below 0.65 | AUC 0.823. Lowest non-crash quarter 0.783 (2025Q3) | yes |
| 2 | Riskiest tenth lands in the worst 10% at least 30% of the time | 37.0% | yes |
| 3 | Brier skill above 0, against the training base rate | +0.148 | yes |
| 4 | Dropping the riskiest two tenths from random 20-stock portfolios cuts the within-quarter spread by at least 25%, and mean log growth falls by no more than 0.2 percentage points | Spread cut 28.7%. Log growth changed by +0.40 points | yes |
| 5 | B3's mean per-quarter AUC beats B2's | 0.828 versus 0.827 | yes |

A crash quarter, the exception allowed in bar 1, is a nowcast quarter in which SPY returned −15% or worse. None of the confirmation quarters needed that exception.

The investor reading of the same window: the riskiest tenth had a median quarterly return of −12.5%, a 34.6% chance of losing 25% or more, and a 9.9% chance of gaining 50% or more. The safest tenth had a median of +1.7%, a 0.6% chance of that loss, and a 0.1% chance of that gain. Leaving the riskiest two tenths out of random 20-stock portfolios narrowed the spread between portfolios. It did not show a higher average return as the goal. The protocol is explicit that the question is dispersion and the typical outcome.

VIX regime at A does not break the ranking. AUC is 0.803 below 15, 0.831 between 15 and 25, and 0.838 above 25. The high-VIX bin is only 1,253 rows.

## 6. The study fit and the production champion

These are two uses of one specification.

The study's B4 is a stack of walk-forward fits, one per test year, plus the frozen feature list. `research/reports/landmine/tables/latest_scores.csv` is another study fit: every labeled quarter before 2026Q3, including Q2 2026.

`uv run signal4orge train` loads the derived frame, holds out the newest labeled quarter before the score quarter, and fits B4 once. On the current files the score quarter is 2026Q3, the holdout is Q2 2026 (4,846 stocks), and the fit runs through Q1 2026 (142,575 stocks, 64 quarters). The calibration window inside that fit is Q2 2025 through Q1 2026. The holdout numbers are rank correlation 0.201 against the negative forward return, precision 30.2% on the riskiest fifth, and a median-return gap of 12.4 percentage points. All three must be strictly better before a later challenger replaces the file.

`uv run signal4orge score` loads `models/champion/model.joblib` and ranks the 4,764 fresh Q3 2026 names. Fresh means the price date is within 7 days of TimePoint A. It does not refit. That ranking will not match `latest_scores.csv`, because the study file included the Q2 2026 holdout in its fit.

The v3 report uses this champion, not a new walk-forward. When it shows flags for an older quarter, those flags are the current champion scored on that quarter's features. They are not the out-of-sample scores from the 2014–2025 study. The report says so on the page.

## 7. What a revision would have to repeat

The pieces that stop the study from grading itself:

1. Start from the same three dumps, or name the table you are adding. Sentiment, news, and sector were available and were left out.
2. Rebuild labels from bars, and decide which statuses are usable before looking at accuracy.
3. Keep the split correction, or replace `size_validation.json` with a new check that you show.
4. Name the target before fitting. `y_bottom10` is a within-quarter rank.
5. Write the ladder, the windows, and the hyperparameters before fitting. B0 and B1 are the baseline a more complicated model has to beat.
6. Use an expanding walk-forward whose training labels are finished before the test quarter starts. Name the screening years and the confirmation years in advance.
7. Freeze one specification on the screening window. Score the confirmation window once.
8. If that specification clears its bars, fit the production champion the way `ModelTrainer` does: one fit through the quarter before the holdout, hold out the newest finished quarter, and score the live quarter only after the champion is saved.

Changing `max_iter` or the feature list inside `spec.py` and rerunning `signal4orge train` produces a new fit of a different model. It does not repeat the screen-and-confirm argument that justified B4.

## Where to look

| Question | Place |
|---|---|
| The rules, written first | [research/landmine/PROTOCOL.md](../landmine/PROTOCOL.md) |
| The build narrative this guide compresses | [research/reports/b4_build.md](../reports/b4_build.md) |
| Screening and confirmation tables | [research/reports/landmine/summary.md](../reports/landmine/summary.md) and `research/reports/landmine/tables/` |
| Frozen feature list | [research/reports/landmine/frozen_model.json](../reports/landmine/frozen_model.json) |
| How to rebuild a row from Yahoo and EDGAR | [extraction_pipeline.md](extraction_pipeline.md) |
| One fold, actually fit | [notebooks/03_refit_one_year.ipynb](notebooks/03_refit_one_year.ipynb) |
| How B0 is trained, step by step | [notebooks/04_train_b0.ipynb](notebooks/04_train_b0.ipynb) |
| How B0 is trained for the high-mover report | [notebooks/05_train_b0_high_mover.ipynb](notebooks/05_train_b0_high_mover.ipynb) |
