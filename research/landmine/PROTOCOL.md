# Landmine study protocol

Written before any model in this study was fit. The target, windows, model ladder, metrics, and go/no-go bars below do not change after screening starts. The only section filled in later is **Frozen model**, and it follows the selection rule stated here.

## Question

Using only information known at TimePoint A, how well can a model rank stocks by their chance of finishing in the worst tenth of the next quarter? Is that ranking calibrated and stable enough to help a personal investor avoid or size down risky holdings?

The study does not claim the score raises expected return. A screening probe on this panel found that the riskiest names have a positive mean return but a negative median. The investor question is about dispersion and the typical outcome, not the average.

## Data

- Rows come from `feature_panel.csv`: one company and one pair of adjacent calendar quarters, with features as of TimePoint A. The 9 Apple rows dated before 2010 are dropped.
- Labels are rebuilt from `market_daily_bars.csv` (`labels.py`). A row has a usable label only when its status is `ok` or `ended_early`. Rows with no bars in the horizon, a stale price at A, a split-adjustment break inside the horizon, or an unfinished horizon have no label.
- Size and liquidity features come from the same bars plus EDGAR share counts (`size_features.py`). They use only bars dated on or before TimePoint A.

## Targets

- **Primary: `y_bottom10`.** The rebuilt forward return falls in the lowest 10% of its nowcast quarter, among usable rows in quarters with at least 50 names.
- Secondary, reported but not used for go/no-go: `y_loss25` (return of −25% or worse) and `y_excess_loss25` (return minus SPY over the same dates, −25% or worse).

The primary target is relative, so a market-wide crash does not turn every name into a positive.

## Windows

- Years are nowcast years.
- **Screening:** test years 2014 through 2023.
- **Confirmation:** test years 2024 and 2025. It is scored once, after the frozen model is recorded below.
- Nowcast year 2026 is never evaluated. It is used only for the latest-quarter scoring sample in the report.

## Walk-forward

- Expanding window with one refit per test year.
- For test year Y, a training row must have a nowcast quarter earlier than Y Q1, so every training label had finished before the first test row's TimePoint A.
- Training starts with nowcast year 2010.

## Model ladder

Every model uses the same fixed settings, with no hyperparameter search.

| Model | Description |
|---|---|
| B0 | `volatility_30d` alone, through a one-feature logistic regression |
| B1 | Logistic regression on `volatility_30d`, `idio_vol`, `beta`, `dist_52w_high_pct`, and `price_3m_change_pct`. Missing values filled with the training median plus missing flags; values clipped at the training 1st and 99th percentiles, then standardized. |
| B2 | `HistGradientBoostingClassifier` on all 29 panel features. `book_to_market` and `earnings_yield` are split-corrected when that correction passes validation. |
| B3 | B2 plus the size and liquidity features |
| B4 | The better of B2 and B3 (selection rule below), plus isotonic calibration. The mapping is fitted on the last 4 training quarters, predicted by a model fit on the quarters before them. |

Gradient-boosting settings: `max_iter=300`, `learning_rate=0.05`, `max_leaf_nodes=31`, `min_samples_leaf=200`, `l2_regularization=1.0`, `random_state=0`.

## Selection rule

The frozen model is B4 built on B3 if B3's mean per-quarter screening AUC is higher than B2's. Otherwise it is B4 built on B2.

## Metrics

- **Ranking:** pooled AUC, PR-AUC, per-quarter AUC (mean, minimum, share of quarters above 0.70), and the hit rate of the riskiest tenth and fifth against the 10% chance rate.
- **Calibration:** Brier skill score against the training base rate, plus a reliability table by predicted-probability tenth.
- **Robustness:** results by era (2010–2018 versus 2019 onward) and by VIX regime at A (below 15, 15 to 25, above 25).
- **Investor:**
  - For each predicted-risk tenth, averaged over quarters: median return, mean log growth, chance of a 25% or worse loss, and chance of a 50% or better gain. Returns are clipped to between −100% and +500% for these averages.
  - Random 20-stock equal-weight portfolios, 400 draws per quarter, drawn from the whole universe and from the universe minus the riskiest two tenths. Reported: median, 5th percentile, chance of a quarter worse than −15%, spread between portfolios within a quarter, and mean log growth.

## Go/no-go bars (confirmation window, frozen model)

1. Pooled AUC of at least 0.75. No quarter below 0.65, unless it is a market-crash quarter, declared as a nowcast quarter where SPY returns −15% or worse.
2. The riskiest tenth's bottom-10% hit rate is at least 3 times chance (30%).
3. Brier skill score above 0.
4. In the 20-stock simulation, removing the riskiest two tenths cuts the spread between portfolios by at least 25%. Mean log growth drops by no more than 0.2 percentage points per quarter.
5. B3 beats B2 on mean per-quarter AUC. If it does not, the size features are not worth the extra data plumbing. This bar does not block the other four; it decides whether those features stay.

**Go** means bars 1 through 4 pass. Anything else is **no-go**, reported as is.

## Not allowed

- Looking at confirmation-window results before the frozen model is recorded.
- Changing the target, the windows, the hyperparameters, or the bars after screening starts.
- Dropping quarters from the confirmation window, other than through the label-validity rules above.

## Frozen model

Recorded by `run_study.py --stage screen` on 2026-12-07T22:31:47-06:00, before the confirmation window was scored.

- Screening mean per-quarter AUC: B2 0.7847, B3 0.7879. By the selection rule, the frozen model is **B4 built on B3**.
- Kind: `hgb` with isotonic calibration on the last 4 training quarters.
- Features (39): `dist_52w_high_pct`, `price_sma200_ratio`, `rel_volume_30d`, `price_3m_change_pct`, `beta`, `volatility_30d`, `vix_level`, `ret_1m`, `mom_12_1`, `idio_vol`, `filing_return`, `net_profit_margin`, `net_profit_margin_post`, `rev_accel_pct`, `gross_margin`, `operating_margin`, `yoy_revenue_growth`, `yoy_ni_growth`, `roa`, `accruals`, `debt_to_assets`, `book_to_market`, `earnings_yield`, `filing_delay_days`, `n_gaap_tags_present`, `filing_form_10q`, `filing_form_10k`, `filing_form_20f`, `filing_form_40f`, `log_dollar_volume_30d`, `log_dollar_volume_60d`, `log_dollar_volume_120d`, `log_amihud_60d`, `zero_volume_share_60d`, `dollar_volume_trend_60d`, `log_market_cap`, `log_price`, `price_under_5`, `turnover_60d`.
- The full specification is in `research/reports/landmine/frozen_model.json`.
