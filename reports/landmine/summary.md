# Landmine study: summary

**Verdict: GO.** The frozen model (B4: gradient-boosted trees on B3's 39 features, with isotonic calibration) was scored once on the sealed 2024-2025 window. Pooled AUC there was 0.823. Its riskiest tenth of names landed in the quarter's worst 10% at a rate of 37.0%, against a 10% chance rate. Brier skill was +0.148.

The score separates risk; it does not forecast return. In the confirmation window, the riskiest tenth had a median quarterly return of -12.5%, a 34.6% chance of losing 25% or more, and a 9.9% chance of gaining 50% or more. The safest tenth: median +1.7%, loss chance 0.6%, gain chance 0.1%. Leaving the riskiest two tenths out of random 20-stock portfolios cut the spread between portfolios by 29% and changed mean log growth by +0.40 percentage points per quarter.

## Go/no-go (confirmation 2024-2025)

| bar | result | passed |
|---|---|---|
| 1. Pooled AUC >= 0.75 and no non-crash quarter below 0.65 | AUC 0.823; lowest non-crash quarter 0.783 | yes |
| 2. Riskiest tenth's hit rate >= 30% | 37.0% | yes |
| 3. Brier skill > 0 | +0.148 | yes |
| 4. Spread cut >= 25% and log growth down <= 0.2 pp per quarter | spread cut 28.7%; log growth change +0.40 pp | yes |
| 5. B3 beats B2 on mean per-quarter AUC (keeps size features; does not block go) | B3 0.828 vs B2 0.827 | yes |

Go requires bars 1 to 4. Bar 5 decides only whether the size and liquidity features stay.

![Per-quarter AUC](figures/quarter_auc.png)

## What was tested

- **Rows:** one company and nowcast quarter each, with features as of TimePoint A (the filing date or the quarter start, whichever is later).
- **Target:** whether the return from A to the end of the nowcast quarter falls in the worst 10% of that quarter's names.
- **Protocol:** the target, model ladder, hyperparameters, and bars were fixed in [PROTOCOL.md](../../research/landmine/PROTOCOL.md) before any fit. Screening covered 2014-2023; 2024-2025 stayed sealed until the frozen model was recorded.

## Data fixes that changed the inputs

- **Labels rebuilt from bars:** the rebuild matches every usable stored `forward_return` exactly, but 6,854 stored labels were dropped. 3,060 of them are the 2022Q3-Q4 rows whose "zero" return came from about 2,000 tickers having no bars from mid-June 2022. The rest sit on download holes, where the stored return was measured over a partial window. 147,940 rows carry a usable label. See [label_audit.md](label_audit.md).
- **Split leak in the panel's valuation features:** Yahoo closes are split-adjusted to 2026, while EDGAR share counts are as reported. The panel's `book_to_market` and `earnings_yield` therefore carry information about future splits. Correcting it lowered `book_to_market`'s mean rank correlation with forward return from +0.0707 to +0.0478. The study uses the corrected values. See [size_features.md](size_features.md).
- **Size and liquidity features:** dollar volume, Amihud illiquidity, zero-volume days, split-corrected market cap, as-traded price, and turnover. The split correction reproduced 8 known mega-cap splits and 6 published market caps within 1%.

## Screening (2014-2023)

| model | kind | features | rows | AUC | PR-AUC | mean quarter AUC | lowest quarter AUC | quarters above 0.70 | riskiest-tenth hit rate | riskiest-fifth hit rate | Brier skill |
|---|---|---|---|---|---|---|---|---|---|---|---|
| B0 | logit | 1 | 89,342 | 0.735 | 0.229 | 0.746 | 0.520 | 0.850 | 0.297 | 0.242 | 0.040 |
| B1 | logit | 5 | 89,342 | 0.754 | 0.248 | 0.764 | 0.587 | 0.850 | 0.311 | 0.259 | 0.056 |
| B2 | hgb | 29 | 89,342 | 0.777 | 0.279 | 0.785 | 0.657 | 0.925 | 0.330 | 0.269 | 0.095 |
| B3 | hgb | 39 | 89,342 | 0.781 | 0.290 | 0.788 | 0.662 | 0.925 | 0.336 | 0.270 | 0.102 |
| B4 | hgb + isotonic | 39 | 89,342 | 0.769 | 0.273 | 0.786 | 0.659 | 0.925 | 0.333 | 0.271 | 0.093 |

Feature-group ablations (B3 minus one group):

| dropped_group | features_left | mean quarter AUC | change vs B3 |
|---|---|---|---|
| price_risk | 28 | 0.7600 | -0.0279 |
| fundamentals | 27 | 0.7880 | 0.0001 |
| filing_overlay | 33 | 0.7777 | -0.0102 |
| size_liquidity | 29 | 0.7847 | -0.0032 |

Top 10 features by permutation importance (test year 2023):

| feature | group | auc_drop | auc_drop_sd |
|---|---|---|---|
| idio_vol | price_risk | 0.0885 | 0.0026 |
| dist_52w_high_pct | price_risk | 0.0277 | 0.0009 |
| filing_delay_days | filing_overlay | 0.0188 | 0.0018 |
| log_price | size_liquidity | 0.0068 | 0.0007 |
| n_gaap_tags_present | filing_overlay | 0.0062 | 0.0008 |
| filing_form_10q | filing_overlay | 0.0043 | 0.0007 |
| log_amihud_60d | size_liquidity | 0.0039 | 0.0003 |
| filing_return | price_risk | 0.0024 | 0.0003 |
| mom_12_1 | price_risk | 0.0024 | 0.0005 |
| price_3m_change_pct | price_risk | 0.0024 | 0.0003 |

Secondary targets, screening only:

| target | model | base rate | AUC | mean quarter AUC | lowest quarter AUC | lowest quarter | riskiest-tenth hit rate |
|---|---|---|---|---|---|---|---|
| y_loss25 | B3 | 0.081 | 0.727 | 0.832 | 0.474 | 2020Q1 | 0.229 |
| y_excess_loss25 | B3 | 0.073 | 0.813 | 0.843 | 0.609 | 2020Q1 | 0.230 |

## Confirmation (2024-2025)

| model | kind | features | rows | AUC | PR-AUC | mean quarter AUC | lowest quarter AUC | quarters above 0.70 | riskiest-tenth hit rate | riskiest-fifth hit rate | Brier skill |
|---|---|---|---|---|---|---|---|---|---|---|---|
| B0 | logit | 1 | 34,526 | 0.787 | 0.270 | 0.790 | 0.752 | 1.000 | 0.316 | 0.268 | 0.065 |
| B1 | logit | 5 | 34,526 | 0.800 | 0.279 | 0.801 | 0.750 | 1.000 | 0.324 | 0.283 | 0.094 |
| B2 | hgb | 29 | 34,526 | 0.824 | 0.331 | 0.827 | 0.778 | 1.000 | 0.375 | 0.300 | 0.132 |
| B3 | hgb | 39 | 34,526 | 0.826 | 0.341 | 0.828 | 0.784 | 1.000 | 0.374 | 0.299 | 0.137 |
| B4 | hgb + isotonic | 39 | 34,526 | 0.823 | 0.332 | 0.826 | 0.783 | 1.000 | 0.370 | 0.298 | 0.148 |

Per-quarter AUC:

| quarter | B0 | B1 | B2 | B3 | B4 |
|---|---|---|---|---|---|
| 2024Q1 | 0.785 | 0.788 | 0.814 | 0.816 | 0.813 |
| 2024Q2 | 0.819 | 0.824 | 0.846 | 0.849 | 0.846 |
| 2024Q3 | 0.791 | 0.811 | 0.828 | 0.827 | 0.821 |
| 2024Q4 | 0.773 | 0.791 | 0.817 | 0.817 | 0.816 |
| 2025Q1 | 0.791 | 0.779 | 0.841 | 0.839 | 0.838 |
| 2025Q2 | 0.776 | 0.813 | 0.829 | 0.838 | 0.836 |
| 2025Q3 | 0.752 | 0.750 | 0.778 | 0.784 | 0.783 |
| 2025Q4 | 0.833 | 0.847 | 0.861 | 0.857 | 0.856 |

Lowest B4 quarter: 2025Q3 at 0.783.

### Calibration

| probability_tenth | rows | mean_predicted | observed |
|---|---|---|---|
| 0 | 3,453 | 0.003 | 0.008 |
| 1 | 3,453 | 0.013 | 0.010 |
| 2 | 3,452 | 0.020 | 0.009 |
| 3 | 3,453 | 0.022 | 0.019 |
| 4 | 3,452 | 0.038 | 0.043 |
| 5 | 3,453 | 0.055 | 0.063 |
| 6 | 3,452 | 0.088 | 0.101 |
| 7 | 3,453 | 0.148 | 0.159 |
| 8 | 3,452 | 0.205 | 0.217 |
| 9 | 3,453 | 0.353 | 0.369 |

![Calibration](figures/reliability.png)

### By VIX level at TimePoint A

| vix_regime | rows | auc | quarter_auc_mean | top10_hit_rate |
|---|---|---|---|---|
| VIX 15-25 | 22,772 | 0.831 | 0.837 | 0.357 |
| VIX<15 | 10,501 | 0.803 | 0.795 | 0.450 |
| VIX>25 | 1,253 | 0.838 | 0.860 | 0.339 |

### Outcomes by predicted-risk tenth

Each statistic is computed within a quarter, then averaged. Returns are clipped to -100% / +500%.

| risk_tenth | mean_return | median_return | mean_log_growth | loss_25_or_worse | gain_50_or_better | target_rate |
|---|---|---|---|---|---|---|
| 0 | 0.019 | 0.017 | 0.015 | 0.006 | 0.001 | 0.006 |
| 1 | 0.019 | 0.014 | 0.014 | 0.006 | 0.003 | 0.012 |
| 2 | 0.021 | 0.012 | 0.015 | 0.005 | 0.002 | 0.010 |
| 3 | 0.024 | 0.015 | 0.015 | 0.011 | 0.009 | 0.019 |
| 4 | 0.027 | 0.006 | 0.010 | 0.030 | 0.017 | 0.035 |
| 5 | 0.032 | 0.003 | 0.006 | 0.056 | 0.032 | 0.062 |
| 6 | 0.046 | -0.006 | 0.001 | 0.098 | 0.062 | 0.102 |
| 7 | 0.057 | -0.023 | -0.016 | 0.146 | 0.074 | 0.160 |
| 8 | 0.038 | -0.038 | -0.048 | 0.199 | 0.098 | 0.220 |
| 9 | -0.028 | -0.125 | -0.185 | 0.346 | 0.099 | 0.372 |

![Deciles](figures/deciles.png)

### Random 20-stock portfolios

400 random portfolios per quarter, from the whole universe and from the universe minus the riskiest two tenths.

| pool | quarters | mean_return | median_return | p5_return | share_worse_than_minus15 | spread_within_quarter | mean_log_growth |
|---|---|---|---|---|---|---|---|
| all | 8 | 0.0262 | 0.0192 | -0.1023 | 0.0025 | 0.0760 | 0.0221 |
| ex_top2 | 8 | 0.0290 | 0.0282 | -0.0763 | 0.0000 | 0.0542 | 0.0261 |

![Portfolios](figures/portfolio.png)

## Latest quarter (2026Q3)

The frozen model, refit on every labeled quarter before 2026Q3, scored 4,764 names. `realized_return_if_known` is filled only where that quarter's return has already finished in the bars dump.

Highest risk:

| ticker | p_bottom10 | volatility_30d | market_cap_usd_bn | price | dist_52w_high_pct | realized_return_if_known |
|---|---|---|---|---|---|---|
| SDOT | 0.800 | 0.631 | 0.131 | 72.000 | -0.813 |  |
| DFNS | 0.787 | 0.077 | 0.015 | 19.750 | -0.993 |  |
| JAGX | 0.750 | 0.070 |  | 3.040 | -0.992 |  |
| LESL | 0.750 | 0.140 | 0.090 | 9.580 | -0.475 |  |
| ARAI | 0.585 | 0.059 | 0.016 | 0.411 | -0.969 |  |
| NRDY | 0.585 | 4.286 | 1.596 | 12.630 | 0.000 |  |
| PFSA | 0.585 | 1.457 | 0.002 | 13.570 | -0.997 |  |
| FABC | 0.585 | 0.108 | 0.005 | 3.550 | -0.578 |  |
| NMEX | 0.585 | 0.282 | 0.010 | 0.090 | -0.625 |  |
| MEDS | 0.585 | 0.102 | 0.004 | 1.490 | -0.983 |  |
| EMAT | 0.585 | 0.088 | 1.735 | 2.790 | -0.853 |  |
| SYRA | 0.585 | 0.183 | 0.012 | 0.870 | -0.171 |  |
| EDGM | 0.585 | 0.235 | 0.004 | 0.001 | -0.989 |  |
| VEEE | 0.585 | 0.063 | 0.003 | 5.720 | -0.979 |  |
| ERNA | 0.585 | 0.065 | 0.008 | 6.700 | -0.929 |  |

Lowest risk:

| ticker | p_bottom10 | volatility_30d | market_cap_usd_bn | price | dist_52w_high_pct | realized_return_if_known |
|---|---|---|---|---|---|---|
| SSB | 0.000 | 0.014 | 10.191 | 105.090 | -0.025 |  |
| SYBT | 0.000 | 0.016 | 2.654 | 85.430 | -0.030 |  |
| FHN | 0.000 | 0.013 |  | 25.490 | -0.028 |  |
| AUB | 0.000 | 0.014 | 6.023 | 42.440 | -0.022 |  |
| FBK | 0.000 | 0.012 | 3.054 | 61.100 | -0.008 |  |
| CRBD | 0.000 | 0.004 | 9.776 | 21.930 | -0.131 |  |
| FSBW | 0.000 | 0.016 | 0.316 | 42.610 | -0.059 |  |
| PRI | 0.000 | 0.012 | 10.085 | 326.410 | 0.000 |  |
| CFR | 0.000 | 0.012 | 10.161 | 163.490 | -0.021 |  |
| COFS | 0.000 | 0.017 | 0.508 | 34.000 | -0.018 |  |
| QNBC | 0.000 | 0.003 | 0.219 | 43.930 | -0.024 |  |
| RMBI | 0.000 | 0.013 | 0.168 | 15.990 | -0.012 |  |
| AFG | 0.000 | 0.014 | 12.166 | 146.730 | -0.013 |  |
| BOKF | 0.000 | 0.012 | 8.792 | 144.690 | 0.000 |  |
| ENBP | 0.000 | 0.014 | 0.166 | 29.020 | -0.018 |  |

Full list: [tables/latest_scores.csv](tables/latest_scores.csv).

## Caveats

- **Delistings are mostly missing:** Yahoo has little history for delisted tickers, so the worst outcomes are under-represented. The score's behavior on bankruptcies and delistings is untested.
- **Universe change:** the panel covers about 1,300 names a year before 2019 and about 5,000 after. Most confirmation-window names are small and illiquid.
- **Not a return forecast:** the riskiest names have lottery-like payoffs (a negative median, a fat right tail). Avoiding them narrows outcomes; it is not shown to raise average return.
- **Overlapping, uneven horizons:** each row's horizon runs from its own TimePoint A to the quarter end, so horizons differ in length and overlap across companies. The portfolio simulation is a dispersion check, not a backtest with costs.
