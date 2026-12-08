# Screening results (test years 2014-2023)

Walk-forward with one refit per year; every training label finished before the test year began. The target is `y_bottom10`: finishing in the worst 10% of the nowcast quarter.

## Model ladder

| model | kind | features | rows | AUC | PR-AUC | mean quarter AUC | lowest quarter AUC | quarters above 0.70 | riskiest-tenth hit rate | riskiest-fifth hit rate | Brier skill |
|---|---|---|---|---|---|---|---|---|---|---|---|
| B0 | logit | 1 | 89,342 | 0.735 | 0.229 | 0.746 | 0.520 | 0.850 | 0.297 | 0.242 | 0.040 |
| B1 | logit | 5 | 89,342 | 0.754 | 0.248 | 0.764 | 0.587 | 0.850 | 0.311 | 0.259 | 0.056 |
| B2 | hgb | 29 | 89,342 | 0.777 | 0.279 | 0.785 | 0.657 | 0.925 | 0.330 | 0.269 | 0.095 |
| B3 | hgb | 39 | 89,342 | 0.781 | 0.290 | 0.788 | 0.662 | 0.925 | 0.336 | 0.270 | 0.102 |
| B4 | hgb + isotonic | 39 | 89,342 | 0.769 | 0.273 | 0.786 | 0.659 | 0.925 | 0.333 | 0.271 | 0.093 |

The frozen model is **B4 built on B3** (mean per-quarter AUC: B2 0.7847, B3 0.7879).

## Feature-group ablations (B3 minus one group)

| dropped_group | features_left | mean quarter AUC | change vs B3 |
|---|---|---|---|
| price_risk | 28 | 0.7600 | -0.0279 |
| fundamentals | 27 | 0.7880 | 0.0001 |
| filing_overlay | 33 | 0.7777 | -0.0102 |
| size_liquidity | 29 | 0.7847 | -0.0032 |

## Permutation importance (B3, test year 2023, top 15)

AUC lost when one feature's values are shuffled within a 20,000-row sample.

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
| price_sma200_ratio | price_risk | 0.0023 | 0.0003 |
| yoy_revenue_growth | fundamentals | 0.0022 | 0.0005 |
| log_market_cap | size_liquidity | 0.0019 | 0.0005 |
| dollar_volume_trend_60d | size_liquidity | 0.0018 | 0.0003 |
| turnover_60d | size_liquidity | 0.0017 | 0.0005 |

## Secondary targets

| target | model | base rate | AUC | mean quarter AUC | lowest quarter AUC | lowest quarter | riskiest-tenth hit rate |
|---|---|---|---|---|---|---|---|
| y_loss25 | B3 | 0.081 | 0.727 | 0.832 | 0.474 | 2020Q1 | 0.229 |
| y_excess_loss25 | B3 | 0.073 | 0.813 | 0.843 | 0.609 | 2020Q1 | 0.230 |

## Frozen model (B4) by era and VIX regime

| era | rows | auc | quarter_auc_mean | top10_hit_rate |
|---|---|---|---|---|
| 2010-2018 | 24,680 | 0.779 | 0.790 | 0.340 |
| 2019+ | 64,662 | 0.766 | 0.782 | 0.327 |

| vix_regime | rows | auc | quarter_auc_mean | top10_hit_rate |
|---|---|---|---|---|
| VIX 15-25 | 47,622 | 0.772 | 0.788 | 0.335 |
| VIX<15 | 26,367 | 0.777 | 0.787 | 0.352 |
| VIX>25 | 15,353 | 0.730 | 0.764 | 0.219 |

## Calibration (B4)

| probability_tenth | rows | mean_predicted | observed |
|---|---|---|---|
| 0 | 8,935 | 0.004 | 0.017 |
| 1 | 8,934 | 0.014 | 0.030 |
| 2 | 8,934 | 0.027 | 0.020 |
| 3 | 8,934 | 0.042 | 0.030 |
| 4 | 8,934 | 0.056 | 0.061 |
| 5 | 8,934 | 0.082 | 0.070 |
| 6 | 8,934 | 0.112 | 0.109 |
| 7 | 8,934 | 0.157 | 0.138 |
| 8 | 8,934 | 0.225 | 0.207 |
| 9 | 8,935 | 0.381 | 0.317 |

## Outcomes by predicted-risk tenth (B4, averaged over quarters)

| risk_tenth | mean_return | median_return | mean_log_growth | loss_25_or_worse | gain_50_or_better | target_rate |
|---|---|---|---|---|---|---|
| 0 | 0.008 | 0.007 | 0.003 | 0.013 | 0.001 | 0.013 |
| 1 | 0.011 | 0.008 | 0.005 | 0.016 | 0.002 | 0.014 |
| 2 | 0.011 | 0.004 | 0.003 | 0.018 | 0.003 | 0.026 |
| 3 | 0.012 | 0.006 | 0.003 | 0.022 | 0.004 | 0.034 |
| 4 | 0.015 | 0.007 | 0.004 | 0.028 | 0.008 | 0.049 |
| 5 | 0.015 | 0.001 | -0.001 | 0.044 | 0.016 | 0.075 |
| 6 | 0.022 | 0.005 | -0.000 | 0.064 | 0.025 | 0.102 |
| 7 | 0.018 | -0.009 | -0.015 | 0.091 | 0.033 | 0.144 |
| 8 | 0.024 | -0.023 | -0.027 | 0.131 | 0.055 | 0.205 |
| 9 | -0.008 | -0.072 | -0.096 | 0.239 | 0.071 | 0.335 |

## Random 20-stock portfolios (B4)

| pool | quarters | mean_return | median_return | p5_return | share_worse_than_minus15 | spread_within_quarter | mean_log_growth |
|---|---|---|---|---|---|---|---|
| all | 40 | 0.0125 | 0.0080 | -0.1305 | 0.0336 | 0.0510 | 0.0082 |
| ex_top2 | 40 | 0.0138 | 0.0127 | -0.1098 | 0.0220 | 0.0347 | 0.0107 |
