# Size and liquidity features

Built for 189,269 panel rows from the bars on or before each row's TimePoint A and from EDGAR share counts filed on or before A.

## Coverage on eligible rows

| feature | filled_on_eligible_rows |
|---|---|
| log_dollar_volume_30d | 0.993 |
| log_dollar_volume_60d | 0.993 |
| log_dollar_volume_120d | 0.993 |
| log_amihud_60d | 0.986 |
| zero_volume_share_60d | 0.993 |
| dollar_volume_trend_60d | 0.942 |
| log_market_cap | 0.894 |
| log_price | 1.000 |
| price_under_5 | 1.000 |
| turnover_60d | 0.888 |

## Inferred splits

The share series uses one concept per CIK (198,222 observations across 6,346 CIKs). Consecutive counts that differ by a split ratio (within 3%, up to 500x) are treated as splits, after dropping single observations that jump and revert. 4,587 splits were inferred. Some will be share issuances (a SPAC merger that doubles the count, for example) that happen to land near a split ratio. Such a false split shifts the market cap of that company's earlier rows by the inferred factor. The checks below cover only mega caps, so errors of that kind among small caps remain possible.

| year | forward | reverse |
|---|---|---|
| 2008 | 2 | 0 |
| 2009 | 6 | 1 |
| 2010 | 16 | 7 |
| 2011 | 65 | 22 |
| 2012 | 86 | 60 |
| 2013 | 115 | 53 |
| 2014 | 139 | 45 |
| 2015 | 115 | 86 |
| 2016 | 103 | 94 |
| 2017 | 122 | 81 |
| 2018 | 131 | 81 |
| 2019 | 142 | 140 |
| 2020 | 231 | 100 |
| 2021 | 265 | 91 |
| 2022 | 149 | 172 |
| 2023 | 183 | 266 |
| 2024 | 231 | 294 |
| 2025 | 303 | 320 |
| 2026 | 144 | 125 |

## Validation against known splits

| ticker | split_date | factor | found | inferred_multipliers |
|---|---|---|---|---|
| AAPL | 2014-06-09 | 7.000 | yes | 7 |
| AAPL | 2020-08-31 | 4.000 | yes | 4 |
| NVDA | 2021-07-20 | 4.000 | yes | 4 |
| NVDA | 2024-06-10 | 10.000 | yes | 10 |
| TSLA | 2020-08-31 | 5.000 | yes | 5 |
| TSLA | 2022-08-25 | 3.000 | yes | 3 |
| AMZN | 2022-06-06 | 20.000 | yes | 20 |
| GOOGL | 2022-07-18 | 20.000 | yes | 20 |

## Validation against published market caps

`naive` is close times as-reported shares, which is what the panel's `book_to_market` and `earnings_yield` use.

| ticker | timepoint_a | expected_usd_bn | reconstructed_usd_bn | naive_usd_bn | within_tolerance |
|---|---|---|---|---|---|
| AAPL | 2020-10-30 | 1,850 | 1,848 | 1,848 | yes |
| MSFT | 2021-07-29 | 2,150 | 2,154 | 2,154 | yes |
| NVDA | 2021-07-01 | 500 | 501 | 13 | yes |
| NVDA | 2024-07-01 | 3,050 | 3,063 | 306 | yes |
| TSLA | 2020-10-26 | 400 | 398 | 133 | yes |
| AMZN | 2022-07-29 | 1,370 | 1,374 | 1,374 | yes |

**Split correction validated: yes.** Market cap, as-traded price, low-price flag, turnover, and the corrected book-to-market and earnings yield are used.

## Effect on the panel's book-to-market and earnings yield

6,614 of 52,634 rows with `book_to_market` are affected: 3,212 belong to companies that split forward later (book-to-market overstated), and 3,402 to companies that reverse split later (understated). Mean per-quarter rank correlation with forward return over 65 quarters: panel version +0.0707, corrected +0.0478.

Median forward return on eligible rows, by what the company did later:

| group | rows | median |
|---|---|---|
| later forward split | 9,352 | 0.0030 |
| later reverse split | 12,528 | -0.0577 |
| no later split | 126,060 | 0.0025 |

Whether a company splits later is future information. The uncorrected features carry some of it: book-to-market is overstated for later forward splitters and understated for later reverse splitters. The study therefore uses the corrected versions.
