# Label audit

Rebuilt `forward_return` from `market_daily_bars`, using the same definition as signalforge3: the last close on or before the nowcast quarter end, divided by the last close on or before TimePoint A, minus one. The panel has 189,269 rows after dropping the pre-2010 Apple rows.

## Status of every row

| label_status | rows | stored_label_present | share |
|---|---|---|---|
| ok | 147,933 | 147,933 | 0.782 |
| gap | 24,594 | 3,318 | 0.130 |
| no_bars | 7,945 | 0 | 0.042 |
| fetch_boundary | 4,219 | 0 | 0.022 |
| stale_at_a | 3,996 | 3,334 | 0.021 |
| unfinished | 350 | 0 | 0.002 |
| split_break | 224 | 202 | 0.001 |
| ended_early | 7 | 1 | 0.000 |
| no_horizon_bars | 1 | 0 | 0.000 |

Only `ok` and `ended_early` rows carry targets.

## Agreement with the stored label

On the 147,934 rows where the stored and rebuilt returns both exist, **100.0%** agree to within 1e-6.

## Stored zero returns

The stored `forward_return` is exactly zero on 7,667 rows. The table shows quarters with at least 100 such rows, split by rebuilt status:

| quarter | gap | ok | split_break | stale_at_a |
|---|---|---|---|---|
| 2021Q1 | 165 | 49 | 0 | 0 |
| 2022Q1 | 212 | 70 | 0 | 0 |
| 2022Q2 | 49 | 31 | 0 | 20 |
| 2022Q3 | 0 | 39 | 0 | 1,477 |
| 2022Q4 | 0 | 37 | 0 | 1,511 |
| 2023Q1 | 264 | 65 | 0 | 5 |
| 2024Q1 | 236 | 79 | 0 | 3 |
| 2024Q3 | 26 | 94 | 0 | 2 |
| 2025Q1 | 271 | 97 | 0 | 1 |
| 2025Q2 | 24 | 89 | 1 | 4 |
| 2025Q3 | 11 | 99 | 0 | 7 |
| 2025Q4 | 4 | 95 | 0 | 5 |
| 2026Q1 | 305 | 139 | 0 | 8 |
| 2026Q2 | 6 | 105 | 1 | 9 |

The 2022Q3 and 2022Q4 zeros come from a hole in the bars: 3,060 rows in those quarters have no bar within 7 days of A. About 2,000 tickers have no bars from mid-June 2022 until a later download window. Neither the price at A nor the price features can be trusted for those rows, so they are excluded rather than repaired.

## Rows with no stored label

Of the 34,481 rows with a null stored `forward_return`, the rebuild recovers **6**. Their rebuilt statuses:

| label_status | rows |
|---|---|
| gap | 21,276 |
| no_bars | 7,945 |
| fetch_boundary | 4,219 |
| stale_at_a | 662 |
| unfinished | 350 |
| split_break | 22 |
| ended_early | 6 |
| no_horizon_bars | 1 |

Most are download holes (`gap`), tickers with no bars, or horizons past the end of a download window (`fetch_boundary`). Yahoo returns little or no history for delisted tickers, so a delisting loss is usually invisible here. The `ended_early` status catches only the few tickers whose bars stop on a date that is not a download boundary (7 rows). The worst outcomes are therefore under-represented, and this study cannot say how the score performs on delistings.

The stored labels also include 3,318 `gap` rows and 3,334 `stale_at_a` rows. Those stored returns were measured over a partial or stale window and are dropped here.

## Split-adjustment breaks

36,786 day-over-day jumps sit within 3% of a split ratio, across 2,471 tickers. 90 of them straddle a change in download day, and 2,000 are upward jumps of 4.5x or more, the signature of an unadjusted reverse split. Both kinds are treated as breaking; a horizon containing one gets `split_break`. Other near-ratio jumps (mostly −50% or −67% days) are kept, because real moves of that size happen.

## Usable share by nowcast year

`lookback_gap` is the share of rows whose 420-day feature window has a hole longer than 10 days. Those rows keep their label, but their long-window price features (momentum, 52-week high, SMA200, beta) are measured over a shorter real span.

| now_year | rows | usable | stored_present | lookback_gap |
|---|---|---|---|---|
| 2010 | 3,349 | 0.361 | 0.361 | 0.000 |
| 2011 | 5,244 | 0.650 | 0.651 | 0.000 |
| 2012 | 5,278 | 0.919 | 0.928 | 0.000 |
| 2013 | 5,287 | 0.922 | 0.932 | 0.000 |
| 2014 | 5,289 | 0.933 | 0.941 | 0.000 |
| 2015 | 5,247 | 0.936 | 0.943 | 0.000 |
| 2016 | 5,278 | 0.941 | 0.942 | 0.000 |
| 2017 | 5,258 | 0.934 | 0.940 | 0.000 |
| 2018 | 5,319 | 0.933 | 0.940 | 0.000 |
| 2019 | 12,486 | 0.835 | 0.839 | 0.001 |
| 2020 | 16,823 | 0.757 | 0.760 | 0.004 |
| 2021 | 18,132 | 0.791 | 0.801 | 0.003 |
| 2022 | 19,020 | 0.588 | 0.833 | 0.013 |
| 2023 | 19,689 | 0.812 | 0.840 | 0.311 |
| 2024 | 20,412 | 0.819 | 0.835 | 0.069 |
| 2025 | 21,031 | 0.847 | 0.865 | 0.001 |

## Targets on eligible rows

147,940 rows are eligible: usable status, in a quarter with at least 50 usable names.

| target | base_rate |
|---|---|
| y_bottom10 | 0.100 |
| y_loss25 | 0.079 |
| y_excess_loss25 | 0.077 |

## Declared crash quarters

Nowcast quarters where SPY returned -15% or worse: 2008Q4, 2020Q1, 2022Q2.
