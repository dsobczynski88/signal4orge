# Label audit

Rebuilt `forward_return` from `market_daily_bars`, using the same definition as signalforge3: the last close on or before the nowcast quarter end, divided by the last close on or before TimePoint A, minus one. The panel has 193,684 rows after dropping the pre-2010 Apple rows.

## Status of every row

| label_status | rows | stored_label_present | share |
|---|---|---|---|
| ok | 151,952 | 147,812 | 0.785 |
| gap | 24,466 | 3,303 | 0.126 |
| no_bars | 7,991 | 5 | 0.041 |
| unfinished | 4,800 | 0 | 0.025 |
| stale_at_a | 3,915 | 3,336 | 0.020 |
| split_break | 347 | 332 | 0.002 |
| fetch_boundary | 205 | 0 | 0.001 |
| ended_early | 7 | 0 | 0.000 |
| no_horizon_bars | 1 | 0 | 0.000 |

Only `ok` and `ended_early` rows carry targets.

## Agreement with the stored label

On the 147,812 rows where the stored and rebuilt returns both exist, **98.8%** agree to within 1e-6.

## Stored zero returns

The stored `forward_return` is exactly zero on 7,667 rows. The table shows quarters with at least 100 such rows, split by rebuilt status:

| quarter | gap | no_bars | ok | split_break | stale_at_a |
|---|---|---|---|---|---|
| 2021Q1 | 165 | 0 | 49 | 0 | 0 |
| 2022Q1 | 211 | 0 | 71 | 0 | 0 |
| 2022Q2 | 49 | 0 | 31 | 0 | 20 |
| 2022Q3 | 0 | 0 | 39 | 0 | 1,477 |
| 2022Q4 | 0 | 0 | 37 | 0 | 1,511 |
| 2023Q1 | 263 | 0 | 66 | 0 | 5 |
| 2024Q1 | 233 | 0 | 82 | 0 | 3 |
| 2024Q3 | 26 | 0 | 94 | 0 | 2 |
| 2025Q1 | 267 | 0 | 100 | 1 | 1 |
| 2025Q2 | 24 | 0 | 89 | 1 | 4 |
| 2025Q3 | 11 | 0 | 96 | 3 | 7 |
| 2025Q4 | 4 | 0 | 96 | 0 | 4 |
| 2026Q1 | 303 | 0 | 142 | 0 | 7 |
| 2026Q2 | 6 | 1 | 106 | 1 | 7 |

The 2022Q3 and 2022Q4 zeros come from a hole in the bars: 3,063 rows in those quarters have no bar within 7 days of A. About 2,000 tickers have no bars from mid-June 2022 until a later download window. Neither the price at A nor the price features can be trusted for those rows, so they are excluded rather than repaired.

## Rows with no stored label

Of the 38,896 rows with a null stored `forward_return`, the rebuild recovers **4,147**. Their rebuilt statuses:

| label_status | rows |
|---|---|
| gap | 21,163 |
| no_bars | 7,986 |
| unfinished | 4,800 |
| ok | 4,140 |
| stale_at_a | 579 |
| fetch_boundary | 205 |
| split_break | 15 |
| ended_early | 7 |
| no_horizon_bars | 1 |

Most are download holes (`gap`), tickers with no bars, or horizons past the end of a download window (`fetch_boundary`). Yahoo returns little or no history for delisted tickers, so a delisting loss is usually invisible here. The `ended_early` status catches only the few tickers whose bars stop on a date that is not a download boundary (7 rows). The worst outcomes are therefore under-represented, and this study cannot say how the score performs on delistings.

The stored labels also include 3,303 `gap` rows and 3,336 `stale_at_a` rows. Those stored returns were measured over a partial or stale window and are dropped here.

## Split-adjustment breaks

37,235 day-over-day jumps sit within 3% of a split ratio, across 2,505 tickers. 238 of them straddle a change in download day, and 2,086 are upward jumps of 4.5x or more, the signature of an unadjusted reverse split. Both kinds are treated as breaking; a horizon containing one gets `split_break`. Other near-ratio jumps (mostly −50% or −67% days) are kept, because real moves of that size happen.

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
| 2019 | 12,486 | 0.836 | 0.839 | 0.001 |
| 2020 | 16,823 | 0.758 | 0.760 | 0.004 |
| 2021 | 18,132 | 0.792 | 0.801 | 0.002 |
| 2022 | 19,020 | 0.588 | 0.833 | 0.013 |
| 2023 | 19,689 | 0.812 | 0.840 | 0.311 |
| 2024 | 20,412 | 0.820 | 0.835 | 0.069 |
| 2025 | 21,031 | 0.842 | 0.865 | 0.001 |

## Targets on eligible rows

151,959 rows are eligible: usable status, in a quarter with at least 50 usable names.

| target | base_rate |
|---|---|
| y_bottom10 | 0.100 |
| y_loss25 | 0.082 |
| y_excess_loss25 | 0.080 |

## Declared crash quarters

Nowcast quarters where SPY returned -15% or worse: 2008Q4, 2020Q1, 2022Q2.
