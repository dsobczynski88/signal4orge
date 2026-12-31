# Fundamentals rebuild from 2012

The 2012–2024 goldmine rows were thin even though the EDGAR statements were already on disk. This note walks the local repair. It does not pull a new historical EDGAR dump.

## What went wrong

A goldmine row is scored at TimePoint A. The fundamentals on that row are looked up at the fiscal period end chosen for the post quarter.

`resolve_fiscal_period_end` used to keep the calendar-quarter `period_end` with the earliest periodic filed date. DEI cover-page `EntityCommonStockSharesOutstanding` dates often fall in the next calendar quarter and were filed with the previous 10-Q or 10-K. Those cover dates beat the real quarter-end. Income and balance-sheet facts were then read on a day that had only a share count, so ratios such as `roa` stayed null.

On the labeled $2 billion universe, 2012–2024 `roa` was missing on about 72% of rows. 2025–2026 `roa` was missing on about 26%.

## The period-end rule now

A candidate `period_end` stays only when that date has at least one us-gaap statement fact, not only `EntityCommonStockSharesOutstanding`. Among those candidates, the earliest-filed rule still wins. Ties go to the richer tag set, then the later `period_end`.

TimePoint A, the filing overlay, and the 12 fundamental ratios all use that same helper. A later thin comparative still loses to the earlier real period.

## The local recompute

The repair reads the facts already stored, caches them as `data/derived/fundamentals_facts.parquet`, and rewrites panel rows from 2012 on:

```powershell
uv run python -m research.landmine.recompute_fundamentals
uv run python -m research.landmine.labels
uv run python -m research.landmine.size_features
```

`recompute_fundamentals` rewrites the 12 fundamental columns and the filing overlay: `n_gaap_tags_present`, form flags, `filing_delay_days`, `timepoint_a`, and `filing_form`. Yahoo price and risk columns stay put when stored TimePoint A does not move. If TimePoint A moved on a material number of rows, labels and the price features for those rows are rebuilt, because the goldmine label and `fresh_at_a` are measured from A.

Do not recopy `feature_panel.csv` through `research.landmine.prepare`. That CSV still holds the sparse 2012–2024 ratios.

`size_features` then rebuilds `book_to_market_fixed` and `earnings_yield_fixed` from the restored panel values. `load_frame()` feeds those corrected columns to the goldmine model.

## Live quarters

Extract now writes `facts.parquet` beside the quarter panel, so a later correction does not need another EDGAR pull. After the resolver fix, the live folders were force-refreshed:

```powershell
uv run signal4orge extract --quarter 2026Q3 --force
uv run signal4orge extract --quarter 2026Q4 --force
```

Daily extract after that omits `--force`. The daily landing path is in [daily-pull.md](daily-pull.md).

## What stayed missing

Genuine gaps stay null. The rebuild does not fill them with zeros:

- missing `GrossProfit`, common in Financial Services and Utilities
- missing debt tags
- incomplete trailing four-quarter net income
- 20-F IFRS statements

After the local recompute, 2012–2026 goldmine `roa` missingness is about 5%, not the old ~72%. Today's goldmine prep leaves those remaining nulls in place. The tree can split on missingness.

## What this repair does not do

It does not change the goldmine label, the $2 billion universe, or the 39+sector feature list. After the panel was verified, `research.reports.goldmine.study` was rerun on the restored fundamentals. Mean quarter AUC on that rerun is 0.707, against 0.702 on the 26 Dec fit that still saw the thin 2012–2024 ratios.

The EDA notebook that inspects the restored training table is `notebooks/01_eda_goldmine.ipynb`. The follow-on notebook that applies the EDA extras and scores them is `notebooks/02_goldmine_prep_and_models.ipynb`. The source-code decision after those scores is [goldmine-prep-recommendations.md](goldmine-prep-recommendations.md).
