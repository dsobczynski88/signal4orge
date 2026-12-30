---
name: Goldmine dataset rebuild
overview: Repair the goldmine training panel from 2012 onward by fixing fiscal period-end selection and recomputing fundamentals from the EDGAR facts already on disk. Historical years need local corrections; only the live extract quarters need new API pulls.
todos:
  - id: fix-period-end
    content: Ignore DEI cover-only period ends in resolve_fiscal_period_end and add unit tests for the cover-date and thin-comparative cases
    status: completed
  - id: recompute-history
    content: Cache facts as parquet and recompute 2012+ panel fundamentals and filing overlay from local EDGAR facts
    status: completed
  - id: rebuild-size
    content: Rebuild size_features so book_to_market_fixed and earnings_yield_fixed use the restored panel values; rebuild labels only if timepoint_a moved
    status: completed
  - id: refresh-live
    content: Persist extract facts and re-pull 2026Q3 and 2026Q4 with the fixed resolver
    status: completed
  - id: verify-goldmine
    content: Verify goldmine missingness from 2012 and spot-check AAPL, MSFT, JPM, AMZN, NVDA
    status: completed
isProject: false
---

# Goldmine dataset rebuild from 2012

## Estimate

This is mainly **local correction and recompute**, not a new historical API pull.

- The EDGAR facts dump already exists at [`C:\Users\dsobc\Desktop\signalforge3\data\postgres\fundamentals_facts.csv`](C:\Users\dsobc\Desktop\signalforge3\data\postgres\fundamentals_facts.csv) (6.7 GB, written 2026-11-05). Apple’s 2024Q1 statements are in that file; the panel ratios are null because the quarter was scored at the cover-page share date.
- Daily bars already exist in [`data/derived/bars.parquet`](data/derived/bars.parquet). From 2012 on, usable-label coverage is already about 92–94% in most years ([`research/reports/landmine/label_audit.md`](research/reports/landmine/label_audit.md)).
- New EDGAR/Yahoo pulls are required only for the live folders [`data/raw/2026Q3`](data/raw/2026Q3) and [`data/raw/2026Q4`](data/raw/2026Q4), which stored panel rows, bars, and share counts, but not the full fact list.

**Time**

- Code, tests, and a facts parquet cache: about half a day.
- Historical recompute of ~180k rows from 2012 on, then `size_features`: about 2–6 hours of runtime.
- Re-extract 2026Q3 and 2026Q4: about 2–4 hours each at the current EDGAR 0.25s pace plus Yahoo’s 1s pace.
- Full path through a verified derived panel: **about 1 working day**. Add most of another day if the live extracts are included.
- Optional Yahoo repair of bar gaps (2022Q3–Q4 hole, `gap` / `fetch_boundary` rows): several more hours, and delisted names may still come back empty.

Goldmine currently trains from 2010 (`TRAIN_START_YEAR` in [`research/midlarge_return_rank.py`](research/midlarge_return_rank.py)). The panel already has 2010–2011 rows. Completeness checks will start at 2012 as requested; 2010–2011 rows can be recomputed in the same pass.

## Why the 2012–2024 goldmine rows are thin

[`load_frame()`](src/signal4orge/data/frame.py) reads [`data/derived/panel.parquet`](data/derived/panel.parquet). On the labeled $2 billion universe, 2012–2024 `roa` is missing on 72% of rows. 2025–2026 `roa` is missing on 26%.

[`resolve_fiscal_period_end`](src/signal4orge/extract/features/timepoint.py) currently keeps the calendar-quarter `period_end` with the earliest periodic `filed` date. DEI cover-page `EntityCommonStockSharesOutstanding` dates fall in the next calendar quarter and were filed on the previous 10-Q/10-K, so they beat the real quarter-end. Fundamentals then look up income and balance-sheet facts at a date that has only a share count.

A plain switch to “latest `period_end` in the quarter” would break the existing thin-comparative case in [`tests/signal4orge/extract/test_timepoint.py`](tests/signal4orge/extract/test_timepoint.py). The fix is to ignore cover-only dates, then keep the earliest-filed rule.

```mermaid
flowchart LR
  facts[fundamentals_facts.csv]
  resolver[period_end resolver]
  panel[panel.parquet fundamentals]
  size[size_features BM and EY]
  frame[load_frame goldmine inputs]
  facts --> resolver --> panel --> size --> frame
```

## 1. Fix period-end selection

In [`src/signal4orge/extract/features/timepoint.py`](src/signal4orge/extract/features/timepoint.py):

- Keep a candidate `period_end` only when that date has at least one us-gaap statement fact, not only `EntityCommonStockSharesOutstanding`.
- Among those candidates, keep the current earliest-filed rule, then richer tag set, then later `period_end`.
- Point [`resolve_timepoint_a`](src/signal4orge/extract/features/timepoint.py), [`build_fundamental_features`](src/signal4orge/extract/features/fundamentals.py), and [`n_gaap_tags_present`](src/signal4orge/extract/features/miss.py) at the same helper so A, tags, and ratios cannot drift apart again.

Add tests:

- Cover date 2024-01-19 plus fiscal end 2024-03-30 resolves to 2024-03-30.
- The existing later thin comparative still loses to the earlier real period.
- Apple-style facts recover `roa` at the March quarter-end.

## 2. Recompute the historical panel from local facts

Add a rebuild command that:

- Reads the existing facts CSV, or a parquet cache of it under `data/derived/`.
- Walks [`data/derived/panel.parquet`](data/derived/panel.parquet) from 2012 on, grouped by CIK.
- Rewrites the 12 fundamental columns, and the filing overlay (`n_gaap_tags_present`, form flags, `filing_delay_days`, `timepoint_a`, `filing_form`) from the fixed resolver.
- Leaves Yahoo price/risk columns in place when stored `timepoint_a` is unchanged.

Do **not** re-copy [`feature_panel.csv`](C:\Users\dsobc\Desktop\signalforge3\data\postgres\feature_panel.csv) through [`research/landmine/prepare.py`](research/landmine/prepare.py). That CSV still holds the sparse 2012–2024 ratios.

After the rewrite:

- Count rows whose `timepoint_a` moved. If that count is material, rerun [`research/landmine/labels.py`](research/landmine/labels.py) and the price features for those rows, because the goldmine label and `fresh_at_a` are measured from A.
- Rerun [`research/landmine/size_features.py`](research/landmine/size_features.py) so `book_to_market_fixed` and `earnings_yield_fixed` use the restored panel values. [`load_frame()`](src/signal4orge/data/frame.py) feeds those corrected columns to the goldmine model.

## 3. Refresh the live extract quarters

[`src/signal4orge/extract/run.py`](src/signal4orge/extract/run.py) currently writes `panel.parquet`, `bars.parquet`, and `shares.parquet` only. After the resolver fix:

- Persist the quarter’s fact rows as well, so a later correction does not need another EDGAR pull.
- Re-run `extract --quarter 2026Q3 --force` and `extract --quarter 2026Q4 --force`. Those two folders currently have median `n_gaap_tags_present` of 1.

These are the only required API pulls.

## 4. Completeness bar from 2012

After the rebuild, measure the labeled goldmine universe from [`research/reports/goldmine/study.py`](research/reports/goldmine/study.py) for `now_year >= 2012`:

- Spot-check AAPL, MSFT, JPM, AMZN, NVDA: `roa` present on ordinary quarters, JPM Q1 no longer systematically empty.
- 2012–2024 `roa` missingness should fall from ~72% toward the 2025–2026 band (~26%), not to zero.
- Leave genuine gaps as null: missing `GrossProfit`, missing debt tags, incomplete trailing four-quarter NI, 20-F IFRS statements. Do not fill those with zeros in this pass.

Optional later work, not required to repair the current hole: Yahoo backfill of bar gaps; IFRS tags for 20-F names; treating untagged debt as zero.

## 5. What this plan does not do

- It does not refit `research/reports/goldmine/model.joblib`. After the panel is verified, the goldmine study should be rerun so the model trains on the restored fundamentals.
- It does not change the goldmine label, the $2 billion universe, or the 39+sector feature list.
