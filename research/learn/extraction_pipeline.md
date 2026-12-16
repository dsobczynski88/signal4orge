# Rebuilding a B4 row from signalforge3

This is the build brief for the extract that feeds B4. It describes the commands that already exist. It does not add a job, a scheduler, or a second feature stack inside signal4orge.

Read this with [b4_training_guide.md](b4_training_guide.md). That guide says why the columns exist. This one says which command fills them, and when to run the batch so a name can be scored on the day its TimePoint A is known.

signalforge3 owns EDGAR, Yahoo bars, and the 29-column panel. signal4orge owns the rebuilt label, the 10 size and liquidity columns, the split correction, and the champion score. The study reads three CSV dumps from `C:\Users\dsobc\Desktop\signalforge3\data\postgres`.

```mermaid
flowchart LR
  edgar[EDGAR companyfacts]
  yahoo[Yahoo bars including SPY and VIX]
  pg[(signalforge3 Postgres)]
  panel[feature_panel]
  dumps[data/postgres CSVs]
  derived[prepare labels size_features]
  score[champion score]
  edgar --> pg
  yahoo --> pg
  pg --> panel
  panel --> dumps
  pg --> dumps
  dumps --> derived --> score
```

## Which of the 39 columns come from where

Do not rebuild the panel from prices alone. Twelve fundamentals and the filing fields exist only because signalforge3 parsed EDGAR. The frozen list is in [reports/landmine/frozen_model.json](../../reports/landmine/frozen_model.json).

**Yahoo bars** (`market_daily_bars`, `adjusted = false`). Equity lookback is 420 calendar days through A. `SPY` uses the same window. `^VIX` uses 10 calendar days.

Price and risk, 11 columns, all from bars:

| Column | What it is |
|---|---|
| `dist_52w_high_pct` | Close at A versus the 52-week high |
| `price_sma200_ratio` | Close at A versus the 200-day average |
| `rel_volume_30d` | Recent volume versus its own baseline |
| `price_3m_change_pct` | Three-month price change |
| `beta` | Versus SPY |
| `volatility_30d` | 30-day volatility. This is B0's only feature |
| `vix_level` | `^VIX` at A |
| `ret_1m` | One-month return |
| `mom_12_1` | Twelve-month return, skipping the last month |
| `idio_vol` | Volatility of the residual versus SPY. The strongest single column in the 2023 permutation test |
| `filing_return` | Return around the filing, from the bars |

Size and liquidity, the price side:

| Column | Source |
|---|---|
| `log_dollar_volume_30d`, `log_dollar_volume_60d`, `log_dollar_volume_120d` | Bars on or before A |
| `log_amihud_60d`, `zero_volume_share_60d`, `dollar_volume_trend_60d` | Bars on or before A |
| `log_price`, `price_under_5` | Bars, then the split factor inferred from EDGAR share counts |
| `log_market_cap`, `turnover_60d` | Bars and EDGAR share counts, after the same split factor |

**EDGAR** (`fundamentals_facts`, plus the filing that dates A). Facts are eligible when `filed <= A`.

| Column | What it is |
|---|---|
| `net_profit_margin`, `net_profit_margin_post` | Margin level, and the margin on the post period |
| `gross_margin`, `operating_margin` | Margin level |
| `rev_accel_pct` | Revenue acceleration |
| `yoy_revenue_growth`, `yoy_ni_growth` | Year-over-year growth |
| `roa`, `accruals`, `debt_to_assets` | Return, accruals, leverage |
| `book_to_market`, `earnings_yield` | Panel values, then divided by the split factor in `size_features` |
| `filing_delay_days` | Days from the nowcast-quarter start to A. Zero when the filing was early |
| `n_gaap_tags_present` | How many of the expected GAAP tags were present |
| `filing_form_10q`, `filing_form_10k`, `filing_form_20f`, `filing_form_40f` | One-hot of the periodic form that dated A |

Book-to-market and earnings yield are the columns that need both sources. The panel writes them from EDGAR book or earnings and a Yahoo price. `size_features` then divides by `basis_factor`, because that Yahoo price may already include splits that had not happened at A. The corrected columns replace the panel values in the modeling frame. The originals are kept with a `_panel` suffix and are not model inputs.

**Leave these out of a B4 extract.** The `news` table and the sentiment columns. The panel's tercile `label` and its stored `forward_return` (the study rebuilds the return). The five-feature stub described in `src/signal4orge/stages/data_transformation.py`. Sector. An 8-K, which does not date A.

## One company-quarter: AIR, post quarter 2025Q1

This is the first data row in signalforge3's feature-panel doc. It is an illustration of the keys, not a claim about the prices.

| Field | Value | Filled by |
|---|---|---|
| `cik` | `0000001750` | `cik_ticker` / the panel key |
| `ticker` | `AIR` | `cik_ticker` at feature-build time |
| `end_year`, `end_quarter` | 2025, 1 | The post quarter you asked for |
| Nowcast quarter | 2025Q2, starting 2025-04-01 | Derived: the quarter after post |
| `timepoint_a` | 2025-04-01 | `src/features/timepoint.py` |
| `filing_form_10q` | 1 | The periodic form that dated A |
| `filing_delay_days` | 0 | A is the nowcast-quarter start, so the 10-Q was already in |
| Price and risk columns | As of 2025-04-01 | `python -m src.features.panel`, reading bars already in Postgres |
| Fundamentals | Facts with `filed <= 2025-04-01` | The same panel command |
| `y_bottom10`, `forward_return` | Return from A to 2025-06-30, then the within-quarter rank | signal4orge `labels`, after the quarter has finished |
| Ten size columns, `book_to_market_fixed` | Bars and share counts on or before A | signal4orge `size_features` |

The panel job skips a row when it cannot find a periodic filing. AIR's row exists because a 10-Q (or an amendment of one) dated A. The export's tercile `label` on this row is `Buy`. B4 does not read it.

Run this from the signalforge3 repo, with Postgres up. `--ciks` accepts an unpadded CIK. The quarter flags are the post quarter, not the nowcast quarter.

```powershell
uv run python -m src.etl.pipeline --ciks 0000001750 --from-quarter 2025Q1 --to-quarter 2025Q1
uv run python -m src.etl.backfill_indexes --symbols SPY,^VIX
uv run python -m src.features.panel --ciks 0000001750 --from-quarter 2025Q1 --to-quarter 2025Q1
```

What each line does:

1. `src.etl.pipeline` lands the companyfacts blob and the Yahoo bars for AIR over the window that covers that post quarter. It writes `fundamentals_facts`, `cik_ticker`, and `market_daily_bars`. It does not write `feature_panel`.
2. `src.etl.backfill_indexes` fills any missing `SPY` and `^VIX` dates across the panel's A window. Beta, idiosyncratic volatility, and `vix_level` are blank without those series. This command does not refetch equities and does not rewrite the panel.
3. `src.features.panel` builds the AIR row from Postgres only. It does not call EDGAR or Yahoo. Pass `--include-sentiment` only if you want a column B4 will ignore.

Then dump the tables and build the signal4orge side. The export writes every public table under `signalforge3/data/postgres/`. From signalforge3:

```powershell
python scripts/export_postgres_csvs.py
```

From signal4orge, with `SIGNAL4ORGE_RAW_DIR` left at the default (`C:\Users\dsobc\Desktop\signalforge3\data\postgres`):

```powershell
uv run python -m research.landmine.prepare
uv run python -m research.landmine.labels
uv run python -m research.landmine.size_features
```

`prepare` writes `panel.parquet`, `bars.parquet`, and `shares_facts.parquet`. `labels` writes the rebuilt return and `label_status`. `size_features` writes the ten size columns, `book_to_market_fixed`, `earnings_yield_fixed`, and `size_validation.json`.

A name is scorable when `fresh_at_a` is true: the last close on or before A is within 7 days of A. Production scoring is:

```powershell
uv run signal4orge score
```

That command is pinned to `SCORE_QUARTER` in [src/signal4orge/model/spec.py](../../src/signal4orge/model/spec.py), currently `2026Q3`. Point that constant at the nowcast quarter you mean before trusting the app command. AIR's row above is a 2025Q2 nowcast, so `signal4orge score` will not emit it while the constant says 2026Q3. The v3 report scores whatever fresh quarters are already in the derived frame, the same way `research/landmine_report.py` rescores history, and it does not change `SCORE_QUARTER`.

## Why the size step exists: Nvidia, 1 July 2021

Yahoo's `adjusted = false` series in this dump is split-adjusted to the download date. EDGAR share counts are as reported. Those two clocks disagree after a split.

Nvidia on 1 July 2021 had a market cap of about $500 billion. Rebuilding the cap with the inferred split factor gives $501 billion. Multiplying the stored price by the raw EDGAR share count gives $13 billion, because the later 4-for-1 and 10-for-1 splits had already been divided out of the 2021 price. Book value over that $13 billion makes the stock look cheap. The cheapness is the future split.

`size_features` infers the split from the share-count series, checks it against eight known mega-cap splits and six published market caps, and writes `size_validation.json`. When `split_correction_validated` is true, the modeling frame uses the fixed book-to-market and earnings yield. When it is false, the split-dependent size columns (`log_market_cap`, `log_price`, `price_under_5`, `turnover_60d`) are dropped rather than used uncorrected. See `feature_columns` in `src/signal4orge/model/spec.py`.

## The batch, in order

Use this when you want the whole universe current, not one ticker.

From signalforge3, post quarters covering the filings that date the nowcast you care about. For a 2026Q4 nowcast, the post quarter is 2026Q3.

```powershell
uv run python -m src.etl.pipeline --from-cik-ticker --from-quarter 2026Q3 --to-quarter 2026Q3
uv run python -m src.etl.backfill_indexes --symbols SPY,^VIX
uv run python -m src.features.panel --from-cik-ticker --from-quarter 2026Q3 --to-quarter 2026Q3
python scripts/export_postgres_csvs.py
```

`--from-cik-ticker` walks CIKs already in `cik_ticker`. `--limit` caps that walk. The pipeline skips blobs and bars it has already landed unless you pass `--force-refetch`. The panel command skips a CIK-quarter that still has no periodic filing, which is what makes the daily run safe before every company has filed.

From signal4orge:

```powershell
uv run python -m research.landmine.prepare
uv run python -m research.landmine.labels
uv run python -m research.landmine.size_features
uv run signal4orge score
```

`prepare`, `labels`, and `size_features` rebuild the whole parquet from the CSV dumps. That full rebuild is the path to keep. A later session can narrow it to the CIKs whose A changed. This guide does not.

## Cadence: ready on the day TimePoint A is known

TimePoint A is per company. One quarter-end batch is late for a company that filed on the first day of the quarter, and it is early for a company that has not filed yet. The tools above are still batch tools. Run the batch on a schedule, and let the panel job's skip rule decide who is ready.

**Each trading day, after the cash close.**

1. Refresh Yahoo bars and land any new companyfacts for the post quarter that feeds the live nowcast. That is the `src.etl.pipeline --from-cik-ticker` line, plus `backfill_indexes` for `SPY` and `^VIX`.
2. Rebuild panel rows. `src.features.panel` writes a row only when the periodic filing is already in. A company whose 10-Q arrives today gets a row on the next run. A company that has not filed is skipped, and its old row is left alone.
3. Export the three dumps and rerun `prepare`, `labels`, and `size_features`. This rewrites all of `data/derived/`. It is the simple path, and it is idempotent given the same CSVs.
4. Score the nowcast quarter once `fresh_at_a` is true for the names whose A has been reached. Until `SCORE_QUARTER` points at that nowcast quarter, `signal4orge score` will keep writing the quarter named in `spec.py`.

**What "the day A is known" means in this batch.**

- The nowcast quarter has started, and the periodic filing is dated on or before today. Then A is the filing date if the filing was after the quarter start, or the quarter start if the filing was early.
- The next morning's panel run is the first run that can see that filing. The score the morning after that, once the export and the three derived commands have finished, is the first score that includes the name.
- A name with no bar within 7 days of A stays out via `fresh_at_a`, even if the panel row exists. The daily bar refresh is what keeps that from happening on ordinary names.

No Task Scheduler entry, cron job, or per-CIK worker is part of this repo. The cadence above is the command list and the trigger. Wire it to a scheduler in a later session if you want it to run unattended. When you do, keep one run at a time: the export and the parquet rebuild are full-table writes, and two overlapping runs will tear `data/derived/`.

## What a later session should not invent

- A second implementation of the 29 panel columns inside signal4orge. The formulas live in signalforge3 `src/features/` and are documented in `signalforge3/docs/feature-panel.md`.
- A yfinance-only subset trained as if it were B4. Dropping the EDGAR columns is a new model. The ablation says the filing overlay is worth about 0.01 of mean quarter AUC, and book-to-market is only safe after the split correction.
- News or sentiment inside the 39. That is a new protocol.
- Scoring a name from bars dated after A. Every price feature and both labels' endpoints are defined as the last close on or before a known date. The forward return uses the quarter-end close only as a label, after the quarter is over.
