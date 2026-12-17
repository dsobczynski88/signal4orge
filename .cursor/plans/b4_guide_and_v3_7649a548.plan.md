---
name: B4 guide and v3
overview: "Add a B0-to-B4 learning pack and a two-repo extraction guide under research, plus one self-contained v3 HTML report: quarter picker, worst-tenth flags for the S&P 500, Nasdaq-100, and Dow, both 6-month return views, and a news placeholder."
todos:
  - id: training-guide
    content: Write research/learn/b4_training_guide.md covering the question, signalforge3 dead ends, label and split fixes, B0–B4 numbers, and study versus production fit.
    status: completed
  - id: notebooks
    content: "Add three notebooks: read-only row/labels, read-only ladder tables, and a 2023-only B0 and B4 refit compared with saved quarter AUCs."
    status: completed
  - id: extraction-guide
    content: "Write research/learn/extraction_pipeline.md: Yahoo versus EDGAR columns, AIR and Nvidia examples, command sequence, and the daily TimePoint A cadence without implementing a job."
    status: completed
  - id: v3-report
    content: "Add constituent snapshots and landmine_report_v3.py/html: quarter picker, worst-tenth counts by sector and index, drill-down lists, both 6-month views, and the Finnhub/Tavily placeholder."
    status: completed
  - id: v3-tests
    content: Test the tenth-cut, sector counts, and medians on a fake frame; generate and click through the HTML when derived data and the champion are present.
    status: completed
isProject: false
---

# B4 learning pack, extraction guide, and v3 report

All new writing and the report live in [signal4orge](C:\Users\dsobc\Desktop\signal4orge). v1 and v2 HTML, the frozen protocol, and `extract_pipeline.py` stay as they are. No scheduler and no new ETL runtime.

## 1. Training guide

Add [research/learn/b4_training_guide.md](C:\Users\dsobc\Desktop\signal4orge\research\learn\b4_training_guide.md). It should be readable on its own, with the notebooks as the lab. A reader who finishes it should be able to explain the question, the data path, why each ladder step exists, and why the frozen model is calibrated B3.

Narrative, in this order, using numbers already in [reports/b4_build.md](C:\Users\dsobc\Desktop\signal4orge\reports\b4_build.md), [research/landmine/PROTOCOL.md](C:\Users\dsobc\Desktop\signal4orge\research\landmine\PROTOCOL.md), and [reports/landmine/summary.md](C:\Users\dsobc\Desktop\signal4orge\reports\landmine\summary.md):

- **Question.** At TimePoint A, rank the chance a stock finishes in the worst 10% of its nowcast quarter. A is `max(nowcast quarter start, periodic filing date)`. 8-K does not set A. Walk through the 2024Q1 example already in the feature-panel doc (10-Q on 2024-04-15, so A is 2024-04-15).
- **What signalforge3 tried first.** Sector forests did not beat a one-month return (mean IC about +0.03 to +0.09 versus about +0.14 for `ret_1m`, in `signalforge3/notebooks/sector_rank_features.ipynb` and `sector_forest_demo.ipynb`). The stock-rank notebooks asked a different question (cross-sectional rank IC, tercile Buy/Hold/Sell). Those results are why this study stayed at the stock and switched to a relative bottom-decile label. News and sentiment exist in signalforge3 and were left out of the 39 features.
- **What had to be fixed before any fit.** Stored `forward_return` was set aside (2022Q3–Q4 bar holes). Yahoo `adjusted=false` bars are split-adjusted to the download date, so price times EDGAR shares made Nvidia look like a $13B company in July 2021. The split correction is why B4 uses the fixed book-to-market and earnings yield.
- **Ladder and why each step stayed.** Same settings every year, no grid search. Screening mean quarter AUC on 2014–2023: B0 0.746 (`volatility_30d` logit) → B1 0.764 (five risk features) → B2 0.785 (29-feature gradient boosting) → B3 0.788 (plus 10 size features) → B4 0.786 after isotonic calibration. The selection rule picks B3 because 0.7879 > 0.7847. Ablation: dropping price and risk costs about 0.028 AUC; fundamentals are about flat; `idio_vol` is the top permutation driver. B4 gives up a little rank AUC for a usable probability (confirmation Brier skill +0.148).
- **Confirmation.** 2024–2025 scored once after the freeze. Verdict GO: pooled AUC 0.823, riskiest-tenth hit 37% versus a 10% base rate, bars 1–4 passed.
- **Study versus the app.** The study refits once per test year. `signal4orge train` fits one B4 through Q1 2026, holds out Q2 2026, and scores Q3 2026 with the champion. Those are different rankings.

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

## 2. Notebooks

Three notebooks under [research/learn/notebooks/](C:\Users\dsobc\Desktop\signal4orge\research\learn\notebooks). The existing [notebooks/landmine_explore.ipynb](C:\Users\dsobc\Desktop\signal4orge\notebooks\landmine_explore.ipynb) stays the artifact browser; the guide links to it and does not duplicate it.

- `01_row_and_labels.ipynb` — read-only. Label statuses, the 2022 hole, `size_validation.json`, and one company-quarter traced to TimePoint A. If `data/derived` is missing, the cell prints the three rebuild commands and stops.
- `02_ladder_what_worked.ipynb` — read-only. Loads `reports/landmine/tables/screen_*.csv`, `confirm_go_no_go.csv`, and `frozen_model.json`. Markdown cells next to each table state what moved the AUC and what did not.
- `03_refit_one_year.ipynb` — the only fitting notebook. Calls `walk_forward_predict` in [research/landmine/models.py](C:\Users\dsobc\Desktop\signal4orge\research\landmine\models.py) for **B0 and B4, test year 2023 only**, then compares per-quarter AUC to `screen_quarter_auc.csv`. B1–B3 stay in the saved tables. Expected runtime is a few minutes for the gradient-boosted fit, not a full 2014–2023 screen.

## 3. Extraction guide

Add [research/learn/extraction_pipeline.md](C:\Users\dsobc\Desktop\signal4orge\research\learn\extraction_pipeline.md). This is the build brief for a later session. It does not add a job.

Lead with the split of the 39 columns, so the next session does not try to rebuild the panel from prices alone:

- **Yahoo bars** (`market_daily_bars`, `adjusted=false`, plus `SPY` and `^VIX`): the 11 price and risk features, and the price side of the 10 size features.
- **EDGAR** (`fundamentals_facts` and filing metadata): margins, growth, accruals, debt, share counts, filing delay, form dummies. Book-to-market and earnings yield need both sources, then the split correction in [research/landmine/size_features.py](C:\Users\dsobc\Desktop\signal4orge\research\landmine\size_features.py).
- **Not inputs:** news, sentiment, the panel tercile, the old five-feature stub in `data_transformation.py`.

Worked example, one company-quarter, using the AIR row already in [signalforge3/docs/feature-panel.md](C:\Users\dsobc\Desktop\signalforge3\docs\feature-panel.md): post quarter 2025Q1, TimePoint A = 2025-04-01, `filing_form_10q = 1`, `filing_delay_days = 0`. Show which command fills which field. Second snippet: the Nvidia July 2021 cap, as the reason the size step exists.

Command sequence, in the order a person or a later agent would run it:

1. signalforge3 land: `python -m src.etl.pipeline` for the CIKs, then `python -m src.etl.backfill_indexes` for `SPY` and `^VIX`.
2. signalforge3 panel: `python -m src.features.panel` for those CIKs. This reads Postgres and does not call Yahoo.
3. Export: `scripts/export_postgres_csvs.py` into `signalforge3/data/postgres`.
4. signal4orge derived: `prepare`, `labels`, `size_features`.
5. Score with the champion once `fresh_at_a` is true (price within 7 days of A). Production `signal4orge score` is still pinned to `SCORE_QUARTER` in [src/signal4orge/model/spec.py](C:\Users\dsobc\Desktop\signal4orge\src\signal4orge\model\spec.py). The guide says to point that constant at the nowcast quarter before relying on the app command. The v3 report scores whatever quarters are already in the derived frame, the same way [research/landmine_report.py](C:\Users\dsobc\Desktop\signal4orge\research\landmine_report.py) rescores history.

**Cadence to document, not implement.** TimePoint A is per company, so one quarter-end batch is late for early filers and early for late filers.

- **Each trading day:** refresh Yahoo bars and `SPY` / `^VIX`. Land new periodic filings.
- **The day A is known** (quarter has started, and the periodic filing is in, or the filing was early so A is the quarter start): rebuild that CIK’s panel row, export, rerun the three derived commands, score the nowcast quarter.
- Say plainly that today’s derived commands rebuild the whole parquet from the CSV dumps. That full rebuild is the path to keep until a later session narrows it. The guide lists the commands and the trigger; it does not add Task Scheduler, cron, or a per-CIK job.

## 4. v3 report

One generator, [research/landmine_report_v3.py](C:\Users\dsobc\Desktop\signal4orge\research\landmine_report_v3.py), writes [research/landmine_report_v3.html](C:\Users\dsobc\Desktop\signal4orge\research\landmine_report_v3.html). Self-contained HTML, embedded JSON, plain JavaScript, same voice as v2. No chart library and no server.

**Flag.** Highest 10% of scores in the full fresh universe for that quarter (`rank(pct=True) > 0.9`). This matches the study’s riskiest tenth. It is not the riskiest fifth used in v2. Flags are computed on the full scored set, then the page keeps members of the three indices. A Dow name is flagged only when it is in that broad tenth.

**Universe.** Checked-in snapshots [research/constituents/sp500.csv](C:\Users\dsobc\Desktop\signal4orge\research\constituents\sp500.csv), `nasdaq100.csv`, and `dow30.csv`, taken from the public Wikipedia lists, with the fetch date stored beside them. The page does not download constituents on open. Sector comes from `signalforge3/notebooks/_yahoo_sector_cache.csv`. A ticker with no sector is `Unknown`. A name in two indices counts in both index columns and once in the drill-down, with both memberships shown.

**View 1.** A prediction-quarter selector. Quarters are those the champion can score with `fresh_at_a` (the v2 set 2025Q4–2026Q3, plus 2026Q4 when the frame has it). Rows are sectors. Columns are S&P 500, Nasdaq-100, and Dow 30, each cell a flagged count and the number of index members in that sector. Clicking a row shows two lists for that sector: flagged and not flagged, with ticker, indices, score, and rank.

**View 2.** Two labeled blocks, same sector rows, index members only.

- Trailing: median price return from about 126 sessions before that row’s TimePoint A through the close on or before A. Flagged versus not. Prices known at A only.
- After the flag: the two completed nowcast quarters before the selected one. Median rebuilt `forward_return` of names the champion would have flagged versus names it would not. Unfinished quarters are omitted and the page says so. These historical flags are the current champion on old features, not the walk-forward study scores. The page says that.

**View 3.** A visible placeholder. No avoid-list is written, and the page does not fetch news. Short proposal, with prices to recheck when someone wires it:

- **Finnhub company-news, free tier** (60 calls/minute, no card on the free plan) for headlines on the flagged names. A quarterly pass is on the order of several dozen tickers, so the free tier covers it.
- **Tavily search** for a later generative pass over those headlines plus filings. Free credit tier, then about $0.01 or less per search. A quarterly memo is a handful of searches.
- Skip Polygon and Benzinga as the default; they are real feeds and cost more than this check needs. Alpha Vantage’s news route is a poor fit because the free daily cap is too small for the flagged list.

The placeholder says the later note should weigh sectors where the flag, the trailing median, and the realized median agree, and should use the headlines to support or challenge that reading.

## 5. Checks

- Unit tests on a tiny fake frame for the tenth-cut, sector-by-index counts, deduped drill-down, and the two medians. No test requires the champion or the full parquet.
- If `data/derived` and the champion are present, run notebook 03 far enough to confirm the 2023 AUCs print, generate the HTML, and open it: change the quarter, open a sector, and confirm both return blocks and the placeholder render.
