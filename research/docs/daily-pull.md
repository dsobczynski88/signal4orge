# Daily pull

A daily pull adds the companies that filed since the last run. It does not rebuild history, and it does not score by itself.

This note walks one post quarter. The example is `2026Q3`, which fills the **2026Q4** nowcast. The folder name is the post quarter. The feature file is named for the nowcast.

## Where the rows land

`extract --quarter 2026Q3` writes `data/raw/2026Q3/`. That folder is the live extract landing zone.

| File | What it holds |
|---|---|
| `panel.parquet` | One row per company that filed, with the 29 filing and price features at TimePoint A |
| `bars.parquet` | Daily bars for those names, plus SPY and VIX |
| `shares.parquet` | Share-count facts used for size |
| `facts.parquet` | The EDGAR facts from that pull, so a later correction does not need another download |
| `quarterly_feature_panel_4_2026.parquet` | The 2026Q4 nowcast: 39 B4 columns, TimePoint A, and `fresh_at_a` |

`data/derived/` stays frozen on the daily path. Goldmine train and [`notebooks/01_eda_goldmine.ipynb`](../../notebooks/01_eda_goldmine.ipynb) still read that history through `load_frame()`.

Extract dates TimePoint A with the rebuilt period-end rule: cover-page share dates are ignored, then the earliest-filed fiscal end wins. The facts from that pull stay in `facts.parquet`. Later batches land in `facts_parts/` until the run joins them.

## Who is pulled

Goldmine keeps names worth at least $2 billion at TimePoint A. Extract uses that same cutoff.

Before EDGAR is called, a local screen keeps a CIK when:

- its latest derived market cap is at least $2 billion, or
- that cap is missing, or
- the last cap is below $2 billion but the latest stored close times the last share count already implies at least $2 billion

After TimePoint A is known, the nowcast panel keeps the row only when split-corrected market cap at A is at least $2 billion. A name that filed and is still smaller is left out of the feature panel. NYSE and Nasdaq are applied later, in the goldmine report.

## A day with one or two new filings

Suppose the 2026Q4 nowcast already has 1,400 names in `data/raw/2026Q3/`. On Tuesday, only Cedar and Oak file.

1. Names already in `data/raw/2026Q3/panel.parquet` are skipped. A CIK that exists only in derived is still pulled, because the live panel is the raw quarter file.
2. Names that have not filed are omitted and tried again the next day.
3. Cedar and Oak are fetched. Their panel rows, bars, shares, and facts are merged into the quarter files. There is no minimum batch size.
4. The nowcast panel is rebuilt from the whole quarter file, so Cedar and Oak appear beside the names already stored.

`--force` replaces the quarter folder. A daily run omits `--force`.

A pull error for one CIK is written to `data/state/failed_extractions.jsonl`. The rest of the batch continues. The next day retries that CIK because it still has no panel row.

## Same day: live ranking

`load_live_features("2026Q3")` reads the nowcast panel and keeps rows where `fresh_at_a` is true, `timepoint_a` is on or before today, and market cap is at least $2 billion.

The goldmine v5 report scores those rows with `research/reports/goldmine/model.joblib`. The live panel has features and TimePoint A. It has no `forward_return` and no `y_goldmine`.

A name whose filing landed today is absent until the next extract. A name whose TimePoint A is still in the future stays out.

Windows Task Scheduler can run `scripts/run_extract.ps1` after the cash close. Pass `-Quarter 2026Q3` through the 2026Q4 filing season, then `-Quarter 2026Q4` for 2027Q1. Add `-Report` to rebuild the goldmine page after extract. Keep one run at a time.

## After the quarter ends

When 2026Q4 has finished, `signal4orge mature --quarter 2026Q3` folds the raw files into derived:

- `panel.parquet` into `data/derived/panel.parquet`
- `bars.parquet` into `data/derived/bars.parquet`
- `shares.parquet` into `data/derived/shares_facts.parquet`
- `facts.parquet` into `data/derived/fundamentals_facts.parquet`

Then labels rebuild `forward_return`, and size features rebuild the 10 size columns and the split-corrected ratios. `load_frame()` joins those derived files. That joined frame is the training table. Rerun the goldmine study if that finished quarter should enter training.

Daily extract does not rewrite derived, does not refit the goldmine model, and does not apply the NYSE/Nasdaq filter. The 2012+ fundamentals repair that this cadence runs on is in [fundamentals-rebuild.md](fundamentals-rebuild.md).
