# Commands

| Command | Result |
|---|---|
| `uv run signal4orge extract --quarter 2026Q3` | Daily live pull for the 2026Q4 nowcast. Merges newly filed $2 billion names into `data/raw/2026Q3/`. |
| `uv run python -m research.reports.goldmine.report_v5` | Writes `research/reports/goldmine/goldmine_report_v5.html`. The live quarter is scored from `load_live_features("2026Q3")`. |
| `uv run python -m research.reports.goldmine.report_v5 --serve` | Writes the HTML and serves it at `http://127.0.0.1:8767/`. |
| `uv run signal4orge mature --quarter 2026Q3` | After the nowcast quarter ends, folds that raw quarter into derived and rebuilds labels and size features. |
| `uv run python -m research.reports.goldmine.study` | Walk-forward scores, tables, and `research/reports/goldmine/model.joblib`. Reads `data/derived/` through `load_frame()`. |
| `powershell -File scripts/run_extract.ps1 -Quarter 2026Q3 -Report` | Task Scheduler entry: extract, then rebuild the ranking report. |
| `uv run python -m research.landmine.recompute_fundamentals` | Rebuild 2012+ panel fundamentals and the filing overlay from the local EDGAR facts. Does not copy `feature_panel.csv`. |
| `uv run python -m research.landmine.labels` | Rebuild `forward_return` from bars after a fundamentals rewrite or a mature fold. |
| `uv run python -m research.landmine.size_features` | Rebuild size columns and the split-corrected book-to-market and earnings yield. |

The study reads `data/derived/` and the SEC exchange list. After a fundamentals rebuild or a mature fold, rerun the study if the restored rows should enter training. The live report keeps scoring the raw nowcast panel. Scoring does not refit.

## Notebooks

Run from the repo root:

- `notebooks/01_eda_goldmine.ipynb` — EDA on today's prep. Extra cleaning ideas are marked as currently not part of the data prep pipeline.
- `notebooks/02_goldmine_prep_and_models.ipynb` — Applies those extras, scores logistic regression against B4, and records whether the extras helped.

The prep-recommendation decision after that notebook is [research/docs/goldmine-prep-recommendations.md](../research/docs/goldmine-prep-recommendations.md).
- `research/reports/goldmine/notebooks/01_universe_and_label.ipynb`
- `research/reports/goldmine/notebooks/02_features_and_one_fold.ipynb`
- `research/reports/goldmine/notebooks/03_walk_forward_and_capability.ipynb`

The daily landing path is [research/docs/daily-pull.md](../research/docs/daily-pull.md). The 2012+ fundamentals repair is [research/docs/fundamentals-rebuild.md](../research/docs/fundamentals-rebuild.md).
