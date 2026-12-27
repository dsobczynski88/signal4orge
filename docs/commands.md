# Commands

## Goldmine

| Command | Result |
|---|---|
| `uv run python -m research.reports.goldmine.study` | Walk-forward goldmine scores, tables, and `research/reports/goldmine/model.joblib`. |
| `uv run python -m research.reports.goldmine.report_v5` | Writes `research/reports/goldmine/goldmine_report_v5.html`. |
| `uv run python -m research.reports.goldmine.report_v5 --serve` | Writes the HTML and serves it at `http://127.0.0.1:8767/`. Analyze uses the goldmine prompt. |

The goldmine study reads `data/derived/` and the SEC exchange list. It does not replace `models/champion/`.

## Landmine

| Command | Result |
|---|---|
| `uv run signal4orge extract --quarter 2026Q3` | Filings and prices for the post quarter, written under `data/raw/2026Q3/`. The feature file is the 2026Q4 nowcast. |
| `uv run signal4orge train` | A new landmine fit on completed quarters. It replaces the champion only when the holdout is strictly better. |
| `uv run signal4orge score` | A ranking of fresh names for the pinned score quarter. It does not refit. |
| `uv run python -m research.landmine_report_v3 --serve` | The landmine HTML report, served at `http://127.0.0.1:8765/`. |

## Notebooks

Run the goldmine lab from the repo root:

- `research/reports/goldmine/notebooks/01_universe_and_label.ipynb`
- `research/reports/goldmine/notebooks/02_features_and_one_fold.ipynb`
- `research/reports/goldmine/notebooks/03_walk_forward_and_capability.ipynb`
