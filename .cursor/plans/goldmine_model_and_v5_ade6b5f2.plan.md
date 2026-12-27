---
name: Goldmine model and v5
overview: Retrain a $2B+ goldmine model whose label is top-10% return inside that universe, teach it in learning notebooks, and ship a simple v5 report under research/reports/goldmine. Documentation and the Analyze prompt stay for later.
todos:
  - id: retrain-goldmine
    content: "Build research/reports/goldmine study: $2B+ universe, within-universe top-10% label, 39 features + sector, walk-forward retrain, saved scores and report model"
    status: completed
  - id: learning-notebooks
    content: Write the goldmine learning notebooks and training guide covering label, features, one fold, and walk-forward capability
    status: completed
  - id: v5-report
    content: Build the simple v5 goldmine HTML report with model description, roster/Analyze first visual, and last quarter Top Gainers Distribution
    status: completed
  - id: v5-tests-verify
    content: Add v5 tests, generate the HTML, and verify the report in the browser
    status: completed
isProject: false
---

# Goldmine model, notebooks, and v5 report

## Decisions already locked

- Universe: fresh NYSE and Nasdaq names with market cap at least $2 billion at TimePoint A. Same mid-large filter as [research/midlarge_return_rank.py](research/midlarge_return_rank.py) and [research/high_mover_report_v4.py](research/high_mover_report_v4.py).
- Label: `y_goldmine = 1` when the stock’s return from TimePoint A to quarter-end is in the top 10% of that quarter’s $2B+ universe. Otherwise 0. This is a new cut. It is not the 0.751 run, which labeled top 10% of the full eligible market.
- Features: the 39 B4 columns from [src/signal4orge/model/spec.py](src/signal4orge/model/spec.py), plus Yahoo sector. Sector will be one-hot encoded the same way as [research/reports/high_mover/lag_sector_check.py](research/reports/high_mover/lag_sector_check.py) (`add_sector`). That is more than 40 columns; the notebooks will say so plainly. Sector still comes from today’s cache, not historical TimePoint A.
- Model: same B4 recipe, retargeted. HistGradientBoostingClassifier plus isotonic calibration. Score = calibrated probability of finishing in the goldmine tenth. Rank 1 and score band 10 are the highest scores. A goldmine flag is the highest score tenth inside that quarter’s $2B+ set.
- AUC: recompute on the new label. Do not force 0.751. The notebooks will explain that 0.751 belonged to the earlier full-market winner label.
- Report: simple v5 page. Keep the existing Analyze prompt. Leave documentation and the gold-vs-landmine Analyze rewrite as later TODOs.
- Production landmine champion in `models/champion/` stays untouched. Goldmine artifacts live under `research/reports/goldmine/`.

## 1. Retrain the goldmine model

Add a study under [research/reports/goldmine/](research/reports/goldmine/):

- `study.py`: load the derived frame, keep the $2B+ NYSE/Nasdaq universe, assign `y_goldmine` inside each quarter, attach sector dummies, and walk forward with the same windows as the high-mover study (test 2019Q1–2026Q2, train only on finished earlier quarters).
- Reuse `fit_model` / `predict` from `spec.py`, passing `y_goldmine` instead of `y_bottom10`.
- Write `scored.csv`, `quarters.csv`, `bands.csv`, `summary.csv`, and a short `note.md` with mean quarter AUC, flag hit rate, and where label-1 names landed.
- Fit one report model on all labeled $2B+ quarters whose returns are finished, and save it as `research/reports/goldmine/model.joblib` for the v5 page. Live quarters are scored with that file. Historical report quarters use the walk-forward scores so the page is not grading a model on quarters it trained on.

```mermaid
flowchart TD
  frame[Derived panel labels size]
  univ["$2B+ NYSE Nasdaq fresh"]
  label["y_goldmine: top 10% return inside that quarter"]
  feats["39 B4 features plus sector dummies"]
  walk[Walk-forward B4 fit]
  reportFit[One report fit for live scoring]
  notebooks[Learning notebooks]
  v5[v5 HTML report]
  frame --> univ --> label --> feats --> walk
  feats --> reportFit
  walk --> notebooks
  walk --> v5
  reportFit --> v5
```

## 2. Learning notebooks

Put a short series in `research/reports/goldmine/notebooks/`, written so the concepts can be explained after one pass. Follow the style of [research/learn/notebooks/05_train_b0_high_mover.ipynb](research/learn/notebooks/05_train_b0_high_mover.ipynb): markdown first, then runnable cells.

- `01_universe_and_label.ipynb`: TimePoint A, the $2B+ filter, why the goldmine cut is inside that universe, one example quarter, and the difference from `y_bottom10` and from the old full-market `y_top10`.
- `02_features_and_one_fold.ipynb`: the 39 features by group, sector one-hot, missing values, one walk-forward year in detail (train split, calibration window, isotonic map, scores).
- `03_walk_forward_and_capability.ipynb`: load the saved study tables and plot mean quarter AUC, score-band hit rates, where goldmine labels landed, calibration, and the flag’s median return. State clearly what the score is and is not.

Add a one-page `research/reports/goldmine/training_guide.md` that points at the three notebooks and the study note.

## 3. v5 goldmine report

Create [research/reports/goldmine/report_v5.py](research/reports/goldmine/report_v5.py) and write `research/reports/goldmine/goldmine_report_v5.html`. Base the page on v4, then simplify.

Page structure:

- Title: `signal4orge: Quarterly goldmining results`
- Brief description: what the model does, B4 tree plus isotonic map, $2B+ universe, goldmine label, and that Score is the predicted chance of a top-10% return in that $2B+ quarter. A higher score is a stronger goldmine candidate. Rank 1 is the highest score.
- Keep the Prediction quarter dropdown.
- First visual: same interaction as v4’s roster. Sector and exchange filters, flagged goldmine names highest score first, click a name for the prior-quarter timeline and Analyze. Timeline colors follow goldmine outcomes: green if flagged and finished in the top return tenth, otherwise the existing blank/other states as needed for a simple page.
- Second visual: `Last quarter’s results: Top Gainers Distribution`. Last quarter means the quarter immediately before the selected prediction quarter. Table columns:
  - Band
  - Number of last quarter’s top gainers that landed in that band
  - Number of all top gainers that quarter
  - Share = band gainers / all top gainers
- Drop v4’s top-loser lists, selected-quarter gainer/loser tails, and the old Score bands table.
- If last quarter has no finished returns, show a short note instead of an empty share table.
- `--serve` on a free local port, still calling the existing `/analyze` path in [research/agents/pipeline.py](research/agents/pipeline.py).

Add [tests/research/test_report_v5.py](tests/research/test_report_v5.py) for the $2B+ filter, within-universe goldmine flags, last-quarter gainer distribution shares, unfinished-quarter handling, and the new title.

Generate the HTML, then open it and check the dropdown, roster, click-through, Analyze control, and last-quarter table.

## 4. Left for later

- Documentation update for the goldmine product.
- Analyze prompt rewrite toward financial promise, growth, and gold vs landmine.

## Out of scope

- Replacing `models/champion/`
- Changing v4 or the landmine reports
- Adding lag features
