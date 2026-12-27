---
name: Goldmine TODOs and app
overview: "Finish the goldmine product TODOs: docs, goldmine-only Analyze prompt, revised last-quarter table, and aligned goldmine notebooks. Write a separate architecture plan for daily TimePoint A scoring and Analyze endpoints, without building that app in this pass."
todos:
  - id: docs-goldmine
    content: Update README, docs, and goldmine training guide so goldmine is the current product
    status: completed
  - id: analyze-goldmine
    content: Add a goldmine-only Analyze prompt for Gold vs Landmine and wire it into the v5 report server
    status: completed
  - id: v5-band-table
    content: Change the v5 last-quarter table to band hit-rate columns, update tests, regenerate HTML, and verify in the browser
    status: completed
  - id: align-notebooks
    content: Revise and re-execute the goldmine notebooks so training, scoring, and flags match the goldmine model
    status: completed
  - id: app-plan-doc
    content: Write the daily TimePoint A scoring and Analyze API architecture plan without implementing it
    status: completed
isProject: false
---

# Goldmine TODOs, report revision, and app plan

## Locked scope

- Implement now: documentation, goldmine-only Analyze rewrite, v5 table columns, goldmine notebook alignment.
- Plan only: the daily TimePoint A scoring job and Analyze API. Do not build that application in this pass.
- Leave landmine/v4 reports and `models/champion/` unchanged.
- Analyze rewrite applies only to the goldmine v5 report. The shared landmine prompt in [research/agents/pipeline.py](research/agents/pipeline.py) stays for v3 and v4.

## 1. Documentation for the goldmine product

Update the public docs so goldmine is the current quarterly product, while the landmine study remains the historical B4 record.

- [README.md](README.md): add a goldmine section covering the $2B+ universe, within-universe top-10% label, 51 inputs, score meaning, flag rule, v5 report command, and notebook path.
- [docs/user-guide.md](docs/user-guide.md) and [docs/commands.md](docs/commands.md): add the goldmine report and study commands beside the existing landmine commands.
- [research/reports/goldmine/training_guide.md](research/reports/goldmine/training_guide.md): point at the revised notebooks, the v5 page, and the new last-quarter table definition.
- [research/learn/b4_training_guide.md](research/learn/b4_training_guide.md): add a short pointer that the current product notebooks are the goldmine series. Do not rewrite the landmine lab.

## 2. Goldmine Analyze prompt

Keep [research/agents/pipeline.py](research/agents/pipeline.py) as the landmine Analyze path. Add a goldmine Analyze path used only by [research/reports/goldmine/report_v5.py](research/reports/goldmine/report_v5.py).

The goldmine search and conclusion should ask whether the flagged name shows financial promise, high growth potential, and looks like a likely strong-buy candidate. The note should decide **Gold** or **Landmine**, then give a short explanation from the search results only.

- Search query: ticker, quarter, filings, growth, financial condition, and that the name was flagged by the goldmine model.
- Conclusion prompt: goldmine brief, evidence, Gold vs Landmine decision.
- v5 `--serve` calls the goldmine Analyze function. Keys still stay on the server.
- Add tests for the goldmine prompt and keep the existing landmine Analyze tests passing.

## 3. Revise the v5 last-quarter table

Change `Last quarter's results: Top Gainers Distribution` in [research/reports/goldmine/report_v5.py](research/reports/goldmine/report_v5.py).

New columns:

- Band
- Top gainers in band
- Total tickers in band
- Top gainer share = top gainers in band / total tickers in band

This is the hit rate inside each score band, not the share of all top gainers. Band 10 remains the highest score. If last quarter has no finished returns, keep the unfinished note.

Update [tests/research/test_report_v5.py](tests/research/test_report_v5.py), regenerate the HTML, and re-check the dropdown, roster, Analyze, and last-quarter table in the browser.

## 4. Align the goldmine training notebooks

Revise the existing series in [research/reports/goldmine/notebooks/](research/reports/goldmine/notebooks/) so a reader can explain the goldmine model without falling back to landmine or high-mover language.

- [01_universe_and_label.ipynb](research/reports/goldmine/notebooks/01_universe_and_label.ipynb): keep the label lesson, and add how a goldmine flag is assigned from the score after the model runs.
- [02_features_and_one_fold.ipynb](research/reports/goldmine/notebooks/02_features_and_one_fold.ipynb): describe the 39 columns as goldmine inputs, keep the 51-column sector note, and walk the 2023 fold through score, rank, and flag.
- [03_walk_forward_and_capability.ipynb](research/reports/goldmine/notebooks/03_walk_forward_and_capability.ipynb): keep the saved-table plots, and add the new last-quarter band hit-rate reading used by the v5 page.

Re-execute the three notebooks after the edits.

## 5. Architecture plan only: daily goldmine app

Write [research/reports/goldmine/app_plan.md](research/reports/goldmine/app_plan.md). Do not implement the job or API yet.

The current product jobs are still landmine-oriented: [src/signal4orge/__init__.py](src/signal4orge/__init__.py) runs extract, train, and score for the worst-10% champion. The FastAPI read API in [app/main.py](app/main.py) is still `NotImplementedError`. Goldmine scoring today lives in the research study and the v5 HTML server.

The planned basic app:

```mermaid
flowchart TD
  daily[Daily background job]
  filings[New filings and prices]
  timeA[TimePoint A ready for a ticker]
  features[Build 39 features plus sector]
  score[Score with goldmine model]
  store[Write quarter score file]
  flag[Recompute highest-tenth flags]
  api[Read API]
  analyze[POST Analyze]
  daily --> filings --> timeA --> features --> score --> store --> flag
  api --> store
  analyze --> api
```

What needs to be implemented later:

- A daily job that finds $2B+ NYSE/Nasdaq names whose TimePoint A is now known, builds features as of that day, and scores them with `research/reports/goldmine/model.joblib`. Scoring does not refit.
- Incremental scoring: a name can be scored on its own TimePoint A day. The goldmine flag is a within-quarter rank, so flags are recomputed whenever new names in that quarter receive scores.
- Persist scores, ranks, flags, TimePoint A, and feature snapshot under a goldmine scores directory. Realized returns stay empty until quarter-end.
- Read endpoints that do not score: `GET /health`, `GET /goldmine/scores?quarter=2026Q4`, `GET /goldmine/scores/{ticker}?quarter=2026Q4`.
- Analyze endpoint: `POST /goldmine/analyze` with ticker and quarter. It reads the saved score if present, then runs the goldmine search-and-note workflow. It does not train or score.
- Keep extract, train, score, and Analyze as separate processes. The API never starts the daily job.
- Local scheduler is enough for a basic app: a daily command or Windows Task Scheduler entry. No production deploy in the first cut.

## Out of scope for this pass

- Building the daily job, FastAPI routes, or scheduler
- Changing v3/v4 Analyze or replacing `models/champion/`
- Retraining the goldmine model unless a notebook edit requires a rerun of saved tables
