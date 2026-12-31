# How the goldmine model was trained

This is the walkthrough for the goldmine study. It is written so you can explain the workflow after one read: what the model is asked to do, which universe and label it uses, which features it sees, how a flag is assigned from the score, and how the walk-forward scores should be read.

The lab is three notebooks in [notebooks/](notebooks/):

1. [01_universe_and_label.ipynb](notebooks/01_universe_and_label.ipynb) builds the $2 billion universe, the goldmine label, and the flag rule.
2. [02_features_and_one_fold.ipynb](notebooks/02_features_and_one_fold.ipynb) lists the goldmine inputs and refits one walk-forward year through score, rank, and flag.
3. [03_walk_forward_and_capability.ipynb](notebooks/03_walk_forward_and_capability.ipynb) reads the saved study tables and plots what the scores can and cannot do, including last quarter's band hit rates.

The study note is [note.md](note.md). The v5 page is [goldmine_report_v5.html](goldmine_report_v5.html). The later daily scoring app is planned in [app_plan.md](app_plan.md) and is not built yet.

## What you should be able to explain

- TimePoint A is the later of the nowcast-quarter start and the periodic filing date. The model sees only what was known that day.
- The universe is fresh NYSE and Nasdaq names worth at least $2 billion at TimePoint A.
- The label is relative inside that universe. A name is a goldmine when its return from A to quarter-end is in the top 10% of the other $2 billion names that quarter.
- The inputs are the 39 B4 columns plus one-hot Yahoo sector. That is 51 columns, not 40. Sector comes from today's cache.
- The score is a calibrated probability of that goldmine label. Rank 1 and score band 10 are the highest scores.
- A flag is a within-quarter rank cut. After the model scores the quarter, a name is flagged when its average-rank score percentile is strictly above 0.90. A score sitting exactly on 0.90 stays unflagged.
- Mean quarter AUC on this label is the number in `summary.csv`. After the fundamentals rebuild that number is 0.707. The earlier 0.751 AUC belonged to a different cut: top 10% of the full eligible quarter, including smaller stocks.
- A high score raises the chance of a top-tenth finish. It does not make the median flagged return large, and flagged names still land in the worst tenth more often than a coin-flip screen would like.
- On the v5 page, last quarter's top-gainer share in a score band is top gainers in that band divided by tickers in that band.

## Where to look

| Question | Place |
|---|---|
| Universe, label, and flag | [notebooks/01_universe_and_label.ipynb](notebooks/01_universe_and_label.ipynb) |
| Features, one fold, rank, and flag | [notebooks/02_features_and_one_fold.ipynb](notebooks/02_features_and_one_fold.ipynb) |
| Walk-forward capability | [notebooks/03_walk_forward_and_capability.ipynb](notebooks/03_walk_forward_and_capability.ipynb) |
| Published tables | `scored.csv`, `quarters.csv`, `bands.csv`, `summary.csv` |
| Live report model | `model.joblib` |
| v5 report | `goldmine_report_v5.html` |
