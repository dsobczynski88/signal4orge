# signal4orge

Quarterly goldmine scores for mid-large NYSE and Nasdaq names. The current product model estimates the chance that a stock worth at least $2 billion finishes in the top 10% of that same $2 billion universe. The landmine-B4 study remains the historical record: a frozen tree that estimates the chance a stock finishes in the worst 10% of all stocks in that quarter.

## Goldmine product

The goldmine model keeps fresh NYSE and Nasdaq names with a market cap of at least $2 billion at TimePoint A. TimePoint A is the later of the quarter start and the periodic filing date. A name is a goldmine label when its return from A to quarter-end is in the top 10% of that quarter's $2 billion universe.

The model is the B4 recipe retargeted to that label: a histogram gradient-boosting tree plus an isotonic map. It reads 51 columns: the 39 B4 features and 12 one-hot Yahoo sector dummies. Sector comes from today's cache. The score is the calibrated probability of a goldmine finish. Rank 1 and score band 10 are the highest scores. A goldmine flag is a within-quarter rank cut: the name is flagged when its average-rank score percentile is strictly above 0.90.

Walk-forward mean quarter AUC on this label is 0.702. Flagged names finished in the goldmine tenth 23.7% of the time, against 8.6% of the other names. The earlier 0.751 AUC belonged to a different cut: top 10% of the full eligible quarter, including smaller stocks.

```powershell
uv run python -m research.reports.goldmine.study
uv run python -m research.reports.goldmine.report_v5 --serve
```

The study writes tables and `model.joblib` under `research/reports/goldmine/`. The v5 page is `research/reports/goldmine/goldmine_report_v5.html`, served at `http://127.0.0.1:8767/`. The learning notebooks are in `research/reports/goldmine/notebooks/`. The training walkthrough is `research/reports/goldmine/training_guide.md`.

Analyze on the goldmine page asks whether a flagged name shows financial promise, high growth potential, and looks like gold rather than a landmine. The landmine report still uses the older landmine Analyze prompt.

## Landmine study

The landmine-B4 model is a histogram gradient boosting tree with an isotonic calibration. It estimates the chance that a stock finishes in the worst 10% of all stocks in that quarter. The only grouping used to define that label is the quarter itself. Stocks stay in one list for the quarter; the label does not use sector, industry, or size buckets. That study is the historical B4 record. The commands below still extract, train, score, and serve that landmine report.

## Quick start

Copy `.env.example` to `.env`. EDGAR needs a contact string. Analyze needs `TAVILY_API_KEY` and `OPENAI_API_KEY` in that file. The report server reads them. They are not written into the HTML, and the page does not send them anywhere.

```powershell
$env:SEC_EDGAR_USER_AGENT = "signal4orge you@email"
uv run signal4orge extract --quarter 2026Q3
uv run signal4orge train
uv run signal4orge score
uv run python -m research.landmine_report_v3 --serve
```

| Command | Result |
|---|---|
| `extract --quarter 2026Q3` | Filings and prices for the post quarter, written under `data/raw/2026Q3/`. The feature file is the 2026Q4 nowcast. |
| `train` | A new fit on completed quarters. It replaces the champion only when the holdout is strictly better. |
| `score` | A ranking of fresh names for the pinned score quarter. It does not refit. |
| `landmine_report_v3 --serve` | The HTML report, served at `http://127.0.0.1:8765/` on this machine only. |
| `research.reports.goldmine.study` | Walk-forward goldmine scores and the saved goldmine report model. |
| `research.reports.goldmine.report_v5 --serve` | The goldmine HTML report, served at `http://127.0.0.1:8767/` on this machine only. |

The sections below say what the model is graded on, how the walk-forward was built, and what each command writes.

## What the model is asked to do

A row is one company in one quarter. The clock starts at TimePoint A: the later of the quarter’s first day and the day the company files its 10-Q or 10-K. The model may use only prices, filings, and fundamentals known that day. That constraint keeps later prices and later filings out of the features.

The label is relative. Take every usable stock in that quarter, rank them by return from A to quarter-end, and label the worst 10% as a landmine. Every other stock is labeled no. Each quarter needs at least 50 usable names before labels are applied.

Picture 100 stocks in the second quarter of 2025. Line up their returns from early April through June 30. The 10 worst get a 1. The other 90 get a 0. If the whole market falls hard, only those 10 are marked. A stock that is down 8% stays unlabeled when most names are down more. A market-wide crash leaves the landmine count at one tenth of the usable names.

## Models

Screening score is AUC: if you pick a true landmine and a normal stock at random, how often does the model score the landmine as riskier? 0.50 is a coin flip.

| Model | What it is | Plain meaning | Screening score (AUC) |
|---|---|---|---|
| B0 | Logistic regression on 30-day volatility only | “Has this stock been jumpy lately?” | 0.746 |
| B1 | Same kind of model, five risk numbers | Adds the stock’s own jumpiness, market sensitivity, distance from the 52-week high, and the 3-month price change | 0.764 |
| B2 | A tree model (histogram gradient boosting) on 29 filing and price features | Lets features combine, and leaves blanks as blanks | 0.785 |
| B3 | Same tree, plus 10 size and liquidity features (39 total) | Asks whether bigger or more heavily traded names need those extra columns | 0.788 |
| B4 | B3, then an isotonic map | Turns the tree’s raw score into a probability you can read as a rate | 0.786 |

B0 already gets 0.746, and the riskiest tenth of its scores is a landmine about 30% of the time, versus a 10% base rate. Later rungs had to beat that. B2 is the large step: the filing panel and the tree capture combinations a simple formula misses, and a late filing stays missing rather than being filled with a typical value. B3 wins by a small margin (0.788 versus 0.785), so the frozen model keeps the size columns. They help a little. B4 is the same tree with a calibration step. Rank quality dips slightly. The number moves closer to the rate that actually happens.

## How it was trained

For a test year such as 2023, training uses only quarters that had already ended before 2023 started, so the model is graded on a year whose answers it has not seen. Training history starts in 2010. Years 2014–2023 were the screen. Years 2024–2025 stayed locked until the model was frozen, then were scored once.

The ten screening years were an expanding walk-forward: one new fit per test year, always trained only on quarters that had already finished, with every earlier year kept in the training set.

A row’s answer is known only after that quarter ends. The model that scores 2018 trains on 2010 through 2017, scores all four quarters of 2018, and is thrown away. The 2019 model is a new fit on 2010 through 2018. The window grows by one year each time. 2010 stays in. The refit is yearly. The same 2018 model scores 2018 Q1, Q2, Q3, and Q4.

```
2010 -------- 2017 | 2018 Q1  Q2  Q3  Q4 | 2019 ...
[  train the 2018 model ] [ score these four quarters ] [ next model ]
```

Take 2018 and three stocks. By 1 January 2018, every 2010–2017 quarter has ended, so those landmine labels are known. The model fits on that history. During 2018, each stock is scored on the day its TimePoint A is known, using only information from that day. The 2018 outcome joins the training set when 2019’s turn comes.

Inside each of those fits, B4 holds out the last four training quarters to draw the probability map. For the 2018 model, a preview tree is fit on 2010–2016, scored on 2017, and an isotonic curve is fit on those 2017 scores. The tree that scores 2018 is then refit on all of 2010–2017, and the 2017 curve rescales its raw scores into probabilities. 2017 stays inside the training window for that fold.

A raw score of 0.40 is rescaled by that curve. The fit looks at the last four training quarters, sees how often each raw score was actually a landmine, and draws a curve that only stays flat or rises. On 2024–2025, the highest probability tenth had an average predicted chance of 35.3% and an observed landmine rate of 36.9%.

## After the ten screening years

2024 and 2025 stayed sealed until the specification was frozen on 7 December 2026. After that, the same yearly walk-forward was run once on those two years: the 2024 model trains through 2023, the 2025 model trains through 2024. That was the confirmation look.

The file in `models/champion/` is a later, separate use of the same recipe: one fit through the first quarter of 2026, the second quarter of 2026 held out as a check, and the third quarter of 2026 scored with that saved model. It is a single saved fit. The ten yearly models from the study are the screening record, and this file is the one `score` and the report load.

A 2023 check that shuffles one column at a time puts the stock’s own volatility after the market is removed (`idio_vol`) first, then how far the price is below its 52-week high, then how many days late the filing was. Dropping the whole price-and-risk block hurts the most. Dropping the 12 fundamental ratios as a block barely moves the score. They stay because the feature list was frozen before that check.

## Extract a feature panel

Extract calls EDGAR and Yahoo for one post quarter and writes that quarter’s files under `data/raw/`. The company list is the CIKs already in `data/derived/panel.parquet`. Set `SEC_EDGAR_USER_AGENT` to a real contact string first. EDGAR rejects a placeholder address.

The `--quarter` flag is the post quarter: the quarter whose 10-Q or 10-K dates TimePoint A. The feature file is named for the nowcast quarter that follows. Extracting `2026Q3` writes the 2026Q4 panel.

```powershell
$env:SEC_EDGAR_USER_AGENT = "signal4orge you@email"
uv run signal4orge extract --quarter 2026Q3
```

That run writes:

- `data/raw/2026Q3/panel.parquet` — one row per company, with the 29 filing and price features known at TimePoint A
- `data/raw/2026Q3/bars.parquet` — daily bars downloaded for those names, plus SPY and VIX
- `data/raw/2026Q3/shares.parquet` — share-count facts used for size
- `data/raw/2026Q3/quarterly_feature_panel_4_2026.parquet` — one row per company for the 2026Q4 nowcast, with the 39 B4 columns

`fresh_at_a` on that last file is true when the last close is within 7 days of TimePoint A. A company with no periodic filing for the quarter is skipped. `--limit 1` tries a single CIK. `--force` replaces that quarter’s folder. A different post quarter gets its own folder. Extract leaves `data/derived/` as it found it.

## Run predictions

Predictions load the champion in `models/champion/model.joblib` and score fresh names from the study frame in `data/derived/`. A name is fresh when `fresh_at_a` is true. The command is pinned to `SCORE_QUARTER` in `src/signal4orge/model/spec.py`, currently `2026Q3`.

Fit or replace the champion from labeled quarters before that score quarter. The newest completed quarter is held out and checked. The first successful train is saved under `models/champion/`. A later train replaces it when rank correlation, precision, and the median-return gap are all strictly better.

```powershell
uv run signal4orge train
uv run signal4orge score
```

`score` does not refit. It writes:

- `data/scores/2026Q3.csv` — rank, ticker, score, weak flag, highest score first
- `data/scores/2026Q3.parquet` — the same scores plus the feature snapshot, model version, and as-of time, with the realized return left empty

A higher score is a weaker name. `weak_flag` marks the highest fifth of scores in that file. The probability itself is still the model’s estimate of landing in the worst 10% of the quarter.

## Generate a report

The report scores fresh quarters with the saved champion and writes one HTML file. `--serve` also hosts that file on this machine so Analyze can run.

```powershell
uv run python -m research.landmine_report_v3 --serve
```

Open `http://127.0.0.1:8765/`. The first view is every flagged name for the quarter you pick, rank 1 first. Rank 1 is the weakest score. Last price is the as-traded close on or before TimePoint A, the last price the model uses. Sector and index filters hide rows and leave the ranks as they are. The index list also includes NYSE and OTC, which keep names listed on that exchange. Click a name for the four quarters before that one. Red means the flag was confirmed: the name was flagged and then finished in the worst 10% of realized returns. Yellow means it was flagged and the finished quarter was not a landmine. A blank cell was not flagged, or the outcome is not known. The predicted quarter is shown in black on white.

2026Q4, every flagged name, weakest first.

![Flagged names for 2026Q4, with the last price the model used](docs/images/flagged-names.png)

NYSE keeps names listed on that exchange. Rank 12 is still rank 12.

![NYSE names from the 2026Q4 flagged list](docs/images/flagged-nyse.png)

AKTX is the weakest 2026Q4 name. Red was confirmed. Yellow was flagged and was not a landmine.

![AKTX timeline for the four prior quarters and the predicted quarter](docs/images/flagged-timeline.png)

Analyze searches recent news for that ticker, then asks OpenAI to say whether the name is likely to be a landmine in the quarter you picked. The browser sends the ticker and the quarter. The conclusion and the public source links come back. The two API keys stay in the server process.

Without `--serve`, the same command only writes `research/landmine_report_v3.html`. The list and the timeline still open. Analyze does not, because a file opened from disk cannot hold the keys.

A quarter picker covers 2025Q4 through 2026Q4 when those quarters have fresh rows. A flag is the highest 10% of scores in the full fresh universe for that quarter. Below the list, counts by sector show the S&P 500, Nasdaq-100, Dow 30, and the SEC exchange. A chart shows how the 2026Q3 flags lined up with realized returns.

Index membership comes from `research/constituents/`. Refresh those snapshots from the public Wikipedia lists with:

```powershell
uv run python -m research.landmine_report_v3 --refresh-constituents
```

Sectors are read from `C:\Users\dsobc\Desktop\signalforge3\notebooks\_yahoo_sector_cache.csv` when that file is present. With the file absent, every name is grouped as Unknown.

## Generate the goldmine report

The goldmine report scores the $2 billion universe and writes one HTML file. Historical display quarters use the walk-forward scores. The live quarter is scored with `research/reports/goldmine/model.joblib`. `--serve` hosts that file on this machine so Analyze can run.

```powershell
uv run python -m research.reports.goldmine.study
uv run python -m research.reports.goldmine.report_v5 --serve
```

Open `http://127.0.0.1:8767/`. The first view is every flagged name for the quarter you pick, rank 1 first. Rank 1 is the highest goldmine score. Click a name for the four quarters before that one. Green means the name was flagged and finished in the top return tenth. Yellow means it was flagged and finished outside that tenth. Analyze searches filings, growth, and financial condition, then asks whether the name looks like Gold or a Landmine. The keys stay on the server.

The second view is last quarter's top-gainer distribution. Band 10 is the highest score. Top gainer share is the number of top gainers in that band divided by the number of tickers in that band. If last quarter has no finished returns, the page keeps the unfinished note.

Without `--serve`, the same command only writes `research/reports/goldmine/goldmine_report_v5.html`. The list and the timeline still open. Analyze does not.

## Project layout

These are the folders the three commands use.

```
src/signal4orge/          the extract, train, and score commands
  extract/                calls EDGAR and Yahoo and writes the feature panel
  pipeline/               one runner for each command
  model/                  the frozen B4 feature list and the fit
  data/                   reads the historical frame in data/derived/
  stages/                 fits a challenger on completed quarters
research/                 the study, the HTML report, and the notes
  agents/                 Tavily search, then an OpenAI note, for one flagged name
  landmine/               code that built the historical frame and the screening tables
  constituents/           S&P 500, Nasdaq-100, and Dow 30 membership for the report
  notebooks/              a walkthrough of the saved study
  learn/                  the training guide and three lab notebooks
  reports/                the written record: summary, tables, and figures
  reports/goldmine/       the goldmine study, notebooks, and v5 report
  landmine_report_v3.py   writes the HTML report and can serve it
data/
  derived/                the historical frame that train, score, and the report read
  raw/                    one folder per extracted quarter, including the feature panel
  scores/                 the ranking written by score
models/
  champion/               the saved model that score and the report load
  challenger/             the latest train, kept until it replaces the champion
tests/                    checks for extract, train, and score
```

`src/signal4orge/` is the program you run. `extract/` fetches filings and prices. `pipeline/` is `extract`, `train`, and `score`. `model/` holds the 39 columns and the tree settings. `registry.py` and `serialization.py`, next to those folders, save and load the champion.

`research/` is everything around that program. `agents/` is the Analyze pipeline: search, then a short written conclusion. `landmine/` is the study that produced the historical frame. `landmine_report_v3.py` scores fresh quarters and writes `research/landmine_report_v3.html`. `reports/goldmine/` holds the current goldmine study, notebooks, and v5 report. `constituents/` is the index lists that page counts. `notebooks/` and `learn/` explain the landmine study. `reports/` is the published screening record, including `research/reports/landmine/summary.md` and the tables under `research/reports/landmine/tables/`. GitHub's language bar skips `research/`; the application code is `src/signal4orge/`.

`data/derived/` is the frame those commands already have. A new extract lands beside it, in `data/raw/2026Q3/`. `data/scores/` is the prediction file. `models/champion/model.joblib` is the model both `score` and the report load.

## Why TimePoint A is dated that way

A nowcast quarter runs April 1 through June 30. The 10-Q is filed on April 15, and the stock falls from $100 to $80 that day. It finishes June at $70.

TimePoint A is April 15. The label is the return from that day to June 30: $70 / $80 − 1 = −12.5%. The 10-Q is public, and the price is $80.

| Feature | April 15 (TimePoint A) | Dated April 1 | Dated June 30 |
|---|---|---|---|
| `net_profit_margin`, growth, leverage | The 10-Q filed that day | The same 10-Q, two weeks before it was public | The 10-Q, plus any later amendment |
| `n_gaap_tags_present`, `filing_form_10q` | Tags and form from that filing | A filing that does not exist yet | Later filings can add tags |
| `ret_1m`, `volatility_30d`, `idio_vol` | Bars ending at the $80 close | Bars ending at $100, before the filing moved the price | Bars that already include the path from $80 to $70 |
| `dist_52w_high_pct` | $80 versus the high so far | $100 versus the high so far | $70 versus the high, which is the end of the label |
| `log_market_cap`, `book_to_market` | April 15 price and the share count from the 10-Q | April 1 price with a share count from April 15 | June 30 price |

Dating the row April 1 puts the 10-Q into the fundamentals while the price features still show $100. The drop from $100 to $80 then falls inside the label. Dating it June 30 puts $70 into the price features, which is the end of the return the model is supposed to predict.
