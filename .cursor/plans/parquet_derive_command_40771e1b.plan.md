---
name: "Parquet derive command"
overview: "Add Yahoo and EDGAR calls in signal4orge that fill all 39 B4 features for one post quarter. Copy the 29 panel formulas, reuse the existing 10 size-feature formulas, and leave the Postgres landing stack behind."
todos:
  - id: "copy-features"
    content: "Copy timepoint, technicals, fundamentals, and miss into src/signal4orge/extract/features so the 29 panel columns are computed here, and bring their pure unit tests."
    status: completed
  - id: "fetch"
    content: "Add src/signal4orge/extract/edgar.py and yahoo.py. Those two files are the EDGAR and Yahoo calls, including SPY and ^VIX, plus the short Windows CA helper."
    status: completed
  - id: "merge-run"
    content: "Add run.py that merges the new quarter into the parquet files, then runs labels and size_features so the frame has all 39 feature columns."
    status: completed
  - id: "cli-doc"
    content: "Add `signal4orge extract --quarter`, and point extraction_pipeline.md at it, including what was not ported."
    status: completed
isProject: false
---

# Yahoo and EDGAR calls that fill the 39 features

The extract lives in [src/signal4orge/extract/](src/signal4orge/extract/). That package calls EDGAR and Yahoo itself. It does not shell out to signalforge3, and it does not read the signalforge3 CSV dumps.

`signal4orge extract` leaves every B4 column filled for that post quarter. The 39 names are `feature_columns` in [src/signal4orge/model/spec.py](src/signal4orge/model/spec.py): the 29 `PANEL_FEATURES` plus the 10 `SIZE_FEATURES`.

Two calls, then the formulas that already match the frozen model:

- **EDGAR** `companyfacts` for each CIK. This dates TimePoint A and fills the filing columns and the fundamental columns. The share-count facts are what market cap, turnover, and the split correction use.
- **Yahoo** unadjusted daily bars for the company, `SPY`, and `^VIX`, through A. This fills the 11 price and risk columns and the six dollar-volume and liquidity columns. Beta, idiosyncratic volatility, and `vix_level` stay empty without `SPY` and `^VIX`.

`book_to_market` and `earnings_yield` use both. The panel value is EDGAR book or earnings over the Yahoo price. [research/landmine/size_features.py](research/landmine/size_features.py) then divides by the split factor inferred from the EDGAR share counts. When that check passes, [src/signal4orge/data/frame.py](src/signal4orge/data/frame.py) puts those corrected values in the two modeling columns.

The other 10 columns are already implemented in `size_features.py`. The new code does not rewrite them. It has to download the bars and share counts that function reads. `log_market_cap`, `log_price`, `price_under_5`, and `turnover_60d` need both sources. The six dollar-volume columns need bars only.

```mermaid
flowchart LR
  edgar[EDGAR companyfacts]
  yahoo[Yahoo bars plus SPY and VIX]
  panel[29 panel columns]
  size[10 size columns]
  frame[39 feature columns]
  edgar --> panel
  yahoo --> panel
  edgar --> size
  yahoo --> size
  panel --> frame
  size --> frame
```

The rows land in the parquet files [research/landmine/prepare.py](research/landmine/prepare.py) already defines: `panel.parquet`, `bars.parquet`, and `shares_facts.parquet`. [research/landmine/labels.py](research/landmine/labels.py) rebuilds the return the size step needs. The command is finished when `load_frame()` has every name from `feature_columns` for the new quarter. It does not write `data/scores/`, does not change `SCORE_QUARTER`, and does not add Postgres.

The universe is the CIKs already in `panel.parquet`. This command adds a quarter for those names. It does not rebuild 2010–2026 from the SEC ticker list. If `panel.parquet` is missing, it stops and says so.

## What is overengineered, and what is kept

[src/etl/pipeline.py](C:/Users/dsobc/Desktop/signalforge3/src/etl/pipeline.py) is about a thousand lines of session handling, commit batches, skip-if-landed checks, and Google News. [src/etl/extract/base.py](C:/Users/dsobc/Desktop/signalforge3/src/etl/extract/base.py) exists so Polygon, EDGAR, and Yahoo share a landing row. None of that is needed to append a quarter.

Leave these behind:

- Postgres, SQLAlchemy, `raw_landing`, content hashes, and the raw companyfacts blob
- Polygon, Google News, sentiment, sectors, and the `recompute_*` repair jobs
- `backfill_indexes` as its own command. SPY and `^VIX` are just two more downloads in the same run
- The 7.2 GB facts dump. Tag count still sees every us-gaap concept in memory. Only the three share concepts are appended to `shares_facts.parquet`
- Progress bars, run-log files, and the debug block inside the Yahoo CA helper

Keep these, copied rather than rewritten. They are the 29 panel columns. The 10 size columns stay in `research/landmine/size_features.py`:

- [src/features/timepoint.py](C:/Users/dsobc/Desktop/signalforge3/src/features/timepoint.py)
- [src/features/technicals.py](C:/Users/dsobc/Desktop/signalforge3/src/features/technicals.py)
- [src/features/fundamentals.py](C:/Users/dsobc/Desktop/signalforge3/src/features/fundamentals.py)
- [src/features/miss.py](C:/Users/dsobc/Desktop/signalforge3/src/features/miss.py)
- The pure half of [src/etl/parse/companyfacts.py](C:/Users/dsobc/Desktop/signalforge3/src/etl/parse/companyfacts.py): `rows_from_companyfacts_payload` and `dedupe_min_filed`. The session upsert stays behind
- Their unit tests that do not open a database: `test_timepoint.py`, `test_technicals.py`, `test_fundamentals.py`, `test_miss.py`, and the payload cases in `test_parse_companyfacts.py`

`n_gaap_tags_present` counts every concept on the filing. Filtering the JSON down to the model concepts would change that column, so the parse keeps every us-gaap fact until the row is built.

The Yahoo CA helper in [src/etl/extract/yfinance.py](C:/Users/dsobc/Desktop/signalforge3/src/etl/extract/yfinance.py) stays, shortened. On this machine Yahoo's certificate is signed by the Norton root, and `curl_cffi` does not see it. Drop the agent-log region. Do not turn it into a class.

## Where it lives

[pyproject.toml](pyproject.toml) installs only `src/signal4orge`. The Yahoo and EDGAR calls have to sit in that tree, or `uv run signal4orge extract` cannot reach them. `research/landmine/` is the study. It is not in the installed package, and it never calls SEC or Yahoo.

```text
src/signal4orge/extract/
  edgar.py       # httpx GET to data.sec.gov and www.sec.gov
  yahoo.py       # yfinance download, auto_adjust=False
  features/      # timepoint, technicals, fundamentals, miss — the 29 panel columns
  run.py         # one quarter: call the two APIs, write parquet, then the 10 size columns
```

`edgar.py` and `yahoo.py` are the only source-API clients:

```python
def fetch_companyfacts(cik: str) -> dict:
    padded = str(cik).zfill(10)
    url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{padded}.json"
    return _get_json(url)  # User-Agent, 0.25s pace, a few retries


def download_bars(ticker: str, start: date, end: date) -> pd.DataFrame:
    _prepare_curl_ca_bundle()
    frame = yf.download(ticker, start=start.isoformat(), end=end_exclusive, auto_adjust=False, progress=False)
    return _bars(ticker, frame)  # ticker, trading_date, close, volume, fetched_at
```

`run.py` calls those two functions for each CIK, plus `SPY` and `^VIX`. The 29 panel columns are computed in `features/` from the JSON and the bars just downloaded. The 10 size columns stay in [research/landmine/size_features.py](research/landmine/size_features.py), which this repo already has. That file reads the parquet `run.py` just wrote. It does not call an API. `run.py` invokes it in-process at the end of the same command.

[src/signal4orge/pipeline/extract_pipeline.py](src/signal4orge/pipeline/extract_pipeline.py) is the job entry. Its `run` method calls `extract.run` and passes the quarter. The formulas and the HTTP calls do not go in that class.

Do not put this in [src/signal4orge/stages/data_ingestion.py](src/signal4orge/stages/data_ingestion.py) or [data_transformation.py](src/signal4orge/stages/data_transformation.py). Those stubs describe a five-feature landing table. Filling them would hide the API calls and the 39 columns.

`research/landmine/prepare.py` stays the historical CSV path. The new command writes the parquet schema that file already produces, so labels and size features do not change. New rows leave `stored_forward_return` and `stored_label` empty. The label step rebuilds the return from bars and already tolerates a missing stored return.

Add `yfinance` and `httpx` to [pyproject.toml](pyproject.toml). Do not add SQLAlchemy or tqdm.

## The run

`SEC_EDGAR_USER_AGENT` is required, the same rule as signalforge3: a real contact string, not `example.com`. EDGAR is paced at 0.25 seconds. Yahoo is paced at 1 second. A missing ticker returns no bars and the name is skipped. Other HTTP errors raise.

`--quarter` is the post quarter, matching signalforge3. For a 2026Q4 nowcast you pass `2026Q3`. `--limit` stops after N CIKs so one name can be tried. `--force` replaces rows for that post quarter. Without it, a CIK that already has the quarter is left alone, and a CIK with no periodic filing is skipped.

```python
def extract_quarter(quarter: str, *, limit: int | None = None, force: bool = False) -> None:
    post = parse_quarter(quarter)
    universe = load_universe(config.PANEL_PARQUET)  # cik, ticker; stops if the file is missing
    if limit is not None:
        universe = universe.head(limit)
    have = set() if force else existing_keys(config.PANEL_PARQUET, post)

    panel_rows: list[dict] = []
    bar_frames: list[pd.DataFrame] = []
    share_rows: list[dict] = []
    ensure_index_bars(post)  # SPY from A-420 days, ^VIX from A-10 days, through A plus 75 days

    for cik, ticker in universe.itertuples(index=False):
        if (cik, post.year, post.quarter) in have:
            continue
        facts = parse_companyfacts(fetch_companyfacts(cik), cik=cik, ticker=ticker)
        records = [FactRecord(**row) for row in facts]
        if resolve_timepoint_a(post, records) is None:
            continue
        bars = bars_for_row(ticker, records, post)  # download only when the local file does not cover A
        row = build_panel_row(records, bars, cik=cik, ticker=ticker, post=post)
        if row is None:
            continue
        panel_rows.append(panel_frame_row(row))  # prepare.py columns, null stored return and label
        bar_frames.append(bars)
        share_rows.extend(share_facts(facts))

    merge_parquet(config.PANEL_PARQUET, panel_rows, keys=["cik", "end_year", "end_quarter"])
    merge_parquet(config.BARS_PARQUET, bar_frames, keys=["ticker", "trading_date"])
    merge_parquet(config.SHARES_PARQUET, share_rows, keys=["cik", "concept", "period_end", "filed", "unit"])
    labels.main()
    size_features.main()
    _require_39()
```

`_require_39` loads the frame and checks the new quarter against the model list:

```python
def _require_39() -> None:
    columns = feature_columns(split_correction_validated())
    frame = load_frame()
    missing = [name for name in columns if name not in frame.columns]
    if missing:
        raise SystemExit(f"Extract did not produce {', '.join(missing)}.")
```

That list is 39 names when the split check passes, and 35 when it fails, because the four split-dependent size columns are dropped. The check follows `feature_columns` either way.

`panel_frame_row` adds `post_q`, `now_q`, and `now_year` the same way `prepare.build_panel` does, and keeps `filing_form` plus the columns in `config.PANEL_FEATURES`. The 8-K dummy is still computed inside `miss.py` and is not written. That column is not a model input.

`merge_parquet` reads the existing file, concatenates, drops duplicate keys, and writes the whole file back. One run at a time. Two overlapping runs would tear `data/derived/`.

Bars for a name are downloaded only when the stored series does not cover `[A - 420 days, A]`. The download uses `auto_adjust=False` and keeps `Close`, which is the series the study already treats as split-adjusted to the download date. `size_features` remains the split correction. This command does not invent a second one.

## Command and tests

In [src/signal4orge/__init__.py](src/signal4orge/__init__.py):

```python
extract = commands.add_parser("extract", help="Call EDGAR and Yahoo and fill the 39 features for one post quarter.")
extract.add_argument("--quarter", required=True, help="Post quarter, for example 2026Q3.")
extract.add_argument("--limit", type=int)
extract.add_argument("--force", action="store_true")
```

```powershell
$env:SEC_EDGAR_USER_AGENT = "signal4orge you@email"
uv run signal4orge extract --quarter 2026Q3 --limit 1
uv run signal4orge extract --quarter 2026Q3
```

Tests that do not hit the network:

- Copied feature and companyfacts tests, with imports pointed at `signal4orge.extract`
- A merge test on a tiny parquet: a second run does not duplicate a CIK-quarter, and `--force` replaces it
- A skip test: no periodic filing means no new panel row
- `fetch_companyfacts` and `download_bars` are monkeypatched in those tests
- A column test: after a fake quarter is merged and the size step is run on that tiny frame, `feature_columns` names are present

In [research/learn/extraction_pipeline.md](research/learn/extraction_pipeline.md), replace the signalforge3 batch as the way to refresh a quarter. The command above is the path. State, in a short paragraph, that Postgres, news, sentiment, Polygon, and a second set of formulas were not ported, and that `prepare` remains the way to rebuild from the old CSV dumps. Add the same `extract` line to the "Where it stands" paragraph in [README.md](README.md).
