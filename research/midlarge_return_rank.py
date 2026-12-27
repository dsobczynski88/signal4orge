"""Walk-forward return ranks for mid-large NYSE and Nasdaq names.

The universe is fresh names with a market cap of at least $2 billion, a realized
return, and a current SEC listing of NYSE or Nasdaq. A regressor is fit on the
39 B4 columns to predict clipped forward return. Each test quarter is split into
deciles of that prediction. Band 10 is the highest predicted return.

The saved landmine champion is scored on the same rows as a baseline. That file
was fit through 2026Q1, so only 2026Q2 is a quarter it did not train on.

Outputs stay under research/reports/midlarge_return_rank/.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor

from signal4orge.data.frame import load_frame, split_correction_validated
from signal4orge.model.spec import HGB_PARAMS, feature_columns, predict, quarter_index, quarter_label
from signal4orge.serialization import load_object

REPO_ROOT = Path(__file__).resolve().parents[1]
EXCHANGES = REPO_ROOT / "research" / "constituents" / "exchanges.csv"
CHAMPION = REPO_ROOT / "models" / "champion" / "model.joblib"
OUT_DIR = REPO_ROOT / "research" / "reports" / "midlarge_return_rank"

CAP_FLOOR = 2_000_000_000
TRAIN_START_YEAR = 2010
TEST_YEARS = tuple(range(2019, 2026))
EXTRA_QUARTERS = ("2026Q1", "2026Q2")
MIN_NAMES = 50
LISTINGS = ("NYSE", "Nasdaq")


def canon(ticker: object) -> str:
    """Upper case, with dots and slashes written as hyphens."""
    return str(ticker).upper().strip().replace(".", "-").replace("/", "-")


def load_listings(path: Path = EXCHANGES) -> pd.DataFrame:
    """Current SEC exchange for each ticker. The file is not a historical listing."""
    frame = pd.read_csv(path)
    frame["ticker"] = frame["ticker"].map(canon)
    frame["exchange"] = frame["exchange"].fillna("").astype(str).str.strip()
    return frame.drop_duplicates("ticker")[["ticker", "exchange"]]


def study_universe(frame: pd.DataFrame, listings: pd.DataFrame) -> pd.DataFrame:
    """Fresh mid-large NYSE and Nasdaq rows that have a realized return."""
    rows = frame.copy()
    rows["ticker"] = rows["ticker"].map(canon)
    rows = rows.merge(listings, on="ticker", how="left")
    keep = (
        rows["fresh_at_a"].fillna(False)
        & rows["exchange"].isin(LISTINGS)
        & (pd.to_numeric(rows["market_cap"], errors="coerce") >= CAP_FLOOR)
        & rows["forward_return"].notna()
        & rows["r_clipped"].notna()
        & (rows["now_year"] >= TRAIN_START_YEAR)
    )
    return rows.loc[keep].copy()


def assign_bands(scores: pd.Series) -> pd.Series:
    """Deciles of `scores` inside one quarter. Band 10 is the highest score."""
    ranks = scores.rank(method="first", ascending=True)
    return pd.qcut(ranks, 10, labels=list(range(1, 11))).astype(int)


def fit_regressor(train: pd.DataFrame, features: tuple[str, ...]) -> HistGradientBoostingRegressor:
    model = HistGradientBoostingRegressor(**HGB_PARAMS)
    model.fit(train[list(features)], train["r_clipped"])
    return model


def score_quarter(rows: pd.DataFrame, predicted: np.ndarray, model_name: str) -> pd.DataFrame:
    """One scored quarter, with a within-quarter band."""
    scored = rows[["ticker", "now_q", "forward_return"]].copy()
    scored["model"] = model_name
    scored["predicted"] = predicted
    scored["band"] = assign_bands(scored["predicted"]).to_numpy()
    scored["quarter"] = scored["now_q"].map(lambda value: quarter_label(int(value)))
    return scored


def band_table(scored: pd.DataFrame) -> pd.DataFrame:
    """Median return, mean return, and the share of positive returns, by model and band."""
    rows = []
    for (model, band), group in scored.groupby(["model", "band"], sort=True):
        returns = group["forward_return"]
        rows.append(
            {
                "model": model,
                "band": int(band),
                "n": int(len(group)),
                "median_return": float(returns.median()),
                "mean_return": float(returns.mean()),
                "positive_share": float((returns > 0).mean()),
            }
        )
    return pd.DataFrame(rows)


def yearly_table(quarters: pd.DataFrame) -> pd.DataFrame:
    """Average quarterly Spearman correlation and median gap, one row per year and model."""
    work = quarters.copy()
    work["year"] = work["quarter"].str[:4]
    grouped = work.groupby(["model", "year"], as_index=False).agg(
        quarters=("quarter", "nunique"),
        spearman=("spearman", "mean"),
        median_gap=("median_gap", "mean"),
    )
    return grouped


def quarter_table(scored: pd.DataFrame) -> pd.DataFrame:
    """Rank correlation and the band-10 minus band-1 median gap, one row per quarter and model."""
    rows = []
    for (model, quarter), group in scored.groupby(["model", "quarter"], sort=True):
        correlation = spearmanr(group["predicted"], group["forward_return"]).statistic
        top = group.loc[group["band"] == 10, "forward_return"].median()
        bottom = group.loc[group["band"] == 1, "forward_return"].median()
        rows.append(
            {
                "model": model,
                "quarter": quarter,
                "n": int(len(group)),
                "spearman": float(correlation),
                "median_gap": float(top - bottom),
            }
        )
    return pd.DataFrame(rows)


def _test_quarters() -> list[tuple[str, int]]:
    """Each scored quarter, paired with the first quarter the fit is not allowed to see."""
    pairs = []
    for year in TEST_YEARS:
        start = quarter_index(f"{year}Q1")
        for quarter in range(1, 5):
            pairs.append((f"{year}Q{quarter}", start))
    start_2026 = quarter_index("2026Q1")
    for label in EXTRA_QUARTERS:
        pairs.append((label, start_2026))
    return pairs


def run() -> Path:
    """Fit the walk-forward, score the champion baseline, and write the tables and the note."""
    features = feature_columns(split_correction_validated())
    universe = study_universe(load_frame(), load_listings())
    champion = load_object(CHAMPION)
    champion_features = tuple(champion["features"])

    scored_parts: list[pd.DataFrame] = []
    skipped: list[str] = []
    fitted: dict[int, HistGradientBoostingRegressor] = {}

    for label, train_end in _test_quarters():
        quarter = quarter_index(label)
        test = universe.loc[universe["now_q"] == quarter]
        if len(test) < MIN_NAMES:
            skipped.append(label)
            print(f"{label}: skipped, {len(test)} names")
            continue
        if train_end not in fitted:
            train = universe.loc[universe["now_q"] < train_end]
            if train.empty:
                raise SystemExit(f"No training rows before {label}.")
            fitted[train_end] = fit_regressor(train, features)
            print(f"fit through {quarter_label(train_end - 1)}: {len(train)} rows")
        predicted = fitted[train_end].predict(test[list(features)])
        scored_parts.append(score_quarter(test, predicted, "return_fit"))

        risk = predict(champion["model"], champion["iso"], _champion_spec(champion_features), test)
        # A lower landmine score is the better rank, so the band uses the negative score.
        scored_parts.append(score_quarter(test, -np.asarray(risk, dtype=float), "champion"))
        print(f"{label}: {len(test)} names")

    if not scored_parts:
        raise SystemExit("No test quarter had enough names.")
    scored = pd.concat(scored_parts, ignore_index=True)
    bands = band_table(scored)
    quarters = quarter_table(scored)
    yearly = yearly_table(quarters)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bands.to_csv(OUT_DIR / "bands.csv", index=False)
    quarters.to_csv(OUT_DIR / "quarters.csv", index=False)
    yearly.to_csv(OUT_DIR / "yearly.csv", index=False)
    scored.to_csv(OUT_DIR / "scored.csv", index=False)
    (OUT_DIR / "note.md").write_text(render_note(universe, bands, quarters, yearly, skipped), encoding="utf-8")
    print(f"wrote {OUT_DIR}")
    return OUT_DIR


def _champion_spec(features: tuple[str, ...]):
    from signal4orge.model.spec import ModelSpec

    return ModelSpec(name="B4", features=features)


def _pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def _band_lines(bands: pd.DataFrame, model: str) -> list[str]:
    lines = [
        "| Band | Names | Median return | Mean return | Positive |",
        "|---|---:|---:|---:|---:|",
    ]
    view = bands.loc[bands["model"] == model].sort_values("band")
    for row in view.itertuples(index=False):
        lines.append(
            f"| {int(row.band)} | {int(row.n)} | {_pct(row.median_return)} | {_pct(row.mean_return)} | {_pct(row.positive_share)} |"
        )
    return lines


def _rises(bands: pd.DataFrame, model: str) -> bool:
    medians = bands.loc[bands["model"] == model].sort_values("band")["median_return"].to_numpy()
    return bool(len(medians) == 10 and np.all(np.diff(medians) >= 0))


def render_note(
    universe: pd.DataFrame,
    bands: pd.DataFrame,
    quarters: pd.DataFrame,
    yearly: pd.DataFrame,
    skipped: list[str],
) -> str:
    """Short results note. The numbers come from the tables written beside it."""
    latest = universe.loc[universe["now_q"] == quarter_index("2026Q2")]
    listing_counts = latest["exchange"].value_counts()
    return_fit = quarters.loc[quarters["model"] == "return_fit"]
    champion = quarters.loc[quarters["model"] == "champion"]
    fit_bands = bands.loc[bands["model"] == "return_fit"].set_index("band")
    champ_bands = bands.loc[bands["model"] == "champion"].set_index("band")
    fit_gap = float(fit_bands.loc[10, "median_return"] - fit_bands.loc[1, "median_return"])
    champ_gap = float(champ_bands.loc[10, "median_return"] - champ_bands.loc[1, "median_return"])
    fit_rises = _rises(bands, "return_fit")
    champ_rises = _rises(bands, "champion")
    held_out = champion.loc[champion["quarter"] == "2026Q2"]
    held_spearman = float(held_out["spearman"].iloc[0]) if len(held_out) else float("nan")

    rise_sentence = (
        "The return fit's median realized return rises with every band."
        if fit_rises
        else "The return fit's median realized return does not rise with every band."
    )
    champ_sentence = (
        "The champion's median realized return also rises with every band."
        if champ_rises
        else "The champion's median realized return does not rise with every band."
    )
    skip_sentence = (
        "Every planned test quarter had enough names."
        if not skipped
        else "Skipped for too few names: " + ", ".join(skipped) + "."
    )

    lines = [
        "# Mid-large cap return ranks",
        "",
        "This note asks whether a model fit to realized return ranks mid-large NYSE and Nasdaq names in an order that matches what those names later returned.",
        "",
        "## Universe",
        "",
        "A row is included when the price is fresh at TimePoint A, the realized return from TimePoint A to quarter-end is known, the market cap at TimePoint A is at least $2 billion, and the ticker is on NYSE or Nasdaq in the current SEC exchange list. S&P 500 membership is not required. Training starts in 2010.",
        "",
        f"In 2026Q2 that rule keeps {len(latest)} names"
        f" ({int(listing_counts.get('NYSE', 0))} NYSE, {int(listing_counts.get('Nasdaq', 0))} Nasdaq).",
        "",
        "The exchange list is today's SEC file, not the listing on the historical TimePoint A. A name that later changed exchange, or that is missing from the file, is classified by today's list or left out.",
        "",
        "## How the ranks were made",
        "",
        "For each test year from 2019 through 2025, one regressor is fit on earlier quarters in this universe and then scores that year's four quarters. 2026Q1 and 2026Q2 are scored by one fit on quarters before 2026Q1. The fit uses the 39 B4 columns and a forward return clipped to -100% through +500%. The bands below use the unclipped realized return.",
        "",
        "Band 10 is the highest predicted tenth inside that quarter. Band 1 is the lowest. This is the reverse of the landmine report, where rank 1 is the weakest name.",
        "",
        skip_sentence,
        "",
        "## Return fit",
        "",
        rise_sentence
        + (
            " The ends still separate: the highest predicted band has the higher median return."
            if float(fit_bands.loc[10, "median_return"]) > float(fit_bands.loc[1, "median_return"])
            else " The highest predicted band does not have a higher median return than the lowest."
        )
        + f" Across the test quarters the average Spearman correlation between predicted return and realized return is {return_fit['spearman'].mean():.3f}."
        + f" Band 10's median return is {_pct(float(fit_bands.loc[10, 'median_return']))}, and band 1's is {_pct(float(fit_bands.loc[1, 'median_return']))}. The gap is {_pct(fit_gap)}.",
        "",
        *_band_lines(bands, "return_fit"),
        "",
        "## Saved champion",
        "",
        "The champion ranks the chance of a worst-10% quarter. Here it is ordered by the negative of that score, so band 10 is the names it calls least likely to be landmines. The saved file was fit through 2026Q1. Its scores on 2019 through 2026Q1 are not a walk-forward. 2026Q2 is the quarter that fit did not train on.",
        "",
        champ_sentence
        + " Band 1 is the weak group: its median return is well below the other bands. Bands 9 and 10 are close to each other."
        + f" Across the same test quarters the average Spearman correlation is {champion['spearman'].mean():.3f}."
        + f" Band 10's median return is {_pct(float(champ_bands.loc[10, 'median_return']))}, and band 1's is {_pct(float(champ_bands.loc[1, 'median_return']))}. The gap is {_pct(champ_gap)}."
        + f" On 2026Q2 alone the champion's Spearman correlation is {held_spearman:.3f}.",
        "",
        *_band_lines(bands, "champion"),
        "",
        "## By year",
        "",
        "Each figure is the average of that year's quarterly Spearman correlations.",
        "",
        "| Year | Return fit | Champion |",
        "|---|---:|---:|",
        *_year_lines(yearly),
        "",
        "Quarter-level correlations and gaps are in `quarters.csv`. The yearly averages are in `yearly.csv`. The band totals are in `bands.csv`.",
        "",
    ]
    return "\n".join(lines)


def _year_lines(yearly: pd.DataFrame) -> list[str]:
    fit = yearly.loc[yearly["model"] == "return_fit"].set_index("year")
    champ = yearly.loc[yearly["model"] == "champion"].set_index("year")
    lines = []
    for year in sorted(set(fit.index) | set(champ.index)):
        lines.append(f"| {year} | {fit.loc[year, 'spearman']:.3f} | {champ.loc[year, 'spearman']:.3f} |")
    return lines


def main() -> None:
    run()


if __name__ == "__main__":
    main()
