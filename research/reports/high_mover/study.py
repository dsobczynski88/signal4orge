"""High-mover study for NYSE and Nasdaq names worth at least $2 billion.

The score is the landmine model's chance of a worst-10% quarter, refit on this
mid-large universe. A name is a high-mover when that score is in the highest
tenth of the quarter. The evaluation asks whether the flag, known at TimePoint A,
predicts a large realized move by quarter-end, up or down.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr

STUDY_DIR = Path(__file__).resolve().parent
REPO_ROOT = STUDY_DIR.parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from research.midlarge_return_rank import (  # noqa: E402
    EXTRA_QUARTERS,
    MIN_NAMES,
    TEST_YEARS,
    assign_bands,
    load_listings,
    study_universe,
)
from signal4orge.data.frame import load_frame, split_correction_validated  # noqa: E402
from research.landmine.tree_spec import TARGET, b4_spec, fit_model, predict, quarter_index, quarter_label  # noqa: E402

LARGE_MOVE = 0.20


def _test_quarters() -> list[tuple[str, int]]:
    pairs = []
    for year in TEST_YEARS:
        start = quarter_index(f"{year}Q1")
        for quarter in range(1, 5):
            pairs.append((f"{year}Q{quarter}", start))
    start_2026 = quarter_index("2026Q1")
    for label in EXTRA_QUARTERS:
        pairs.append((label, start_2026))
    return pairs


def score_study() -> pd.DataFrame:
    """Walk-forward scores and the high-mover flag for each test quarter."""
    spec = b4_spec(split_correction_validated())
    universe = study_universe(load_frame(), load_listings())
    universe = universe.loc[universe[TARGET].notna()].copy()
    parts: list[pd.DataFrame] = []
    fitted: dict[int, tuple] = {}
    for label, train_end in _test_quarters():
        quarter = quarter_index(label)
        test = universe.loc[universe["now_q"] == quarter]
        if len(test) < MIN_NAMES:
            print(f"{label}: skipped, {len(test)} names")
            continue
        if train_end not in fitted:
            train = universe.loc[universe["now_q"] < train_end]
            fitted[train_end] = fit_model(spec, train, TARGET, train_end)
            print(f"fit through {quarter_label(train_end - 1)}: {len(train)} rows")
        model, iso = fitted[train_end]
        scored = test[["ticker", "forward_return"]].copy()
        scored["quarter"] = label
        scored["score"] = predict(model, iso, spec, test)
        scored["score_band"] = assign_bands(scored["score"]).to_numpy()
        scored["return_band"] = assign_bands(scored["forward_return"]).to_numpy()
        scored["high_mover"] = scored["score"].rank(method="average", pct=True) > 0.9
        scored["abs_return"] = scored["forward_return"].abs()
        parts.append(scored)
        print(f"{label}: {len(test)} names, high-movers {int(scored['high_mover'].sum())}")
    return pd.concat(parts, ignore_index=True)


def group_rates(scored: pd.DataFrame) -> pd.DataFrame:
    """Outcome rates for high-movers and for the other names."""
    rows = []
    for name, group in (("high_mover", scored.loc[scored["high_mover"]]), ("other", scored.loc[~scored["high_mover"]])):
        rows.append(
            {
                "group": name,
                "n": int(len(group)),
                "median_return": float(group["forward_return"].median()),
                "median_abs_return": float(group["abs_return"].median()),
                "mean_abs_return": float(group["abs_return"].mean()),
                "large_move": float((group["abs_return"] >= LARGE_MOVE).mean()),
                "loss_20": float((group["forward_return"] <= -LARGE_MOVE).mean()),
                "gain_20": float((group["forward_return"] >= LARGE_MOVE).mean()),
                "worst_tenth": float((group["return_band"] == 1).mean()),
                "best_tenth": float((group["return_band"] == 10).mean()),
                "either_tail": float(group["return_band"].isin([1, 10]).mean()),
            }
        )
    return pd.DataFrame(rows)


def quarter_rates(scored: pd.DataFrame) -> pd.DataFrame:
    """One row per quarter: high-mover rate of a large move, against the other names."""
    rows = []
    for quarter, group in scored.groupby("quarter", sort=True):
        movers = group.loc[group["high_mover"]]
        other = group.loc[~group["high_mover"]]
        rows.append(
            {
                "quarter": quarter,
                "n": int(len(group)),
                "high_movers": int(len(movers)),
                "large_move_high_mover": float((movers["abs_return"] >= LARGE_MOVE).mean()),
                "large_move_other": float((other["abs_return"] >= LARGE_MOVE).mean()),
                "worst_tenth_high_mover": float((movers["return_band"] == 1).mean()),
                "best_tenth_high_mover": float((movers["return_band"] == 10).mean()),
                "spearman_abs": float(spearmanr(group["score"], group["abs_return"]).statistic),
                "spearman_return": float(spearmanr(group["score"], group["forward_return"]).statistic),
            }
        )
    return pd.DataFrame(rows)


def band_rates(scored: pd.DataFrame) -> pd.DataFrame:
    """Median absolute return and large-move rate in each score band. Band 10 is the highest score."""
    rows = []
    for band, group in scored.groupby("score_band", sort=True):
        rows.append(
            {
                "score_band": int(band),
                "n": int(len(group)),
                "median_return": float(group["forward_return"].median()),
                "median_abs_return": float(group["abs_return"].median()),
                "large_move": float((group["abs_return"] >= LARGE_MOVE).mean()),
                "worst_tenth": float((group["return_band"] == 1).mean()),
                "best_tenth": float((group["return_band"] == 10).mean()),
            }
        )
    return pd.DataFrame(rows)


def _pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def render_note(scored: pd.DataFrame, groups: pd.DataFrame, quarters: pd.DataFrame, bands: pd.DataFrame) -> str:
    movers = groups.set_index("group").loc["high_mover"]
    other = groups.set_index("group").loc["other"]
    large_lift = float(movers["large_move"] / other["large_move"])
    loss_lift = float(movers["loss_20"] / other["loss_20"])
    gain_lift = float(movers["gain_20"] / other["gain_20"])
    quarters_large = int((quarters["large_move_high_mover"] > quarters["large_move_other"]).sum())
    top = bands.set_index("score_band").loc[10]
    bottom = bands.set_index("score_band").loc[1]
    lines = [
        "# High-mover study",
        "",
        "This study keeps NYSE and Nasdaq names with a market cap of at least $2 billion at TimePoint A. The score is the landmine model's estimate, refit on that universe, of finishing in the worst 10% of the full quarter. A name is called a high-mover when its score is in the highest tenth of that mid-large quarter. The score is known at TimePoint A. The return runs from TimePoint A to quarter-end.",
        "",
        "The test window is 2019 through 2025, plus 2026Q1 and 2026Q2. Each test year is scored by a fit on earlier quarters in the same universe. The exchange list is today's SEC file, not the listing on the historical TimePoint A.",
        "",
        f"The scored set is {len(scored)} names across {scored['quarter'].nunique()} quarters. {int(scored['high_mover'].sum())} of those names are high-movers.",
        "",
        "## Predictive capability",
        "",
        f"A high-mover has a higher chance of a large move. {_pct(float(movers['large_move']))} of high-movers finished at least 20% away from the TimePoint A price, against {_pct(float(other['large_move']))} of the other names. That is {large_lift:.1f} times the rate of the other names. The high-mover rate was higher in {quarters_large} of {len(quarters)} quarters.",
        "",
        f"The median absolute return is {_pct(float(movers['median_abs_return']))} for high-movers and {_pct(float(other['median_abs_return']))} for the other names. Across quarters, the average Spearman correlation between the score and the absolute return is {quarters['spearman_abs'].mean():.3f}. The average correlation between the score and the signed return is {quarters['spearman_return'].mean():.3f}. The score tracks the size of the move more than the direction.",
        "",
        "## Downside and upside",
        "",
        f"The large moves are not symmetric. {_pct(float(movers['loss_20']))} of high-movers lost at least 20%, against {_pct(float(other['loss_20']))} of the other names, a lift of {loss_lift:.1f}. {_pct(float(movers['gain_20']))} of high-movers gained at least 20%, against {_pct(float(other['gain_20']))}, a lift of {gain_lift:.1f}.",
        "",
        f"High-movers also land in both return tails more often. {_pct(float(movers['worst_tenth']))} finished in the worst return tenth, against {_pct(float(other['worst_tenth']))}. {_pct(float(movers['best_tenth']))} finished in the best return tenth, against {_pct(float(other['best_tenth']))}. The median signed return is {_pct(float(movers['median_return']))} for high-movers and {_pct(float(other['median_return']))} for the other names.",
        "",
        "## Score bands",
        "",
        "Band 10 is the highest score. Band 1 is the lowest. The highest band has the largest median absolute return and the highest large-move rate.",
        "",
        "| Score band | Names | Median return | Median absolute return | Move of at least 20% | Worst return tenth | Best return tenth |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in bands.itertuples(index=False):
        lines.append(
            f"| {int(row.score_band)} | {int(row.n)} | {_pct(row.median_return)} | {_pct(row.median_abs_return)} | {_pct(row.large_move)} | {_pct(row.worst_tenth)} | {_pct(row.best_tenth)} |"
        )
    lines.extend(
        [
            "",
            f"Band 10's median absolute return is {_pct(float(top['median_abs_return']))}. Band 1's is {_pct(float(bottom['median_abs_return']))}.",
            "",
            "## Reading",
            "",
            "The high-mover flag has predictive capability for the size of the coming move. It is not a winner screen and not a pure loser screen. A high-mover is more likely to finish far from the TimePoint A price, and more of those large moves are losses than gains.",
            "",
            "Group rates are in `groups.csv`. Quarter rates are in `quarters.csv`. Score-band rates are in `bands.csv`.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    scored = score_study()
    groups = group_rates(scored)
    quarters = quarter_rates(scored)
    bands = band_rates(scored)
    scored.to_csv(STUDY_DIR / "scored.csv", index=False)
    groups.to_csv(STUDY_DIR / "groups.csv", index=False)
    quarters.to_csv(STUDY_DIR / "quarters.csv", index=False)
    bands.to_csv(STUDY_DIR / "bands.csv", index=False)
    (STUDY_DIR / "note.md").write_text(render_note(scored, groups, quarters, bands), encoding="utf-8")
    print(f"wrote {STUDY_DIR}")


if __name__ == "__main__":
    main()
