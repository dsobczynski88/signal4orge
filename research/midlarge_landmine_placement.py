"""Where high realized returns fall when the landmine model is fit on mid-large names only.

The universe is the same $2 billion NYSE and Nasdaq set as the return-rank study.
The label stays the study label: worst 10% of the full quarter, not of this subset.
Each test year is scored by a B4 fit on earlier mid-large quarters only.
Flagged means the highest tenth of scores inside that mid-large quarter.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from research.midlarge_return_rank import (
    EXTRA_QUARTERS,
    MIN_NAMES,
    TEST_YEARS,
    assign_bands,
    load_listings,
    study_universe,
)
from signal4orge.data.frame import load_frame, split_correction_validated
from research.landmine.tree_spec import TARGET, b4_spec, fit_model, predict, quarter_index, quarter_label

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "research" / "reports" / "midlarge_landmine_placement"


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


def run() -> Path:
    features_ok = split_correction_validated()
    spec = b4_spec(features_ok)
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
        scored = test[["ticker", "now_q", "forward_return", TARGET]].copy()
        scored["score"] = predict(model, iso, spec, test)
        scored["quarter"] = label
        scored["risk_band"] = assign_bands(scored["score"]).to_numpy()
        scored["return_band"] = assign_bands(scored["forward_return"]).to_numpy()
        scored["flagged"] = scored["score"].rank(method="average", pct=True) > 0.9
        parts.append(scored)
        print(f"{label}: {len(test)} names, flagged {int(scored['flagged'].sum())}")

    scored = pd.concat(parts, ignore_index=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    scored.to_csv(OUT_DIR / "scored.csv", index=False)

    top = scored.loc[scored["return_band"] == 10]
    flagged = scored.loc[scored["flagged"]]
    placement = (
        top["risk_band"].value_counts(normalize=True).sort_index().rename("share").reset_index()
    )
    placement.columns = ["risk_band", "share"]
    placement.to_csv(OUT_DIR / "top_return_placement.csv", index=False)

    summary = {
        "names": int(len(scored)),
        "quarters": int(scored["quarter"].nunique()),
        "flagged": int(flagged.shape[0]),
        "top_returners": int(len(top)),
        "top_returners_flagged_share": float(top["flagged"].mean()),
        "flagged_that_were_top_returners": float((flagged["return_band"] == 10).mean()),
        "flagged_that_were_bottom_returners": float((flagged["return_band"] == 1).mean()),
        "median_risk_band_of_top_returners": float(top["risk_band"].median()),
        "median_return_flagged": float(flagged["forward_return"].median()),
        "median_return_unflagged": float(scored.loc[~scored["flagged"], "forward_return"].median()),
        "top_return_median": float(top["forward_return"].median()),
    }
    pd.Series(summary).to_csv(OUT_DIR / "summary.csv", header=["value"])
    print(summary)
    print(placement.to_string(index=False))
    return OUT_DIR


def main() -> None:
    run()


if __name__ == "__main__":
    main()
