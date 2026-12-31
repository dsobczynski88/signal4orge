"""Score the mid-large best-10% model and the lag and sector variants.

The label is finishing in the best 10% of the full quarter. The flag is the
highest score tenth inside the mid-large quarter. Band 10 is the highest score.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

STUDY_DIR = Path(__file__).resolve().parent
REPO_ROOT = STUDY_DIR.parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from research.reports.high_mover.lag_sector_check import add_lags, add_sector  # noqa: E402
from research.midlarge_return_rank import load_listings, study_universe  # noqa: E402
from signal4orge.data.frame import load_frame, split_correction_validated  # noqa: E402
from research.landmine.tree_spec import ModelSpec, feature_columns  # noqa: E402

TARGET = "y_top10"


def add_top_label(frame: pd.DataFrame) -> pd.DataFrame:
    """Best 10% of the full eligible quarter, mirroring the stored bottom-10% cut."""
    out = frame.copy()
    eligible = out["eligible"].fillna(False)
    pct = out.loc[eligible].groupby("now_q")["forward_return"].rank(pct=True, method="average")
    out[TARGET] = pd.NA
    out.loc[eligible, TARGET] = (pct >= 0.90).astype(float)
    return out


def summarize(name: str, scored: pd.DataFrame) -> dict:
    flag = scored.loc[scored["flagged"]]
    other = scored.loc[~scored["flagged"]]
    aucs = []
    beats = 0
    sp_ret = []
    for _, group in scored.groupby("quarter"):
        flagged = group.loc[group["flagged"]]
        rest = group.loc[~group["flagged"]]
        if group[TARGET].nunique() == 2:
            aucs.append(float(roc_auc_score(group[TARGET].astype(int), group["score"])))
        beats += int((flagged["return_band"] == 10).mean() > (rest["return_band"] == 10).mean())
        sp_ret.append(float(spearmanr(group["score"], group["forward_return"]).statistic))
    row = {
        "model": name,
        "auc": sum(aucs) / len(aucs),
        "flag_best": float((flag["return_band"] == 10).mean()),
        "flag_worst": float((flag["return_band"] == 1).mean()),
        "flag_top_label": float(flag[TARGET].mean()),
        "flag_median": float(flag["forward_return"].median()),
        "other_best": float((other["return_band"] == 10).mean()),
        "score_median": float(scored["score"].median()),
        "score_flag_median": float(flag["score"].median()),
        "spearman_return": sum(sp_ret) / len(sp_ret),
        "best_quarters": beats,
        "quarters": int(scored["quarter"].nunique()),
        "flagged_n": int(scored["flagged"].sum()),
    }
    print(name)
    for key, value in row.items():
        if key == "model":
            continue
        print(f"  {key}: {value if isinstance(value, int) else round(float(value), 4)}")
    return row


def main() -> None:
    frame = add_top_label(load_frame())
    features = feature_columns(split_correction_validated())
    universe = study_universe(frame, load_listings())
    universe = universe.loc[universe[TARGET].notna()].copy()
    universe[TARGET] = universe[TARGET].astype(float)
    lagged, lag_names = add_lags(universe, frame, features)
    with_sector, sector_names = add_sector(universe)
    lagged_sector, _ = add_sector(lagged)
    specs = {
        "current quarter": (ModelSpec(name="W", features=features), universe),
        "current quarter + sector": (
            ModelSpec(name="Wsector", features=tuple(features) + tuple(sector_names)),
            with_sector,
        ),
        "past 4 quarters": (
            ModelSpec(name="Wlag4", features=tuple(features) + tuple(lag_names)),
            lagged,
        ),
        "past 4 quarters + sector": (
            ModelSpec(name="Wlag4sector", features=tuple(features) + tuple(lag_names) + tuple(sector_names)),
            lagged_sector,
        ),
    }
    rows = []
    baseline = None
    for name, (spec, data) in specs.items():
        print(f"RUN {name}")
        # walk() scores TARGET from the imported worst-10% name, so score here directly.
        scored = walk_winner(spec, data, name)
        if baseline is None:
            baseline = scored
        rows.append(summarize(name, scored))
    print("BASELINE SCORE BANDS")
    baseline = baseline.copy()
    baseline["score_band"] = baseline.groupby("quarter")["score"].transform(
        lambda scores: pd.qcut(scores.rank(method="first"), 10, labels=list(range(1, 11))).astype(int)
    )
    for band, group in baseline.groupby("score_band"):
        print(
            int(band),
            "n",
            len(group),
            "score",
            round(float(group["score"].median()), 4),
            "best",
            round(float((group["return_band"] == 10).mean()), 4),
            "worst",
            round(float((group["return_band"] == 1).mean()), 4),
            "median_ret",
            round(float(group["forward_return"].median()), 4),
        )
    print(
        "score min/median/max",
        round(float(baseline["score"].min()), 4),
        round(float(baseline["score"].median()), 4),
        round(float(baseline["score"].max()), 4),
    )
    pd.DataFrame(rows).to_csv(STUDY_DIR / "winner_score_check.csv", index=False)
    baseline.to_csv(STUDY_DIR / "winner_scored.csv", index=False)
    print(f"wrote {STUDY_DIR / 'winner_score_check.csv'}")


def walk_winner(spec: ModelSpec, data: pd.DataFrame, tag: str) -> pd.DataFrame:
    """Same walk-forward as the lag check, scored against the best-10% label."""
    from research.midlarge_return_rank import EXTRA_QUARTERS, MIN_NAMES, TEST_YEARS, assign_bands
    from research.landmine.tree_spec import fit_model, predict, quarter_index, quarter_label

    pairs = []
    for year in TEST_YEARS:
        start = quarter_index(f"{year}Q1")
        for quarter in range(1, 5):
            pairs.append((f"{year}Q{quarter}", start))
    start_2026 = quarter_index("2026Q1")
    for label in EXTRA_QUARTERS:
        pairs.append((label, start_2026))
    parts = []
    fitted: dict[int, tuple] = {}
    for label, train_end in pairs:
        quarter = quarter_index(label)
        test = data.loc[data["now_q"] == quarter]
        if len(test) < MIN_NAMES:
            print(f"{tag} {label}: skipped")
            continue
        if train_end not in fitted:
            train = data.loc[data["now_q"] < train_end]
            fitted[train_end] = fit_model(spec, train, TARGET, train_end)
            print(f"{tag} fit through {quarter_label(train_end - 1)}: {len(train)} rows")
        model, iso = fitted[train_end]
        scored = test[["ticker", "forward_return", TARGET]].copy()
        scored["quarter"] = label
        scored["score"] = predict(model, iso, spec, test)
        scored["return_band"] = assign_bands(scored["forward_return"]).to_numpy()
        scored["flagged"] = scored["score"].rank(method="average", pct=True) > 0.9
        parts.append(scored)
    return pd.concat(parts, ignore_index=True)


if __name__ == "__main__":
    main()
