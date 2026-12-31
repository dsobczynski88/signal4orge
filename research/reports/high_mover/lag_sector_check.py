"""Compare the mid-large high-mover fit with lagged features and sector.

The baseline uses the current quarter's 39 B4 features. The variants add the
same features from the prior four quarters, the Yahoo sector, or both. Sector
comes from today's cache, not from the historical TimePoint A.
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

from research.landmine_report_v3 import SECTORS, canon, load_sectors  # noqa: E402
from research.midlarge_return_rank import (  # noqa: E402
    EXTRA_QUARTERS,
    MIN_NAMES,
    TEST_YEARS,
    assign_bands,
    load_listings,
    study_universe,
)
from signal4orge.data.frame import load_frame, split_correction_validated  # noqa: E402
from research.landmine.tree_spec import (  # noqa: E402
    TARGET,
    ModelSpec,
    b4_spec,
    feature_columns,
    fit_model,
    predict,
    quarter_index,
    quarter_label,
)

LAGS = 4
LARGE = 0.20


def _pairs() -> list[tuple[str, int]]:
    pairs = []
    for year in TEST_YEARS:
        start = quarter_index(f"{year}Q1")
        for quarter in range(1, 5):
            pairs.append((f"{year}Q{quarter}", start))
    start_2026 = quarter_index("2026Q1")
    for label in EXTRA_QUARTERS:
        pairs.append((label, start_2026))
    return pairs


def add_lags(universe: pd.DataFrame, frame: pd.DataFrame, features: tuple[str, ...]) -> tuple[pd.DataFrame, list[str]]:
    """Attach the same features from the prior four company quarters."""
    hist = frame[["cik", "now_q", *features]].copy()
    wide = universe.copy()
    lag_names: list[str] = []
    for lag in range(1, LAGS + 1):
        piece = hist.copy()
        piece["now_q"] = piece["now_q"] + lag
        rename = {name: f"{name}_lag{lag}" for name in features}
        wide = wide.merge(piece.rename(columns=rename), on=["cik", "now_q"], how="left")
        lag_names.extend(rename.values())
    return wide, lag_names


def add_sector(universe: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """One-hot the current Yahoo sector. A missing label is Unknown."""
    sectors = load_sectors(SECTORS)
    out = universe.copy()
    out["ticker"] = out["ticker"].map(canon)
    if sectors.empty:
        out["sector"] = "Unknown"
    else:
        out = out.merge(sectors, on="ticker", how="left")
        out["sector"] = out["sector"].fillna("Unknown")
    dummies = pd.get_dummies(out["sector"], prefix="sector", dtype=float)
    out = pd.concat([out, dummies], axis=1)
    return out, list(dummies.columns)


def walk(spec: ModelSpec, data: pd.DataFrame, tag: str) -> pd.DataFrame:
    parts = []
    fitted: dict[int, tuple] = {}
    for label, train_end in _pairs():
        quarter = quarter_index(label)
        test = data.loc[data["now_q"] == quarter]
        if len(test) < MIN_NAMES:
            print(f"{tag} {label}: skipped, {len(test)} names")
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
        scored["abs_return"] = scored["forward_return"].abs()
        parts.append(scored)
    return pd.concat(parts, ignore_index=True)


def summarize(name: str, scored: pd.DataFrame) -> dict:
    flag = scored.loc[scored["flagged"]]
    other = scored.loc[~scored["flagged"]]
    aucs = []
    worst_beats = 0
    large_beats = 0
    sp_abs = []
    sp_ret = []
    for _, group in scored.groupby("quarter"):
        flagged = group.loc[group["flagged"]]
        rest = group.loc[~group["flagged"]]
        if group[TARGET].nunique() == 2:
            aucs.append(float(roc_auc_score(group[TARGET].astype(int), group["score"])))
        worst_beats += int((flagged["return_band"] == 1).mean() > (rest["return_band"] == 1).mean())
        large_beats += int((flagged["abs_return"] >= LARGE).mean() > (rest["abs_return"] >= LARGE).mean())
        sp_abs.append(float(spearmanr(group["score"], group["abs_return"]).statistic))
        sp_ret.append(float(spearmanr(group["score"], group["forward_return"]).statistic))
    row = {
        "model": name,
        "n": int(len(scored)),
        "flagged_n": int(scored["flagged"].sum()),
        "auc": sum(aucs) / len(aucs),
        "flag_worst": float((flag["return_band"] == 1).mean()),
        "flag_best": float((flag["return_band"] == 10).mean()),
        "flag_either": float(flag["return_band"].isin([1, 10]).mean()),
        "flag_large": float((flag["abs_return"] >= LARGE).mean()),
        "flag_median": float(flag["forward_return"].median()),
        "other_worst": float((other["return_band"] == 1).mean()),
        "other_large": float((other["abs_return"] >= LARGE).mean()),
        "spearman_abs": sum(sp_abs) / len(sp_abs),
        "spearman_return": sum(sp_ret) / len(sp_ret),
        "worst_quarters": worst_beats,
        "large_quarters": large_beats,
        "quarters": scored["quarter"].nunique(),
    }
    print(name)
    for key, value in row.items():
        if key == "model":
            continue
        print(f"  {key}: {value if isinstance(value, int) else round(float(value), 4)}")
    return row


def main() -> None:
    frame = load_frame()
    features = feature_columns(split_correction_validated())
    universe = study_universe(frame, load_listings())
    universe = universe.loc[universe[TARGET].notna()].copy()
    lagged, lag_names = add_lags(universe, frame, features)
    with_sector, sector_names = add_sector(universe)
    lagged_sector, _ = add_sector(lagged)
    print(
        "lag1 coverage",
        round(float(lagged[f"{features[0]}_lag1"].notna().mean()), 3),
        "lag4 coverage",
        round(float(lagged[f"{features[0]}_lag4"].notna().mean()), 3),
        "sector known",
        round(float((with_sector["sector"] != "Unknown").mean()), 3),
    )
    base = b4_spec(split_correction_validated())
    specs = {
        "current quarter": (base, universe),
        "current quarter + sector": (
            ModelSpec(name="B4sector", features=tuple(features) + tuple(sector_names)),
            with_sector,
        ),
        "past 4 quarters": (
            ModelSpec(name="B4lag4", features=tuple(features) + tuple(lag_names)),
            lagged,
        ),
        "past 4 quarters + sector": (
            ModelSpec(name="B4lag4sector", features=tuple(features) + tuple(lag_names) + tuple(sector_names)),
            lagged_sector,
        ),
    }
    rows = []
    for name, (spec, data) in specs.items():
        print(f"RUN {name} features {len(spec.features)}")
        rows.append(summarize(name, walk(spec, data, name)))
    pd.DataFrame(rows).to_csv(STUDY_DIR / "lag_sector_check.csv", index=False)
    print(f"wrote {STUDY_DIR / 'lag_sector_check.csv'}")


if __name__ == "__main__":
    main()
