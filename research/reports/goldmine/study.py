"""Goldmine study for NYSE and Nasdaq names worth at least $2 billion.

The label is finishing in the top 10% of that quarter's $2 billion universe.
The model is B4 retargeted to that label: the 39 B4 columns plus one-hot Yahoo
sector, a histogram gradient-boosting tree, and an isotonic map. A name is a
goldmine flag when its score is in the highest tenth of the quarter.

The test window is 2019 through 2025, plus 2026Q1 and 2026Q2. Each test year
is scored by a fit on earlier quarters in the same universe. A later report
fit uses every labeled quarter before the live score quarter.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

STUDY_DIR = Path(__file__).resolve().parent
REPO_ROOT = STUDY_DIR.parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from research.landmine_report_v3 import SECTORS, canon, load_sectors  # noqa: E402
from research.midlarge_return_rank import (  # noqa: E402
    CAP_FLOOR,
    EXTRA_QUARTERS,
    LISTINGS,
    MIN_NAMES,
    TEST_YEARS,
    TRAIN_START_YEAR,
    assign_bands,
    load_listings,
)
from signal4orge.data.frame import load_frame, split_correction_validated  # noqa: E402
from signal4orge.model.spec import (  # noqa: E402
    ModelSpec,
    feature_columns,
    fit_model,
    predict,
    quarter_index,
    quarter_label,
)
from signal4orge.serialization import save_object  # noqa: E402

TARGET = "y_goldmine"
MODEL_PATH = STUDY_DIR / "model.joblib"
SCORE_QUARTER = "2026Q4"


def test_quarters() -> list[tuple[str, int]]:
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


def midlarge_mask(rows: pd.DataFrame) -> pd.Series:
    """Fresh NYSE and Nasdaq names worth at least $2 billion."""
    if "market_cap" in rows.columns:
        cap = pd.to_numeric(rows["market_cap"], errors="coerce")
    else:
        cap = pd.Series(np.nan, index=rows.index, dtype=float)
    if "log_market_cap" in rows.columns:
        logged = pd.to_numeric(rows["log_market_cap"], errors="coerce")
        cap = cap.where(cap.notna() & (cap > 0), np.exp(logged))
    cap = cap.where(cap > 0)
    exchange = rows["exchange"] if "exchange" in rows.columns else pd.Series("", index=rows.index)
    fresh = rows["fresh_at_a"].fillna(False) if "fresh_at_a" in rows.columns else pd.Series(True, index=rows.index)
    year_ok = rows["now_year"] >= TRAIN_START_YEAR if "now_year" in rows.columns else pd.Series(True, index=rows.index)
    return fresh & exchange.isin(LISTINGS) & (cap >= CAP_FLOOR) & year_ok


def attach_listings(frame: pd.DataFrame, listings: pd.DataFrame) -> pd.DataFrame:
    rows = frame.copy()
    rows["ticker"] = rows["ticker"].map(canon)
    return rows.merge(listings, on="ticker", how="left")


def add_sector(
    universe: pd.DataFrame,
    sector_columns: list[str] | None = None,
    sectors: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """One-hot the current Yahoo sector. A missing label is Unknown.

    When `sector_columns` is given, the same dummy columns are kept, and a
    sector that was absent at fit time is left as all zeros.
    """
    labels = load_sectors(SECTORS) if sectors is None else sectors
    out = universe.copy()
    out["ticker"] = out["ticker"].map(canon)
    if labels.empty:
        out["sector"] = "Unknown"
    else:
        mapped = labels.copy()
        mapped["ticker"] = mapped["ticker"].map(canon)
        mapped = mapped.drop_duplicates("ticker")[["ticker", "sector"]]
        out = out.drop(columns=["sector"], errors="ignore").merge(mapped, on="ticker", how="left")
        out["sector"] = out["sector"].fillna("Unknown")
    dummies = pd.get_dummies(out["sector"], prefix="sector", dtype=float)
    if sector_columns is None:
        names = list(dummies.columns)
    else:
        names = list(sector_columns)
        for name in names:
            if name not in dummies.columns:
                dummies[name] = 0.0
        dummies = dummies.reindex(columns=names, fill_value=0.0)
    out = pd.concat([out, dummies], axis=1)
    return out, names


def add_goldmine_label(universe: pd.DataFrame) -> pd.DataFrame:
    """Top 10% of realized return inside each quarter of this $2 billion universe."""
    out = universe.copy()
    known = out["forward_return"].notna()
    pct = out.loc[known].groupby("now_q")["forward_return"].rank(pct=True, method="average")
    out[TARGET] = pd.NA
    out.loc[known, TARGET] = (pct >= 0.90).astype(float)
    counts = out.loc[known].groupby("now_q")["forward_return"].transform("size")
    too_small = known.copy()
    too_small.loc[known] = counts < MIN_NAMES
    out.loc[too_small, TARGET] = pd.NA
    return out


def labeled_universe(frame: pd.DataFrame | None = None, listings: pd.DataFrame | None = None) -> pd.DataFrame:
    """Mid-large rows that have a realized return, with the goldmine label."""
    rows = load_frame() if frame is None else frame
    listed = attach_listings(rows, load_listings() if listings is None else listings)
    kept = listed.loc[
        midlarge_mask(listed) & listed["forward_return"].notna() & listed["r_clipped"].notna()
    ].copy()
    return add_goldmine_label(kept)


def goldmine_spec(features: tuple[str, ...], sector_names: list[str]) -> ModelSpec:
    return ModelSpec(name="goldmine", features=tuple(features) + tuple(sector_names))


def prepare_training_frame() -> tuple[pd.DataFrame, ModelSpec, list[str], tuple[str, ...]]:
    """Labeled mid-large universe, sector dummies, and the goldmine spec."""
    features = feature_columns(split_correction_validated())
    universe = labeled_universe()
    universe = universe.loc[universe[TARGET].notna()].copy()
    universe[TARGET] = universe[TARGET].astype(float)
    with_sector, sector_names = add_sector(universe)
    spec = goldmine_spec(features, sector_names)
    return with_sector, spec, sector_names, features


def score_study(universe: pd.DataFrame, spec: ModelSpec) -> pd.DataFrame:
    """Walk-forward scores and the goldmine flag for each test quarter."""
    parts: list[pd.DataFrame] = []
    fitted: dict[int, tuple] = {}
    for label, train_end in test_quarters():
        quarter = quarter_index(label)
        test = universe.loc[universe["now_q"] == quarter]
        if len(test) < MIN_NAMES:
            print(f"{label}: skipped, {len(test)} names")
            continue
        if train_end not in fitted:
            train = universe.loc[universe["now_q"] < train_end]
            if train.empty:
                raise SystemExit(f"No training rows before {label}.")
            fitted[train_end] = fit_model(spec, train, TARGET, train_end)
            print(f"fit through {quarter_label(train_end - 1)}: {len(train)} rows")
        model, iso = fitted[train_end]
        scored = test[["ticker", "forward_return", TARGET, "sector"]].copy()
        scored["quarter"] = label
        scored["score"] = predict(model, iso, spec, test)
        scored["score_band"] = assign_bands(scored["score"]).to_numpy()
        scored["return_band"] = assign_bands(scored["forward_return"]).to_numpy()
        scored["goldmine"] = scored["score"].rank(method="average", pct=True) > 0.9
        parts.append(scored)
        print(f"{label}: {len(test)} names, goldmine flags {int(scored['goldmine'].sum())}")
    if not parts:
        raise SystemExit("No test quarter had enough names.")
    return pd.concat(parts, ignore_index=True)


def quarter_rates(scored: pd.DataFrame) -> pd.DataFrame:
    """One row per quarter: AUC, flag hit rate, and where the goldmine labels landed."""
    rows = []
    for quarter, group in scored.groupby("quarter", sort=True):
        flagged = group.loc[group["goldmine"]]
        other = group.loc[~group["goldmine"]]
        labels = group.loc[group[TARGET] == 1]
        auc = float("nan")
        if group[TARGET].nunique() == 2:
            auc = float(roc_auc_score(group[TARGET].astype(int), group["score"]))
        rows.append(
            {
                "quarter": quarter,
                "n": int(len(group)),
                "goldmine_n": int(len(flagged)),
                "label_n": int(len(labels)),
                "auc": auc,
                "flag_hit": float(flagged[TARGET].mean()) if len(flagged) else float("nan"),
                "other_hit": float(other[TARGET].mean()) if len(other) else float("nan"),
                "flag_best": float((flagged["return_band"] == 10).mean()) if len(flagged) else float("nan"),
                "flag_worst": float((flagged["return_band"] == 1).mean()) if len(flagged) else float("nan"),
                "flag_median": float(flagged["forward_return"].median()) if len(flagged) else float("nan"),
                "other_median": float(other["forward_return"].median()) if len(other) else float("nan"),
                "label_in_flag": float(labels["goldmine"].mean()) if len(labels) else float("nan"),
                "spearman_return": float(spearmanr(group["score"], group["forward_return"]).statistic),
            }
        )
    return pd.DataFrame(rows)


def band_rates(scored: pd.DataFrame) -> pd.DataFrame:
    """Hit rate and label placement in each score band. Band 10 is the highest score."""
    labels_n = int((scored[TARGET] == 1).sum())
    rows = []
    for band, group in scored.groupby("score_band", sort=True):
        label_n = int((group[TARGET] == 1).sum())
        rows.append(
            {
                "score_band": int(band),
                "n": int(len(group)),
                "goldmine_n": int(group["goldmine"].sum()),
                "label_n": label_n,
                "hit_rate": float(group[TARGET].mean()),
                "label_share": float(label_n / labels_n) if labels_n else float("nan"),
                "median_return": float(group["forward_return"].median()),
                "median_score": float(group["score"].median()),
                "best_tenth": float((group["return_band"] == 10).mean()),
                "worst_tenth": float((group["return_band"] == 1).mean()),
            }
        )
    return pd.DataFrame(rows)


def calibration_table(scored: pd.DataFrame, bins: int = 10) -> pd.DataFrame:
    """Mean predicted score and observed goldmine rate in score tenths."""
    work = scored.copy()
    work["score_bin"] = pd.qcut(work["score"].rank(method="first"), bins, labels=list(range(1, bins + 1))).astype(int)
    rows = []
    for bucket, group in work.groupby("score_bin", sort=True):
        rows.append(
            {
                "score_bin": int(bucket),
                "n": int(len(group)),
                "mean_score": float(group["score"].mean()),
                "observed_rate": float(group[TARGET].mean()),
            }
        )
    return pd.DataFrame(rows)


def summarize(scored: pd.DataFrame, quarters: pd.DataFrame) -> pd.DataFrame:
    flagged = scored.loc[scored["goldmine"]]
    other = scored.loc[~scored["goldmine"]]
    labels = scored.loc[scored[TARGET] == 1]
    return pd.DataFrame(
        [
            {
                "n": int(len(scored)),
                "quarters": int(scored["quarter"].nunique()),
                "goldmine_n": int(len(flagged)),
                "label_n": int(len(labels)),
                "mean_quarter_auc": float(quarters["auc"].mean()),
                "flag_hit": float(flagged[TARGET].mean()),
                "other_hit": float(other[TARGET].mean()),
                "flag_best": float((flagged["return_band"] == 10).mean()),
                "flag_worst": float((flagged["return_band"] == 1).mean()),
                "flag_median": float(flagged["forward_return"].median()),
                "other_median": float(other["forward_return"].median()),
                "label_in_flag": float(labels["goldmine"].mean()),
                "label_in_bands_8_10": float(labels["score_band"].isin([8, 9, 10]).mean()),
                "spearman_return": float(quarters["spearman_return"].mean()),
                "base_rate": float(scored[TARGET].mean()),
            }
        ]
    )


def _pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def render_note(
    scored: pd.DataFrame,
    quarters: pd.DataFrame,
    bands: pd.DataFrame,
    summary: pd.DataFrame,
    sector_names: list[str],
) -> str:
    row = summary.iloc[0]
    top = bands.set_index("score_band").loc[10]
    bottom = bands.set_index("score_band").loc[1]
    lines = [
        "# Goldmine study",
        "",
        "This study keeps NYSE and Nasdaq names with a market cap of at least $2 billion at TimePoint A. A name is a goldmine label when its return from TimePoint A to quarter-end is in the top 10% of that quarter's $2 billion universe. The score is a B4 tree plus an isotonic map, fit to that label. The inputs are the 39 B4 columns and one-hot Yahoo sector. Sector comes from today's cache, not from the historical TimePoint A.",
        "",
        f"The model reads {39 + len(sector_names)} columns: 39 B4 features and {len(sector_names)} sector dummies. A name is flagged when its score is in the highest tenth of that quarter's mid-large scores. Rank 1 and score band 10 are the highest scores.",
        "",
        "The test window is 2019 through 2025, plus 2026Q1 and 2026Q2. Each test year is scored by a fit on earlier quarters in the same universe. The earlier winner-label check that reached AUC 0.751 used a different cut: top 10% of the full eligible quarter, including smaller stocks. This note recomputes AUC on the within-universe goldmine label.",
        "",
        f"The scored set is {int(row.n)} names across {int(row.quarters)} quarters. {int(row.goldmine_n)} of those names are goldmine flags. {int(row.label_n)} finished as goldmine labels. The within-universe base rate is {_pct(float(row.base_rate))}.",
        "",
        "## Predictive capability",
        "",
        f"Mean quarter AUC is {float(row.mean_quarter_auc):.3f}. {_pct(float(row.flag_hit))} of flagged names finished in the goldmine tenth, against {_pct(float(row.other_hit))} of the other names. The flag captured {_pct(float(row.label_in_flag))} of the goldmine labels. {_pct(float(row.label_in_bands_8_10))} of the labels landed in score bands 8 through 10.",
        "",
        f"The flagged median return is {_pct(float(row.flag_median))}, against {_pct(float(row.other_median))} for the other names. Across quarters, the average Spearman correlation between the score and the signed return is {float(row.spearman_return):.3f}. {_pct(float(row.flag_best))} of flagged names finished in the best return tenth, and {_pct(float(row.flag_worst))} finished in the worst return tenth.",
        "",
        "## Score bands",
        "",
        "Band 10 is the highest score. Band 1 is the lowest. Hit rate is the share of names in that band that finished as goldmine labels. Label share is the share of all goldmine labels that landed in that band.",
        "",
        "| Score band | Names | Goldmine flags | Goldmine labels | Hit rate | Label share | Median return | Best return tenth | Worst return tenth |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for band in bands.itertuples(index=False):
        lines.append(
            f"| {int(band.score_band)} | {int(band.n)} | {int(band.goldmine_n)} | {int(band.label_n)} | {_pct(band.hit_rate)} | {_pct(band.label_share)} | {_pct(band.median_return)} | {_pct(band.best_tenth)} | {_pct(band.worst_tenth)} |"
        )
    lines.extend(
        [
            "",
            f"Band 10's hit rate is {_pct(float(top['hit_rate']))}. Band 1's is {_pct(float(bottom['hit_rate']))}.",
            "",
            "## Reading",
            "",
            "The score ranks the chance of a top-10% quarter inside the $2 billion universe. A high score is a stronger goldmine candidate. The flag is a screen, not a guarantee: most flagged names still miss the top tenth, and many goldmine labels land outside the flag.",
            "",
            "Quarter rates are in `quarters.csv`. Score-band rates are in `bands.csv`. Walk-forward scores are in `scored.csv`. The live report model is `model.joblib`.",
            "",
        ]
    )
    return "\n".join(lines)


def fit_before(universe: pd.DataFrame, spec: ModelSpec, sector_names: list[str], score_quarter: str) -> dict:
    """Fit on labeled quarters that finished before `score_quarter`."""
    start = quarter_index(score_quarter)
    train = universe.loc[universe["now_q"] < start]
    if train.empty:
        raise SystemExit(f"No labeled rows before {score_quarter}.")
    model, iso = fit_model(spec, train, TARGET, start)
    return {
        "model": model,
        "iso": iso,
        "features": spec.features,
        "sector_columns": sector_names,
        "target": TARGET,
        "train_through": quarter_label(int(train["now_q"].max())),
        "train_rows": int(len(train)),
        "score_quarter": score_quarter,
    }


def fit_report_model(universe: pd.DataFrame, spec: ModelSpec, sector_names: list[str]) -> dict:
    """One fit on labeled quarters before the live score quarter."""
    artifact = fit_before(universe, spec, sector_names, SCORE_QUARTER)
    save_object(MODEL_PATH, artifact)
    print(f"report fit through {artifact['train_through']}: {artifact['train_rows']} rows")
    return artifact


def score_rows(rows: pd.DataFrame, artifact: dict) -> pd.DataFrame:
    """Score rows with a saved goldmine artifact. Missing sector dummies are filled with zero."""
    if rows.empty:
        return rows
    sector_columns = list(artifact["sector_columns"])
    prepared, _ = add_sector(rows, sector_columns)
    spec = ModelSpec(name="goldmine", features=tuple(artifact["features"]))
    scored = prepared.copy()
    scored["score"] = predict(artifact["model"], artifact["iso"], spec, prepared)
    return scored


def main() -> None:
    universe, spec, sector_names, _features = prepare_training_frame()
    print(f"labeled universe {len(universe)} rows, {len(spec.features)} features")
    scored = score_study(universe, spec)
    quarters = quarter_rates(scored)
    bands = band_rates(scored)
    calibration = calibration_table(scored)
    summary = summarize(scored, quarters)
    STUDY_DIR.mkdir(parents=True, exist_ok=True)
    scored.to_csv(STUDY_DIR / "scored.csv", index=False)
    quarters.to_csv(STUDY_DIR / "quarters.csv", index=False)
    bands.to_csv(STUDY_DIR / "bands.csv", index=False)
    calibration.to_csv(STUDY_DIR / "calibration.csv", index=False)
    summary.to_csv(STUDY_DIR / "summary.csv", index=False)
    (STUDY_DIR / "note.md").write_text(render_note(scored, quarters, bands, summary, sector_names), encoding="utf-8")
    fit_report_model(universe, spec, sector_names)
    print(f"wrote {STUDY_DIR}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
