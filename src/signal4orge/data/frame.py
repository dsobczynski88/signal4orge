"""One row per company and quarter, plus the goldmine training table built from that panel.

``load_frame()`` reads the derived study files. ``prepare_training_frame()`` then
keeps the labeled $2 billion universe, adds the goldmine label and sector
dummies, and returns the model spec used to fit that table.
"""

import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from signal4orge.exceptions import Signal4orgeError
from signal4orge.extract.feature_panel import nowcast_feature_panel_name
from signal4orge.extract.features.timepoint import QuarterRef, next_quarter
from signal4orge.model.spec import PANEL_FEATURES, ModelSpec, feature_columns

REPO_ROOT = Path(__file__).resolve().parents[3]
DERIVED_DIR = REPO_ROOT / "data" / "derived"

STALE_DAYS = 7
RETURN_CLIP = (-1.0, 5.0)
TARGET = "y_goldmine"

_BUILD_COMMANDS = (
    "uv run python -m research.landmine.prepare",
    "uv run python -m research.landmine.labels",
    "uv run python -m research.landmine.size_features",
)
_REQUIRED_FILES = (
    "panel.parquet",
    "labels.parquet",
    "size_features.parquet",
    "size_validation.json",
)


def derived_dir(path: Path | None = None) -> Path:
    """Directory of study outputs. Defaults to ``data/derived`` in this repo."""
    return DERIVED_DIR if path is None else path


def split_correction_validated(path: Path | None = None) -> bool:
    """Whether ``size_validation.json`` says the split correction is safe to use."""
    validation = derived_dir(path) / "size_validation.json"
    _require_files(validation.parent, ("size_validation.json",))
    payload = json.loads(validation.read_text(encoding="utf-8"))
    if "split_correction_validated" not in payload:
        raise Signal4orgeError(
            f"{validation} has no split_correction_validated flag. Rebuild it with "
            f"`{_BUILD_COMMANDS[2]}`."
        )
    return bool(payload["split_correction_validated"])


def load_frame(path: Path | None = None) -> pd.DataFrame:
    """Every panel row with its label, panel features, and size features.

    When the split correction validated, ``book_to_market`` and ``earnings_yield``
    are replaced by the corrected values. The panel originals are kept with a
    ``_panel`` suffix. ``fresh_at_a`` is true when the price date is within 7 days
    of TimePoint A.
    """
    directory = derived_dir(path)
    _require_files(directory, _REQUIRED_FILES)
    labels = pd.read_parquet(directory / "labels.parquet")
    panel = pd.read_parquet(
        directory / "panel.parquet", columns=["cik", "now_q", "filing_form", *PANEL_FEATURES]
    )
    size = pd.read_parquet(directory / "size_features.parquet")
    frame = labels.merge(panel, on=["cik", "now_q"], how="left").merge(size, on=["cik", "now_q"], how="left")
    if split_correction_validated(directory):
        for column in ("book_to_market", "earnings_yield"):
            fixed = f"{column}_fixed"
            if fixed not in frame.columns:
                raise Signal4orgeError(
                    f"size_features.parquet has no {fixed} column. Rebuild it with `{_BUILD_COMMANDS[2]}`."
                )
            frame[f"{column}_panel"] = frame[column]
            frame[column] = frame[fixed]
    frame["timepoint_a"] = pd.to_datetime(frame["timepoint_a"])
    frame["date_a"] = pd.to_datetime(frame["date_a"])
    frame["fresh_at_a"] = (frame["timepoint_a"] - frame["date_a"]) <= pd.Timedelta(days=STALE_DAYS)
    frame["era"] = np.where(frame["now_year"] <= 2018, "2010-2018", "2019+")
    frame["vix_regime"] = pd.cut(
        frame["vix_level"], bins=[0, 15, 25, np.inf], labels=["VIX<15", "VIX 15-25", "VIX>25"], right=False
    ).astype(str)
    frame["r_clipped"] = frame["forward_return"].clip(*RETURN_CLIP)
    return frame


def load_live_features(
    post_quarter: str,
    *,
    as_of: date | None = None,
    raw_root: Path | None = None,
) -> pd.DataFrame:
    """Fresh $2 billion nowcast rows whose TimePoint A is on or before ``as_of``.

    Reads ``data/raw/<post>/quarterly_feature_panel_*.parquet``. A missing file
    returns an empty frame. ``load_frame()`` is unchanged and still reads derived.
    """
    from research.midlarge_return_rank import CAP_FLOOR

    token = post_quarter.strip().upper()
    year = int(token[:4])
    quarter = int(token[-1])
    post = QuarterRef(quarter=quarter, year=year)
    root = REPO_ROOT / "data" / "raw" if raw_root is None else raw_root
    folder = root / token
    now = next_quarter(post.quarter, post.year)
    path = folder / nowcast_feature_panel_name(now.year * 4 + (now.quarter - 1))
    if not path.is_file():
        return pd.DataFrame()
    frame = pd.read_parquet(path)
    if frame.empty:
        return frame
    today = date.today() if as_of is None else as_of
    frame["timepoint_a"] = pd.to_datetime(frame["timepoint_a"])
    cap = pd.Series(np.nan, index=frame.index, dtype=float)
    if "market_cap" in frame.columns:
        cap = pd.to_numeric(frame["market_cap"], errors="coerce")
    if "log_market_cap" in frame.columns:
        logged = pd.to_numeric(frame["log_market_cap"], errors="coerce")
        cap = cap.where(cap.notna() & (cap > 0), np.exp(logged))
    keep = (
        frame["fresh_at_a"].fillna(False)
        & (frame["timepoint_a"] <= pd.Timestamp(today))
        & (cap >= CAP_FLOOR)
    )
    return frame.loc[keep].copy()


def midlarge_mask(rows: pd.DataFrame) -> pd.Series:
    """Fresh NYSE and Nasdaq names worth at least $2 billion."""
    from research.midlarge_return_rank import CAP_FLOOR, LISTINGS, TRAIN_START_YEAR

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
    """Join the current SEC exchange onto each ticker."""
    from research.landmine_report_v3 import canon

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
    from research.landmine_report_v3 import SECTORS, canon, load_sectors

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
    from research.midlarge_return_rank import MIN_NAMES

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
    from research.midlarge_return_rank import load_listings

    rows = load_frame() if frame is None else frame
    listed = attach_listings(rows, load_listings() if listings is None else listings)
    kept = listed.loc[
        midlarge_mask(listed) & listed["forward_return"].notna() & listed["r_clipped"].notna()
    ].copy()
    return add_goldmine_label(kept)


def goldmine_spec(features: tuple[str, ...], sector_names: list[str]) -> ModelSpec:
    """Goldmine model: B4 features plus the one-hot sector columns."""
    return ModelSpec(name="goldmine", features=tuple(features) + tuple(sector_names))


def prepare_training_frame() -> tuple[pd.DataFrame, ModelSpec, list[str], tuple[str, ...]]:
    """Labeled mid-large training table, goldmine spec, sector dummies, and B4 features.

    Goldmine training, the walk-forward study, and any later fit that must see
    the same rows and columns call this. ``load_frame()`` returns the full
    derived panel. Goldmine training uses a narrower table: fresh NYSE and
    Nasdaq names worth at least $2 billion, with a realized return, a
    within-universe top-10% label, and one-hot Yahoo sector on top of the B4
    features.

    Returns the labeled rows, the goldmine ``ModelSpec``, the sector dummy
    names, and the B4 feature names.
    """
    features = feature_columns(split_correction_validated())
    universe = labeled_universe()
    universe = universe.loc[universe[TARGET].notna()].copy()
    universe[TARGET] = universe[TARGET].astype(float)
    with_sector, sector_names = add_sector(universe)
    spec = goldmine_spec(features, sector_names)
    return with_sector, spec, sector_names, features


def _require_files(directory: Path, names: tuple[str, ...]) -> None:
    missing = [name for name in names if not (directory / name).is_file()]
    if not missing:
        return
    commands = ", ".join(f"`{command}`" for command in _BUILD_COMMANDS)
    raise Signal4orgeError(
        f"Missing {', '.join(missing)} under {directory}. Build the derived files from the CSVs with {commands}."
    )
