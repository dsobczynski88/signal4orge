"""One row per company and quarter, read from the files the landmine study already built."""

import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from signal4orge.exceptions import Signal4orgeError
from signal4orge.extract.feature_panel import nowcast_feature_panel_name
from signal4orge.extract.features.timepoint import QuarterRef, next_quarter
from signal4orge.model.spec import PANEL_FEATURES

REPO_ROOT = Path(__file__).resolve().parents[3]
DERIVED_DIR = REPO_ROOT / "data" / "derived"

STALE_DAYS = 7
RETURN_CLIP = (-1.0, 5.0)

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


def _require_files(directory: Path, names: tuple[str, ...]) -> None:
    missing = [name for name in names if not (directory / name).is_file()]
    if not missing:
        return
    commands = ", ".join(f"`{command}`" for command in _BUILD_COMMANDS)
    raise Signal4orgeError(
        f"Missing {', '.join(missing)} under {directory}. Build the derived files from the CSVs with {commands}."
    )
