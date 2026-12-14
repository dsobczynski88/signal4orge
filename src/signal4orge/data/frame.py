"""One row per company and quarter, read from the files the landmine study already built."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from signal4orge.exceptions import Signal4orgeError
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


def _require_files(directory: Path, names: tuple[str, ...]) -> None:
    missing = [name for name in names if not (directory / name).is_file()]
    if not missing:
        return
    commands = ", ".join(f"`{command}`" for command in _BUILD_COMMANDS)
    raise Signal4orgeError(
        f"Missing {', '.join(missing)} under {directory}. Build the derived files from the CSVs with {commands}."
    )
