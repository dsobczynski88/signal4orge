"""Score fresh Q4 2026 names with the saved champion and write a ranking CSV.

The champion is not refit. A row is scored only when its price date is within
seven days of TimePoint A, the same fresh-name rule as the Q3 ranking.
In the current derived files that set is the names whose TimePoint A is
2026-10-01. Later filers are not in the file yet, and the quarter's labels
are unfinished, so this is a partial ranking.

Run from the repo root: ``uv run python -m research.score_2026q4``
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from signal4orge.data.frame import load_frame
from signal4orge.exceptions import Signal4orgeError
from research.landmine.tree_spec import ModelSpec, flag_riskiest_fifth, predict, quarter_index
from signal4orge.serialization import load_object

REPO = Path(__file__).resolve().parents[1]
CHAMPION = REPO / "models" / "champion" / "model.joblib"
OUT = REPO / "research" / "2026Q4.csv"
QUARTER = "2026Q4"


def score_quarter() -> pd.DataFrame:
    """Rank fresh Q4 2026 names. Rank 1 is the highest score."""
    if not CHAMPION.is_file():
        raise Signal4orgeError(f"No champion at {CHAMPION}. Run `uv run signal4orge train` before scoring.")
    artifact = load_object(CHAMPION)
    missing = [key for key in ("model", "iso", "features", "record") if key not in artifact]
    if missing:
        raise Signal4orgeError(f"Champion at {CHAMPION} is missing {', '.join(missing)}.")
    spec = ModelSpec(name="B4", features=tuple(artifact["features"]))
    frame = load_frame()
    rows = frame.loc[(frame["now_q"] == quarter_index(QUARTER)) & frame["fresh_at_a"].fillna(False)].copy()
    if rows.empty:
        raise Signal4orgeError(f"No fresh rows are available to score for {QUARTER}.")
    rows["ticker"] = rows["ticker"].where(rows["ticker"].notna(), rows["cik"]).astype(str)
    rows["score"] = predict(artifact["model"], artifact["iso"], spec, rows)
    rows["weak_flag"] = flag_riskiest_fifth(rows["score"]).to_numpy()
    rows = rows.sort_values(["score", "ticker"], ascending=[False, True], kind="mergesort")
    ranking = pd.DataFrame(
        {
            "rank": range(1, len(rows) + 1),
            "ticker": rows["ticker"].to_numpy(),
            "score": rows["score"].to_numpy(dtype=float),
            "weak_flag": rows["weak_flag"].to_numpy(dtype=bool),
        }
    )
    return ranking


def main() -> None:
    ranking = score_quarter()
    OUT.write_text(ranking.to_csv(index=False), encoding="utf-8")
    flagged = int(ranking["weak_flag"].sum())
    print(f"wrote {OUT}")
    print(f"{len(ranking)} fresh {QUARTER} names, {flagged} flagged")
    print(ranking.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
