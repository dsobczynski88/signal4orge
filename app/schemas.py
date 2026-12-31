from dataclasses import dataclass


@dataclass
class Score:
    """One company's served goldmine score for a quarter."""

    ticker: str
    quarter: str
    timepoint_a: str | None
    score: float
    rank: int
    goldmine_flag: bool
    score_band: int | None
    model_version: str
    as_of: str
    pending: bool


@dataclass
class TickerScore:
    """The served goldmine score for one ticker. The fields match ``Score``."""

    ticker: str
    quarter: str
    timepoint_a: str | None
    score: float
    rank: int
    goldmine_flag: bool
    score_band: int | None
    model_version: str
    as_of: str
    pending: bool


@dataclass
class AnalyzeNote:
    """One saved Analyze note for a ticker and quarter."""

    ticker: str
    quarter: str
    conclusion: str
    sources: list[dict[str, str]]
    analyzed_at: str
    score: float | None
    goldmine_flag: bool | None


@dataclass
class MonitorSummary:
    """The model version, the pending count, and the running confusion totals.

    The four counts include only rows whose return has arrived. They stay at zero
    until the first quarter matures.
    """

    model_version: str
    pending_count: int
    flagged_and_weak: int
    flagged_and_not_weak: int
    unflagged_and_weak: int
    unflagged_and_not_weak: int
