"""Calendar-quarter TimePoint A from companyfacts (periodic forms only)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

PERIODIC_FORM_PRIORITY: tuple[str, ...] = ("10-Q", "10-K", "20-F", "40-F")


@dataclass(frozen=True)
class FactRecord:
    """One typed fundamentals fact used to date A and compute as-of values."""

    concept: str
    filed: date
    period_end: date | None = None
    period_start: date | None = None
    value: float | None = None
    unit: str | None = None
    form: str | None = None


@dataclass(frozen=True)
class QuarterRef:
    """Calendar quarter (not fiscal)."""

    quarter: int
    year: int


@dataclass(frozen=True)
class FilingHit:
    """The periodic form and filed date that dated TimePoint A."""

    form: str
    filed: date


@dataclass(frozen=True)
class TimePointResult:
    """TimePoint A plus the filing that dated it."""

    timepoint_a: date
    filing: FilingHit


def normalize_form(form: str | None) -> str:
    """Strip amendment suffix: ``10-Q/A`` → ``10-Q``."""
    if not form:
        return ""
    text = str(form).strip().upper()
    if "/" in text:
        text = text.split("/", 1)[0]
    return text


def calendar_quarter_start(quarter: int, year: int) -> date:
    """First calendar day of a calendar quarter."""
    start_months = {1: 1, 2: 4, 3: 7, 4: 10}
    if quarter not in start_months:
        raise ValueError(f"quarter must be 1..4, got {quarter}")
    return date(year, start_months[quarter], 1)


def quarter_period_end(quarter: int, year: int) -> date:
    """Last calendar day of a calendar quarter."""
    ends = {1: (3, 31), 2: (6, 30), 3: (9, 30), 4: (12, 31)}
    if quarter not in ends:
        raise ValueError(f"quarter must be 1..4, got {quarter}")
    month, day = ends[quarter]
    return date(year, month, day)


def calendar_quarter_bounds(quarter: int, year: int) -> tuple[date, date]:
    """Inclusive calendar quarter date range."""
    return calendar_quarter_start(quarter, year), quarter_period_end(quarter, year)


def next_quarter(quarter: int, year: int) -> QuarterRef:
    """Calendar quarter immediately after ``(quarter, year)``."""
    if quarter == 4:
        return QuarterRef(quarter=1, year=year + 1)
    return QuarterRef(quarter=quarter + 1, year=year)


def prev_quarter(quarter: int, year: int) -> QuarterRef:
    """Calendar quarter immediately before ``(quarter, year)``."""
    if quarter == 1:
        return QuarterRef(quarter=4, year=year - 1)
    return QuarterRef(quarter=quarter - 1, year=year)


def _periodic_hit_for_period_end(
    records: Sequence[FactRecord], period_end: date
) -> FilingHit | None:
    """Earliest periodic filing for ``period_end``.

    A later 10-Q that only repeats the period as a comparative must not beat
    the 10-K or 10-Q that first disclosed it. Same-day ties follow
    ``PERIODIC_FORM_PRIORITY``.
    """
    rank = {form: index for index, form in enumerate(PERIODIC_FORM_PRIORITY)}
    hits: list[tuple[date, int, str]] = []
    for record in records:
        if record.period_end != period_end:
            continue
        form = normalize_form(record.form)
        priority = rank.get(form)
        if priority is None:
            continue
        hits.append((record.filed, priority, form))
    if not hits:
        return None
    filed, _priority, form = min(hits)
    return FilingHit(form=form, filed=filed)


def resolve_fiscal_period_end(
    records: Sequence[FactRecord], quarter: QuarterRef
) -> date | None:
    """Fiscal ``period_end`` in the calendar quarter that was disclosed first.

    Among period ends that have a 10-Q/10-K/20-F/40-F, pick the earliest
    periodic ``filed`` date. Ties go to the richer tag set, then the later
    ``period_end``. An 8-K end date does not hide an earlier periodic filing.
    """
    start, end = calendar_quarter_bounds(quarter.quarter, quarter.year)
    by_end: dict[date, list[FactRecord]] = {}
    for record in records:
        if record.period_end is None or not (start <= record.period_end <= end):
            continue
        if normalize_form(record.form) not in PERIODIC_FORM_PRIORITY:
            continue
        by_end.setdefault(record.period_end, []).append(record)
    chosen: date | None = None
    chosen_key: tuple[date, int, int] | None = None
    for period_end, group in by_end.items():
        hit = _periodic_hit_for_period_end(group, period_end)
        if hit is None:
            continue
        n_tags = len({record.concept for record in group if record.concept})
        key = (hit.filed, -n_tags, -period_end.toordinal())
        if chosen_key is None or key < chosen_key:
            chosen_key = key
            chosen = period_end
    return chosen


def quarter_filing_hit(
    records: Sequence[FactRecord], quarter: QuarterRef
) -> FilingHit | None:
    """Best TimePoint A filing: 10-Q, then 10-K, 20-F, 40-F. No 8-K."""
    period_end = resolve_fiscal_period_end(records, quarter)
    if period_end is None:
        return None
    return _periodic_hit_for_period_end(records, period_end)


def resolve_timepoint_a(
    post: QuarterRef, records: Sequence[FactRecord]
) -> TimePointResult | None:
    """``max(start of quarter after post, periodic filed date)``. None if no hit."""
    hit = quarter_filing_hit(records, post)
    if hit is None:
        return None
    nowcast = next_quarter(post.quarter, post.year)
    calendar_start = calendar_quarter_start(nowcast.quarter, nowcast.year)
    return TimePointResult(
        timepoint_a=max(calendar_start, hit.filed),
        filing=hit,
    )
