"""MISS overlay: filing delay, GAAP tag count, form dummies."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date

from signal4orge.extract.features.timepoint import (
    FactRecord,
    FilingHit,
    QuarterRef,
    calendar_quarter_start,
    next_quarter,
    normalize_form,
    records_by_period_end,
    resolve_fiscal_period_end,
)

MISS_FORM_DUMMY_COLUMNS: tuple[str, ...] = (
    "filing_form_10q",
    "filing_form_10k",
    "filing_form_20f",
    "filing_form_40f",
    "filing_form_8k",
)

_FORM_DUMMY: dict[str, str] = {
    "10-Q": "filing_form_10q",
    "10-K": "filing_form_10k",
    "20-F": "filing_form_20f",
    "40-F": "filing_form_40f",
    "8-K": "filing_form_8k",
}


def filing_delay_days(timepoint_a: date, nowcast: QuarterRef) -> float:
    """Days from nowcast calendar start to TimePoint A (0 if A is the start).
    
    Description:
    A filing that arrives before the quarter starts is clamped to the start, 
    so the delay is 0. A filing after the start is the delay. 
    For nowcast 2024Q2 (starts 2024-04-01), A on April 1 is 0.0 and A on April 15 is 14.0. 
    AAR's 2025Q1 filing was already in by 2025-04-01, 
    so its nowcast is 2025Q2 and filing_delay_days is 0.
    """
    start = calendar_quarter_start(nowcast.quarter, nowcast.year)
    return float((timepoint_a - start).days)


def n_gaap_tags_present(
    records: Sequence[FactRecord],
    post: QuarterRef,
    *,
    as_of: date,
) -> float:
    """Distinct concepts at the post fiscal period_end with ``filed <= as_of``."""
    period_end = resolve_fiscal_period_end(records, post)
    if period_end is None:
        return 0.0
    concepts = {
        record.concept
        for record in records_by_period_end(records).get(period_end, ())
        if (
            record.filed <= as_of
            and record.value is not None
            and record.concept
        )
    }
    return float(len(concepts))


def filing_form_dummies(form: str | None) -> dict[str, float]:
    """One-hot of the form that dated TimePoint A."""
    out = dict.fromkeys(MISS_FORM_DUMMY_COLUMNS, 0.0)
    if not form:
        return out
    column = _FORM_DUMMY.get(normalize_form(form))
    if column is not None:
        out[column] = 1.0
    return out


def build_miss_features(
    records: Sequence[FactRecord],
    *,
    post: QuarterRef,
    timepoint_a: date,
    filing: FilingHit,
) -> dict[str, float | str | None]:
    """Filing delay, form dummies, tag count, and audit ``filing_form``."""
    nowcast = next_quarter(post.quarter, post.year)
    form = normalize_form(filing.form)
    payload: dict[str, float | str | None] = {
        "filing_delay_days": filing_delay_days(timepoint_a, nowcast),
        "n_gaap_tags_present": n_gaap_tags_present(records, post, as_of=timepoint_a),
        "filing_form": form,
    }
    payload.update(filing_form_dummies(form))
    return payload
