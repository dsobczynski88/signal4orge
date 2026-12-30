"""As-of-A fundamental features from quarterized USD flows and instant balances.

Income-statement facts that share a ``period_end`` can be a standalone quarter
(~70–120 days) or a year-to-date / fiscal-year total. A single-quarter flow is
preferred. If only a longer total is knowable as of A, the quarter is the
difference versus the prior fact with the same fiscal start. A full-year total
is never used as the quarter itself.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date

from signal4orge.extract.features.timepoint import (
    FactRecord,
    QuarterRef,
    prev_quarter,
    records_by_period_end,
    resolve_fiscal_period_end,
)

# 16-week catch-up quarters are ~112 days. A half-year is ~180, so 120 still
# excludes year-to-date totals.
QUARTER_MIN_DAYS = 70
QUARTER_MAX_DAYS = 120

REVENUE_CONCEPTS: tuple[str, ...] = (
    "Revenues",
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "RevenueFromContractWithCustomerIncludingAssessedTax",
    "SalesRevenueNet",
    "SalesRevenueGoodsNet",
    "SalesRevenueServicesNet",
    "RevenuesNetOfInterestExpense",
    "InterestAndDividendIncomeOperating",
    "InterestIncomeOperating",
    "NoninterestIncome",
    "PremiumsEarnedNet",
)
NET_INCOME_CONCEPTS: tuple[str, ...] = (
    "NetIncomeLoss",
    "ProfitLoss",
    "NetIncomeLossAvailableToCommonStockholdersBasic",
    "NetIncomeLossAvailableToCommonStockholdersDiluted",
    "NetIncomeLossAttributableToParent",
)
GROSS_PROFIT_CONCEPTS: tuple[str, ...] = ("GrossProfit",)
COST_OF_REVENUE_CONCEPTS: tuple[str, ...] = (
    "CostOfRevenue",
    "CostOfGoodsAndServicesSold",
    "CostOfGoodsSold",
)
OPERATING_INCOME_CONCEPTS: tuple[str, ...] = ("OperatingIncomeLoss",)
CFO_CONCEPTS: tuple[str, ...] = (
    "NetCashProvidedByUsedInOperatingActivities",
    "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",
)
ASSETS_CONCEPTS: tuple[str, ...] = ("Assets",)
EQUITY_CONCEPTS: tuple[str, ...] = (
    "StockholdersEquity",
    "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
)
DEBT_COMPONENT_CONCEPTS: tuple[str, ...] = (
    "LongTermDebt",
    "LongTermDebtNoncurrent",
)
DEBT_FALLBACK_CONCEPTS: tuple[str, ...] = (
    "LongTermDebtAndCapitalLeaseObligations",
    "LongTermDebtAndCapitalLeaseObligationsIncludingCurrentMaturities",
    "LongTermNotesPayable",
)
SHARES_CONCEPTS: tuple[str, ...] = (
    "CommonStockSharesOutstanding",
    "EntityCommonStockSharesOutstanding",
)
SHARES_WEIGHTED_AVERAGE_CONCEPTS: tuple[str, ...] = (
    "WeightedAverageNumberOfSharesOutstandingBasic",
)
USD = "USD"
SHARES_UNIT = "shares"


def compute_delta(pre: float | None, post: float | None) -> float | None:
    if pre is None or post is None:
        return None
    return post - pre


def compute_pct_growth(pre: float | None, post: float | None) -> float | None:
    if pre is None or post is None or pre == 0:
        return None
    return post / pre - 1.0


def _compute_margin(numerator: float | None, denominator: float | None) -> float | None:
    if numerator is None or denominator is None or denominator == 0:
        return None
    return numerator / denominator


def _duration_days(record: FactRecord) -> int | None:
    if record.period_start is None or record.period_end is None:
        return None
    return (record.period_end - record.period_start).days


def _is_quarter_duration(record: FactRecord) -> bool:
    days = _duration_days(record)
    return days is not None and QUARTER_MIN_DAYS <= days <= QUARTER_MAX_DAYS


def _is_instant(record: FactRecord) -> bool:
    if record.period_start is None:
        return True
    days = _duration_days(record)
    return days is not None and days <= 1


def _matches(
    record: FactRecord,
    *,
    concept: str,
    period_end: date,
    as_of: date,
    unit: str,
) -> bool:
    return (
        record.concept == concept
        and record.unit == unit
        and record.period_end == period_end
        and record.filed <= as_of
        and record.value is not None
    )


def _earliest(records: Sequence[FactRecord]) -> FactRecord:
    return min(records, key=lambda record: record.filed)


_CONCEPT_INDEX: tuple[int, Sequence[FactRecord], dict[tuple[str, str | None], list[FactRecord]]] | None = None


def _records_by_concept_unit(
    records: Sequence[FactRecord],
) -> dict[tuple[str, str | None], list[FactRecord]]:
    """Group facts by concept and unit so YTD subtraction does not rescan the CIK."""
    global _CONCEPT_INDEX
    key = id(records)
    if _CONCEPT_INDEX is not None and _CONCEPT_INDEX[0] == key and _CONCEPT_INDEX[1] is records:
        return _CONCEPT_INDEX[2]
    by_key: dict[tuple[str, str | None], list[FactRecord]] = {}
    for record in records:
        by_key.setdefault((record.concept, record.unit), []).append(record)
    _CONCEPT_INDEX = (key, records, by_key)
    return by_key


def _derive_from_longer_total(
    records: Sequence[FactRecord],
    *,
    concept: str,
    period_end: date,
    as_of: date,
    unit: str,
) -> float | None:
    """Quarter = longer total ending now minus the prior total with the same start."""
    candidates: list[tuple[int, date, float]] = []
    period_records = records_by_period_end(records).get(period_end, ())
    concept_records = _records_by_concept_unit(records).get((concept, unit), ())
    for current in period_records:
        if not _matches(
            current, concept=concept, period_end=period_end, as_of=as_of, unit=unit
        ):
            continue
        days = _duration_days(current)
        if days is None or days <= QUARTER_MAX_DAYS or current.period_start is None:
            continue
        priors = [
            record
            for record in concept_records
            if record.period_start == current.period_start
            and record.period_end is not None
            and record.period_end < period_end
            and (period_end - record.period_end).days >= QUARTER_MIN_DAYS
            and record.filed <= as_of
            and record.value is not None
        ]
        if not priors:
            continue
        prior_end = max(record.period_end for record in priors if record.period_end)
        prior = _earliest(
            [record for record in priors if record.period_end == prior_end]
        )
        if current.value is None or prior.value is None:
            continue
        candidates.append((days, current.filed, current.value - prior.value))
    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1]))
    return candidates[0][2]


def resolve_quarterly_flow(
    records: Sequence[FactRecord],
    concepts: tuple[str, ...],
    period_end: date | None,
    *,
    as_of: date,
    unit: str = USD,
) -> float | None:
    """Single-quarter flow for the first concept that has one.

    Order per concept: standalone quarter, else year-to-date subtraction,
    else an undated fact (no ``period_start``) so legacy rows still resolve.
    """
    if period_end is None:
        return None
    period_records = records_by_period_end(records).get(period_end, ())
    for concept in concepts:
        quarterly = [
            record
            for record in period_records
            if _matches(
                record, concept=concept, period_end=period_end, as_of=as_of, unit=unit
            )
            and _is_quarter_duration(record)
        ]
        if quarterly:
            return _earliest(quarterly).value
        derived = _derive_from_longer_total(
            records,
            concept=concept,
            period_end=period_end,
            as_of=as_of,
            unit=unit,
        )
        if derived is not None:
            return derived
        undated = [
            record
            for record in period_records
            if _matches(
                record, concept=concept, period_end=period_end, as_of=as_of, unit=unit
            )
            and record.period_start is None
        ]
        if undated:
            return _earliest(undated).value
    return None


def resolve_instant_value(
    records: Sequence[FactRecord],
    concepts: tuple[str, ...],
    period_end: date | None,
    *,
    as_of: date,
    unit: str = USD,
) -> float | None:
    """Balance or share count at ``period_end`` with ``filed <= as_of``."""
    if period_end is None:
        return None
    period_records = records_by_period_end(records).get(period_end, ())
    for concept in concepts:
        matches = [
            record
            for record in period_records
            if _matches(
                record, concept=concept, period_end=period_end, as_of=as_of, unit=unit
            )
            and _is_instant(record)
        ]
        if matches:
            return _earliest(matches).value
    return None


def resolve_debt(
    records: Sequence[FactRecord],
    period_end: date | None,
    *,
    as_of: date,
) -> float | None:
    """Long-term debt at ``period_end``.

    ``LongTermDebt`` and ``LongTermDebtNoncurrent`` are alternate totals in
    companyfacts, not two pieces to add. When both are present, keep the
    larger one. Otherwise use the first alternate total that is present.
    """
    component_values = [
        value
        for concept in DEBT_COMPONENT_CONCEPTS
        if (
            value := resolve_instant_value(
                records, (concept,), period_end, as_of=as_of
            )
        )
        is not None
    ]
    if component_values:
        return max(component_values)
    return resolve_instant_value(
        records, DEBT_FALLBACK_CONCEPTS, period_end, as_of=as_of
    )


def _flow_at(
    records: Sequence[FactRecord],
    concepts: tuple[str, ...],
    quarter: QuarterRef,
    *,
    as_of: date,
) -> float | None:
    period_end = resolve_fiscal_period_end(records, quarter)
    return resolve_quarterly_flow(records, concepts, period_end, as_of=as_of)


def _trailing_four(
    records: Sequence[FactRecord],
    concepts: tuple[str, ...],
    post: QuarterRef,
    *,
    as_of: date,
) -> float | None:
    quarter = post
    total = 0.0
    for _ in range(4):
        value = _flow_at(records, concepts, quarter, as_of=as_of)
        if value is None:
            return None
        total += value
        quarter = prev_quarter(quarter.quarter, quarter.year)
    return total


def build_fundamental_features(
    records: Sequence[FactRecord],
    *,
    pre: QuarterRef,
    post: QuarterRef,
    as_of: date,
    close: float | None = None,
) -> dict[str, float | None]:
    """Quarterized profitability, growth, quality, and valuation. Missing stays NULL."""
    pre_prev = prev_quarter(pre.quarter, pre.year)
    pre_prev_end = resolve_fiscal_period_end(records, pre_prev)
    pre_end = resolve_fiscal_period_end(records, pre)
    post_end = resolve_fiscal_period_end(records, post)
    yoy = QuarterRef(quarter=post.quarter, year=post.year - 1)
    yoy_end = resolve_fiscal_period_end(records, yoy)

    rev_pre_prev = resolve_quarterly_flow(
        records, REVENUE_CONCEPTS, pre_prev_end, as_of=as_of
    )
    rev_pre = resolve_quarterly_flow(records, REVENUE_CONCEPTS, pre_end, as_of=as_of)
    rev_post = resolve_quarterly_flow(records, REVENUE_CONCEPTS, post_end, as_of=as_of)
    rev_yoy = resolve_quarterly_flow(records, REVENUE_CONCEPTS, yoy_end, as_of=as_of)

    ni_pre = resolve_quarterly_flow(records, NET_INCOME_CONCEPTS, pre_end, as_of=as_of)
    ni_post = resolve_quarterly_flow(
        records, NET_INCOME_CONCEPTS, post_end, as_of=as_of
    )
    ni_yoy = resolve_quarterly_flow(records, NET_INCOME_CONCEPTS, yoy_end, as_of=as_of)
    gp_post = resolve_quarterly_flow(
        records, GROSS_PROFIT_CONCEPTS, post_end, as_of=as_of
    )
    if gp_post is None and rev_post is not None:
        cost = resolve_quarterly_flow(
            records, COST_OF_REVENUE_CONCEPTS, post_end, as_of=as_of
        )
        if cost is not None:
            gp_post = rev_post - cost
    oi_post = resolve_quarterly_flow(
        records, OPERATING_INCOME_CONCEPTS, post_end, as_of=as_of
    )
    cfo_post = resolve_quarterly_flow(records, CFO_CONCEPTS, post_end, as_of=as_of)

    assets = resolve_instant_value(records, ASSETS_CONCEPTS, post_end, as_of=as_of)
    equity = resolve_instant_value(records, EQUITY_CONCEPTS, post_end, as_of=as_of)
    shares = resolve_instant_value(
        records, SHARES_CONCEPTS, post_end, as_of=as_of, unit=SHARES_UNIT
    )
    if shares is None:
        shares = resolve_quarterly_flow(
            records,
            SHARES_WEIGHTED_AVERAGE_CONCEPTS,
            post_end,
            as_of=as_of,
            unit=SHARES_UNIT,
        )
    debt = resolve_debt(records, post_end, as_of=as_of)

    pre_margin = _compute_margin(ni_pre, rev_pre)
    post_margin = _compute_margin(ni_post, rev_post)
    rev_growth_pre = compute_pct_growth(rev_pre_prev, rev_pre)
    rev_growth_post = compute_pct_growth(rev_pre, rev_post)

    market_cap: float | None = None
    if close is not None and shares is not None and close > 0 and shares > 0:
        market_cap = close * shares
    ttm_ni = _trailing_four(records, NET_INCOME_CONCEPTS, post, as_of=as_of)

    return {
        "net_profit_margin": compute_delta(pre_margin, post_margin),
        "net_profit_margin_post": post_margin,
        "rev_accel_pct": compute_delta(rev_growth_pre, rev_growth_post),
        "gross_margin": _compute_margin(gp_post, rev_post),
        "operating_margin": _compute_margin(oi_post, rev_post),
        "yoy_revenue_growth": compute_pct_growth(rev_yoy, rev_post),
        "yoy_ni_growth": compute_pct_growth(ni_yoy, ni_post),
        "roa": _compute_margin(ni_post, assets),
        "accruals": _compute_margin(
            None if ni_post is None or cfo_post is None else ni_post - cfo_post,
            assets,
        ),
        "debt_to_assets": _compute_margin(debt, assets),
        "book_to_market": _compute_margin(equity, market_cap),
        "earnings_yield": _compute_margin(ttm_ni, market_cap),
    }
