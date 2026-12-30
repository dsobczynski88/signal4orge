"""Paths, quarter arithmetic, and the fixed study settings.

A quarter index is ``year * 4 + (quarter - 1)``, so 2024Q1 is 8096 and consecutive
quarters differ by one. ``post_q`` is the panel's ``end_*`` quarter. ``now_q`` is the
nowcast quarter right after it, whose last close ends the label horizon.
"""

import os
from datetime import date, timedelta
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = Path(
    os.environ.get(
        "SIGNAL4ORGE_RAW_DIR", r"C:\Users\dsobc\Desktop\signalforge3\data\postgres"
    )
)
DERIVED_DIR = REPO_ROOT / "data" / "derived"
REPORT_DIR = REPO_ROOT / "research" / "reports" / "landmine"

PANEL_CSV = RAW_DIR / "feature_panel.csv"
BARS_CSV = RAW_DIR / "market_daily_bars.csv"
FACTS_CSV = RAW_DIR / "fundamentals_facts.csv"

PANEL_PARQUET = DERIVED_DIR / "panel.parquet"
BARS_PARQUET = DERIVED_DIR / "bars.parquet"
SHARES_PARQUET = DERIVED_DIR / "shares_facts.parquet"
FACTS_PARQUET = DERIVED_DIR / "fundamentals_facts.parquet"
LABELS_PARQUET = DERIVED_DIR / "labels.parquet"
SPLIT_BREAKS_PARQUET = DERIVED_DIR / "split_breaks.parquet"
SIZE_PARQUET = DERIVED_DIR / "size_features.parquet"
SPLITS_PARQUET = DERIVED_DIR / "inferred_splits.parquet"
MARKET_QUARTERS_PARQUET = DERIVED_DIR / "market_quarters.parquet"
SIZE_VALIDATION_JSON = DERIVED_DIR / "size_validation.json"
PREDICTIONS_DIR = DERIVED_DIR / "predictions"

MARKET_TICKER = "SPY"
VIX_TICKER = "^VIX"

SHARES_CONCEPTS = (
    "CommonStockSharesOutstanding",
    "EntityCommonStockSharesOutstanding",
    "WeightedAverageNumberOfSharesOutstandingBasic",
)

STALE_DAYS = 7
GAP_DAYS = 10
BOUNDARY_CLUSTER_TICKERS = 25
SPLIT_TOLERANCE = 0.03
CRASH_QUARTER_RETURN = -0.15
MIN_NAMES_PER_QUARTER = 50
BOTTOM_FRACTION = 0.10
LOSS_THRESHOLD = -0.25
RETURN_CLIP = (-1.0, 5.0)

SCREEN_YEARS = tuple(range(2014, 2024))
CONFIRM_YEARS = (2024, 2025)
FIRST_TRAIN_YEAR = 2010
CALIBRATION_QUARTERS = 4
SEED = 0

PANEL_FEATURES = (
    "dist_52w_high_pct",
    "price_sma200_ratio",
    "rel_volume_30d",
    "price_3m_change_pct",
    "beta",
    "volatility_30d",
    "vix_level",
    "ret_1m",
    "mom_12_1",
    "idio_vol",
    "filing_return",
    "net_profit_margin",
    "net_profit_margin_post",
    "rev_accel_pct",
    "gross_margin",
    "operating_margin",
    "yoy_revenue_growth",
    "yoy_ni_growth",
    "roa",
    "accruals",
    "debt_to_assets",
    "book_to_market",
    "earnings_yield",
    "filing_delay_days",
    "n_gaap_tags_present",
    "filing_form_10q",
    "filing_form_10k",
    "filing_form_20f",
    "filing_form_40f",
)
RISK_FEATURES = (
    "volatility_30d",
    "idio_vol",
    "beta",
    "dist_52w_high_pct",
    "price_3m_change_pct",
)
SIZE_FEATURES = (
    "log_dollar_volume_30d",
    "log_dollar_volume_60d",
    "log_dollar_volume_120d",
    "log_amihud_60d",
    "zero_volume_share_60d",
    "dollar_volume_trend_60d",
    "log_market_cap",
    "log_price",
    "price_under_5",
    "turnover_60d",
)
FEATURE_GROUPS = {
    "price_risk": (
        "dist_52w_high_pct",
        "price_sma200_ratio",
        "rel_volume_30d",
        "price_3m_change_pct",
        "beta",
        "volatility_30d",
        "vix_level",
        "ret_1m",
        "mom_12_1",
        "idio_vol",
        "filing_return",
    ),
    "fundamentals": (
        "net_profit_margin",
        "net_profit_margin_post",
        "rev_accel_pct",
        "gross_margin",
        "operating_margin",
        "yoy_revenue_growth",
        "yoy_ni_growth",
        "roa",
        "accruals",
        "debt_to_assets",
        "book_to_market",
        "earnings_yield",
    ),
    "filing_overlay": (
        "filing_delay_days",
        "n_gaap_tags_present",
        "filing_form_10q",
        "filing_form_10k",
        "filing_form_20f",
        "filing_form_40f",
    ),
    "size_liquidity": SIZE_FEATURES,
}

HGB_PARAMS = {
    "max_iter": 300,
    "learning_rate": 0.05,
    "max_leaf_nodes": 31,
    "min_samples_leaf": 200,
    "l2_regularization": 1.0,
    "random_state": SEED,
}


def quarter_index(year: int, quarter: int) -> int:
    return year * 4 + (quarter - 1)


def quarter_label(q: int) -> str:
    return f"{q // 4}Q{q % 4 + 1}"


def quarter_start(q: int) -> date:
    return date(q // 4, 3 * (q % 4) + 1, 1)


def quarter_end(q: int) -> date:
    return quarter_start(q + 1) - timedelta(days=1)
