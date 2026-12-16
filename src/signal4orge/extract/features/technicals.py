"""Point-in-time price features from unadjusted daily bars."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import pandas as pd

EQUITY_LOOKBACK_DAYS = 420
VIX_LOOKBACK_DAYS = 10
BETA_WINDOW_TRADING_DAYS = 252
MIN_PAIRED_RETURNS = 126
SMA_WINDOW = 200
VOL_WINDOW = 30
RETURN_3M_SESSIONS = 63
MOM_SKIP_SESSIONS = 21
MOM_LOOKBACK_SESSIONS = 252
FILING_LAG_SESSIONS = 2
IDIO_VOL_SESSIONS = 30
SPY_TICKER = "SPY"
VIX_TICKER = "^VIX"

EXPANDED_PRICE_COLUMNS: tuple[str, ...] = (
    "mom_12_1",
    "ret_1m",
    "idio_vol",
    "filing_return",
)


@dataclass(frozen=True)
class Bar:
    """One unadjusted daily bar. Features read ``close`` / ``volume`` only."""

    ticker: str
    trading_date: date
    close: float | None
    volume: float | None = None


def _bars_through(
    bars: Sequence[Bar],
    *,
    ticker: str,
    as_of: date,
    lookback_days: int,
) -> list[Bar]:
    start = as_of - timedelta(days=lookback_days)
    kept: list[Bar] = []
    for bar in bars:
        if bar.ticker != ticker:
            continue
        if bar.trading_date < start or bar.trading_date > as_of:
            continue
        kept.append(bar)
    kept.sort(key=lambda bar: bar.trading_date)
    return kept


def _close_series(bars: Sequence[Bar]) -> pd.Series:
    dates: list[date] = []
    values: list[float] = []
    for bar in bars:
        if bar.close is None:
            continue
        dates.append(bar.trading_date)
        values.append(float(bar.close))
    if not dates:
        return pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    series = pd.Series(values, index=pd.to_datetime(dates), dtype=float)
    series = series[~series.index.duplicated(keep="last")].sort_index()
    return series[np.isfinite(series.to_numpy(dtype=float))]


def _volume_series(bars: Sequence[Bar]) -> pd.Series:
    dates: list[date] = []
    values: list[float] = []
    for bar in bars:
        if bar.volume is None:
            continue
        dates.append(bar.trading_date)
        values.append(float(bar.volume))
    if not dates:
        return pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    series = pd.Series(values, index=pd.to_datetime(dates), dtype=float)
    return series[~series.index.duplicated(keep="last")].sort_index()


def compute_beta_from_closes(
    ticker_closes: pd.Series,
    benchmark_closes: pd.Series,
    *,
    as_of: date,
    window: int = BETA_WINDOW_TRADING_DAYS,
    min_paired: int = MIN_PAIRED_RETURNS,
) -> float | None:
    """OLS beta of ticker vs benchmark using daily simple returns through ``as_of``."""
    if ticker_closes.empty or benchmark_closes.empty:
        return None
    as_of_ts = pd.Timestamp(as_of)
    ticker = ticker_closes[ticker_closes.index <= as_of_ts]
    bench = benchmark_closes[benchmark_closes.index <= as_of_ts]
    if ticker.empty or bench.empty or len(ticker) < 2 or len(bench) < 2:
        return None

    aligned = pd.concat(
        [ticker.rename("ticker"), bench.rename("bench")],
        axis=1,
        join="inner",
    )
    finite = np.isfinite(aligned.to_numpy(dtype=float)).all(axis=1)
    aligned = aligned.loc[finite].iloc[-(window + 1) :]
    returns = aligned.pct_change()
    returns = returns.loc[np.isfinite(returns.to_numpy(dtype=float)).all(axis=1)]
    if len(returns) < min_paired:
        return None

    market = returns["bench"].to_numpy(dtype=float)
    asset = returns["ticker"].to_numpy(dtype=float)
    market_var = float(np.var(market, ddof=1))
    if market_var <= 0 or not np.isfinite(market_var):
        return None
    cov = float(np.cov(asset, market, ddof=1)[0, 1])
    if not np.isfinite(cov):
        return None
    return cov / market_var


def extract_price_features(bars: Sequence[Bar], as_of: date) -> dict[str, float | None]:
    """SMA / distance / vol / 3m return / relative volume from as-of-trimmed closes."""
    empty: dict[str, float | None] = {
        "dist_52w_high_pct": None,
        "price_sma200_ratio": None,
        "rel_volume_30d": None,
        "price_3m_change_pct": None,
        "volatility_30d": None,
    }
    if bars is None or not list(bars):
        return empty

    close = _close_series(bars)
    close = close[close.index <= pd.Timestamp(as_of)]
    if close.empty:
        return empty

    latest = float(close.iloc[-1])
    high_52w = float(close.max())
    dist_52w = (latest / high_52w - 1.0) if high_52w else None

    sma200_value = close.rolling(SMA_WINDOW).mean().iloc[-1]
    sma200 = float(sma200_value) if pd.notna(sma200_value) else None
    price_sma200 = (latest / sma200) if sma200 else None

    vol_30_value = close.pct_change().rolling(VOL_WINDOW).std().iloc[-1]
    vol_30 = float(vol_30_value) if pd.notna(vol_30_value) else None

    volume = _volume_series(bars)
    volume = volume.reindex(close.index)
    rel_vol: float | None = None
    if not volume.empty:
        volume_mean = volume.rolling(VOL_WINDOW).mean().iloc[-1]
        last_vol = volume.iloc[-1]
        if pd.notna(volume_mean) and volume_mean != 0 and pd.notna(last_vol):
            rel_vol = float(last_vol / volume_mean)

    ret_3m: float | None = None
    if len(close) >= 2:
        base = float(close.iloc[max(-RETURN_3M_SESSIONS, -len(close))])
        if base != 0:
            ret_3m = float(close.iloc[-1] / base - 1.0)

    return {
        "dist_52w_high_pct": dist_52w,
        "price_sma200_ratio": price_sma200,
        "rel_volume_30d": rel_vol,
        "price_3m_change_pct": ret_3m,
        "volatility_30d": vol_30,
    }


def close_as_of(bars: Sequence[Bar], ticker: str, as_of: date) -> float | None:
    """Last unadjusted close on or before ``as_of`` inside the equity lookback."""
    window = _bars_through(
        bars, ticker=ticker, as_of=as_of, lookback_days=EQUITY_LOOKBACK_DAYS
    )
    close = _close_series(window)
    if close.empty:
        return None
    return float(close.iloc[-1])


def _session_ratio(close: pd.Series, newer_back: int, older_back: int) -> float | None:
    """``close[-1-newer] / close[-1-older] - 1``. NULL when the series is short."""
    need = older_back + 1
    if len(close) < need:
        return None
    base = float(close.iloc[-1 - older_back])
    newer = float(close.iloc[-1 - newer_back])
    if base == 0 or not np.isfinite(base) or not np.isfinite(newer):
        return None
    return newer / base - 1.0


def compute_idio_vol_from_closes(
    ticker_closes: pd.Series,
    benchmark_closes: pd.Series,
    *,
    as_of: date,
    window: int = IDIO_VOL_SESSIONS,
) -> float | None:
    """Sample std of residual daily returns versus the benchmark over ``window`` sessions."""
    if ticker_closes.empty or benchmark_closes.empty:
        return None
    as_of_ts = pd.Timestamp(as_of)
    ticker = ticker_closes[ticker_closes.index <= as_of_ts]
    bench = benchmark_closes[benchmark_closes.index <= as_of_ts]
    if len(ticker) < 2 or len(bench) < 2:
        return None
    aligned = pd.concat(
        [ticker.rename("ticker"), bench.rename("bench")],
        axis=1,
        join="inner",
    )
    finite = np.isfinite(aligned.to_numpy(dtype=float)).all(axis=1)
    aligned = aligned.loc[finite].iloc[-(window + 1) :]
    returns = aligned.pct_change()
    returns = returns.loc[np.isfinite(returns.to_numpy(dtype=float)).all(axis=1)]
    if len(returns) < window:
        return None
    returns = returns.iloc[-window:]
    market = returns["bench"].to_numpy(dtype=float)
    asset = returns["ticker"].to_numpy(dtype=float)
    market_var = float(np.var(market, ddof=1))
    if market_var <= 0 or not np.isfinite(market_var):
        return None
    cov = float(np.cov(asset, market, ddof=1)[0, 1])
    if not np.isfinite(cov):
        return None
    residual = asset - (cov / market_var) * market
    vol = float(np.std(residual, ddof=1))
    if not np.isfinite(vol):
        return None
    return vol


def build_expanded_price_features(
    bars: Sequence[Bar],
    *,
    ticker: str,
    as_of: date,
) -> dict[str, float | None]:
    """12–1 momentum, 1-month return, idiosyncratic vol, and the move into A."""
    empty = dict.fromkeys(EXPANDED_PRICE_COLUMNS, None)
    equity = _bars_through(
        bars, ticker=ticker, as_of=as_of, lookback_days=EQUITY_LOOKBACK_DAYS
    )
    close = _close_series(equity)
    close = close[close.index <= pd.Timestamp(as_of)]
    if close.empty:
        return empty
    spy = _bars_through(
        bars, ticker=SPY_TICKER, as_of=as_of, lookback_days=EQUITY_LOOKBACK_DAYS
    )
    return {
        "mom_12_1": _session_ratio(close, MOM_SKIP_SESSIONS, MOM_LOOKBACK_SESSIONS),
        "ret_1m": _session_ratio(close, 0, MOM_SKIP_SESSIONS),
        "idio_vol": compute_idio_vol_from_closes(
            close, _close_series(spy), as_of=as_of
        ),
        "filing_return": _session_ratio(close, 0, FILING_LAG_SESSIONS),
    }


def vix_level_as_of(bars: Sequence[Bar], as_of: date) -> float | None:
    """Last ``^VIX`` close on or before ``as_of``. NULL if none."""
    window = _bars_through(
        bars, ticker=VIX_TICKER, as_of=as_of, lookback_days=VIX_LOOKBACK_DAYS
    )
    close = _close_series(window)
    if close.empty:
        return None
    return float(close.iloc[-1])


def build_technical_features(
    bars: Sequence[Bar],
    *,
    ticker: str,
    as_of: date,
) -> dict[str, float | None]:
    """PIT equity features + beta vs SPY + VIX. Short history stays NULL."""
    equity = _bars_through(
        bars, ticker=ticker, as_of=as_of, lookback_days=EQUITY_LOOKBACK_DAYS
    )
    spy = _bars_through(
        bars, ticker=SPY_TICKER, as_of=as_of, lookback_days=EQUITY_LOOKBACK_DAYS
    )
    features = extract_price_features(equity, as_of)
    features["beta"] = compute_beta_from_closes(
        _close_series(equity),
        _close_series(spy),
        as_of=as_of,
    )
    features["vix_level"] = vix_level_as_of(bars, as_of)
    features.update(build_expanded_price_features(bars, ticker=ticker, as_of=as_of))
    return features
