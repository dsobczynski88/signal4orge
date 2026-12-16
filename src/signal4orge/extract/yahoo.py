"""Unadjusted Yahoo daily bars, including SPY and ^VIX.

``auto_adjust=False`` keeps the Close series the study already uses. A missing
ticker returns an empty frame. Other Yahoo errors raise.
"""

from __future__ import annotations

import base64
import os
import ssl
import sys
import tempfile
import time
from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd
import yfinance as yf
from yfinance.exceptions import YFTickerMissingError

_COLUMNS = ("ticker", "trading_date", "close", "volume", "fetched_at")
_CA_READY = False
_LAST_REQUEST = 0.0


def download_bars(
    ticker: str,
    start: date,
    end: date,
    *,
    min_interval: float = 1.0,
) -> pd.DataFrame:
    """Bars from ``start`` through ``end``, inclusive. Columns match ``bars.parquet``."""
    symbol = str(ticker).strip().upper()
    if not symbol:
        raise ValueError("ticker is required")
    if end < start:
        raise ValueError("end date must not precede start date")
    _pace(min_interval)
    prepare_ca_bundle()
    end_exclusive = (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    try:
        frame = yf.download(
            symbol,
            start=start.isoformat(),
            end=end_exclusive,
            auto_adjust=False,
            progress=False,
            threads=False,
            timeout=30,
            multi_level_index=False,
        )
    except YFTickerMissingError:
        return _empty()
    if frame is None or not isinstance(frame, pd.DataFrame) or frame.empty:
        return _empty()
    return _bars(symbol, frame)


def prepare_ca_bundle() -> None:
    """Point curl_cffi at certifi plus the Windows Norton root, once.

    On this machine Yahoo's certificate is signed by the Norton root, and
    curl_cffi does not see that root. A CA file already set in the environment
    is left alone. Verification stays on.
    """
    global _CA_READY
    if _CA_READY:
        return
    for name in ("SSL_CERT_FILE", "CURL_CA_BUNDLE", "REQUESTS_CA_BUNDLE"):
        path = (os.environ.get(name) or "").strip()
        if path and os.path.isfile(path):
            _CA_READY = True
            return
    if sys.platform != "win32" or not hasattr(ssl, "enum_certificates"):
        _CA_READY = True
        return
    norton = [der for der, _encoding, _trust in ssl.enum_certificates("root") if b"Norton" in der]
    if not norton:
        _CA_READY = True
        return
    import certifi
    import curl_cffi.curl as curl_mod
    from yfinance.data import YfData

    pem_parts = [Path(certifi.where()).read_text(encoding="utf-8").rstrip(), ""]
    for der in norton:
        encoded = base64.b64encode(der).decode("ascii")
        body = "\n".join(encoded[index : index + 64] for index in range(0, len(encoded), 64))
        pem_parts.append(f"-----BEGIN CERTIFICATE-----\n{body}\n-----END CERTIFICATE-----")
    bundle = Path(tempfile.gettempdir()) / "signal4orge-yahoo-ca-bundle.pem"
    bundle.write_text("\n".join(pem_parts) + "\n", encoding="utf-8")
    bundle_str = str(bundle)
    for name in ("SSL_CERT_FILE", "CURL_CA_BUNDLE", "REQUESTS_CA_BUNDLE"):
        os.environ[name] = bundle_str
    curl_mod.DEFAULT_CACERT = bundle_str
    type(YfData)._instances.pop(YfData, None)
    _CA_READY = True


def _bars(ticker: str, frame: pd.DataFrame) -> pd.DataFrame:
    flat = frame.copy()
    if isinstance(flat.columns, pd.MultiIndex):
        flat.columns = flat.columns.get_level_values(0)
    indexed = flat.reset_index()
    indexed.columns = [str(column).strip().lower() for column in indexed.columns]
    indexed = indexed.rename(columns={"date": "trading_date", "datetime": "trading_date"})
    if "trading_date" not in indexed.columns:
        indexed = indexed.rename(columns={indexed.columns[0]: "trading_date"})
    indexed["trading_date"] = pd.to_datetime(indexed["trading_date"], utc=True, errors="coerce").dt.date
    if "close" not in indexed.columns:
        return _empty()
    close = pd.to_numeric(indexed["close"], errors="coerce")
    volume = (
        pd.to_numeric(indexed["volume"], errors="coerce")
        if "volume" in indexed.columns
        else pd.Series(float("nan"), index=indexed.index)
    )
    kept = indexed.loc[close.notna() & (close > 0)].copy()
    if kept.empty:
        return _empty()
    fetched_at = datetime.now(UTC)
    return pd.DataFrame(
        {
            "ticker": ticker,
            "trading_date": kept["trading_date"].to_numpy(),
            "close": close.loc[kept.index].to_numpy(dtype=float),
            "volume": volume.loc[kept.index].to_numpy(),
            "fetched_at": fetched_at,
        }
    )


def _empty() -> pd.DataFrame:
    return pd.DataFrame(columns=list(_COLUMNS))


def _pace(min_interval: float) -> None:
    global _LAST_REQUEST
    wait = min_interval - (time.monotonic() - _LAST_REQUEST)
    if wait > 0:
        time.sleep(wait)
    _LAST_REQUEST = time.monotonic()
