"""Yahoo bar download. No network."""

from datetime import date

import pandas as pd
import pytest
from yfinance.exceptions import YFRateLimitError, YFTickerMissingError

from signal4orge.extract.yahoo import download_bars


def _patch_download(monkeypatch, result):
    calls = {}

    def fake_download(symbol, **kwargs):
        calls["symbol"] = symbol
        calls["kwargs"] = kwargs
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr("signal4orge.extract.yahoo.yf.download", fake_download)
    monkeypatch.setattr("signal4orge.extract.yahoo.prepare_ca_bundle", lambda: None)
    monkeypatch.setattr("signal4orge.extract.yahoo.time.sleep", lambda _seconds: None)
    return calls


def test_download_keeps_positive_close_and_inclusive_end(monkeypatch):
    frame = pd.DataFrame(
        {"Close": [10.0, 0.0], "Volume": [100.0, 50.0]},
        index=pd.to_datetime(["2024-01-02", "2024-01-03"]),
    )
    calls = _patch_download(monkeypatch, frame)
    bars = download_bars("^vix", date(2024, 1, 1), date(2024, 1, 31), min_interval=0)
    assert calls["symbol"] == "^VIX"
    assert calls["kwargs"]["end"] == "2024-02-01"
    assert calls["kwargs"]["auto_adjust"] is False
    assert list(bars["ticker"]) == ["^VIX"]
    assert list(bars["close"]) == [10.0]
    assert bars["trading_date"].iloc[0] == date(2024, 1, 2)


def test_missing_ticker_returns_empty_frame(monkeypatch):
    _patch_download(monkeypatch, YFTickerMissingError("DEAD", "no timezone"))
    bars = download_bars("DEAD", date(2024, 1, 1), date(2024, 1, 31), min_interval=0)
    assert bars.empty
    assert list(bars.columns) == ["ticker", "trading_date", "close", "volume", "fetched_at"]


def test_rate_limit_raises(monkeypatch):
    _patch_download(monkeypatch, YFRateLimitError())
    with pytest.raises(YFRateLimitError):
        download_bars("AAPL", date(2024, 1, 1), date(2024, 1, 31), min_interval=0)
