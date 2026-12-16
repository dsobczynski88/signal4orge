"""EDGAR fetch and companyfacts parsing. No network."""

from datetime import date

import httpx
import pytest

from signal4orge.extract.edgar import (
    dedupe_min_filed,
    fetch_companyfacts,
    rows_from_companyfacts_payload,
    user_agent,
)


def _response(status: int, payload: dict) -> httpx.Response:
    request = httpx.Request("GET", "https://data.sec.gov/companyfacts")
    return httpx.Response(status, json=payload, request=request)


def test_user_agent_rejects_example_domain(monkeypatch):
    monkeypatch.delenv("SEC_EDGAR_USER_AGENT", raising=False)
    with pytest.raises(ValueError):
        user_agent(None)
    with pytest.raises(ValueError):
        user_agent("signal4orge me@example.com")


def test_fetch_retries_429_then_returns_json(monkeypatch):
    calls = {"n": 0}

    def fake_get(url, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            return _response(429, {})
        return _response(200, {"cik": 1750, "facts": {}})

    monkeypatch.setattr("signal4orge.extract.edgar.httpx.get", fake_get)
    monkeypatch.setattr("signal4orge.extract.edgar.time.sleep", lambda _seconds: None)
    payload = fetch_companyfacts(1750, user_agent_value="signal4orge you@email", min_interval=0)
    assert payload["cik"] == 1750
    assert calls["n"] == 2


def test_fetch_url_uses_padded_cik(monkeypatch):
    seen = {}

    def fake_get(url, **kwargs):
        seen["url"] = url
        seen["agent"] = kwargs["headers"]["User-Agent"]
        return _response(200, {"cik": "1750"})

    monkeypatch.setattr("signal4orge.extract.edgar.httpx.get", fake_get)
    monkeypatch.setattr("signal4orge.extract.edgar.time.sleep", lambda _seconds: None)
    fetch_companyfacts("1750", user_agent_value="signal4orge you@email", min_interval=0)
    assert seen["url"] == "https://data.sec.gov/api/xbrl/companyfacts/CIK0000001750.json"
    assert seen["agent"] == "signal4orge you@email"


def test_rows_keep_revenue_and_dei_shares_only():
    payload = {
        "cik": 320193,
        "facts": {
            "us-gaap": {
                "Revenues": {
                    "units": {
                        "USD": [
                            {
                                "val": 100,
                                "filed": "2020-05-01",
                                "start": "2020-01-01",
                                "end": "2020-03-31",
                                "form": "10-Q",
                                "accn": "0001",
                            },
                            {
                                "val": 110,
                                "filed": "2021-05-01",
                                "start": "2020-01-01",
                                "end": "2020-03-31",
                                "form": "10-Q",
                                "accn": "0002",
                            },
                        ]
                    }
                }
            },
            "dei": {
                "EntityCommonStockSharesOutstanding": {
                    "units": {
                        "shares": [
                            {"val": 1000, "filed": "2020-05-01", "end": "2020-03-31", "form": "10-Q"}
                        ]
                    }
                },
                "EntityRegistrantName": {
                    "units": {"pure": [{"val": "Apple", "filed": "2020-05-01", "end": "2020-03-31"}]}
                },
            },
        },
    }
    rows = rows_from_companyfacts_payload(payload, ticker="AAPL")
    assert {row["concept"] for row in rows} == {"Revenues", "EntityCommonStockSharesOutstanding"}
    deduped = dedupe_min_filed(rows)
    revenue = next(row for row in deduped if row["concept"] == "Revenues")
    assert revenue["cik"] == "0000320193"
    assert revenue["value"] == 100.0
    assert revenue["filed"] == date(2020, 5, 1)
    assert revenue["period_start"] == date(2020, 1, 1)


def test_rows_skip_facts_without_filed_or_period_end():
    payload = {
        "cik": "320193",
        "facts": {
            "us-gaap": {
                "Assets": {
                    "units": {
                        "USD": [
                            {"val": 1, "end": "2020-03-31"},
                            {"val": 3, "filed": "2020-05-01", "end": "2020-03-31"},
                        ]
                    }
                }
            }
        },
    }
    rows = rows_from_companyfacts_payload(payload)
    assert len(rows) == 1
    assert rows[0]["value"] == 3.0
    assert rows[0]["period_start"] is None
