"""EDGAR companyfacts: one GET per CIK, then the fact rows the panel reads.

No landing table and no content hash. The SEC requires a contact string in
``SEC_EDGAR_USER_AGENT``.
"""

from __future__ import annotations

import os
import ssl
import time
from datetime import date, datetime
from typing import Any

import httpx

EDGAR_BASE = "https://data.sec.gov"
RETRYABLE = frozenset({429, 500, 502, 503, 504})
DEI_SHARE_CONCEPTS = frozenset({"EntityCommonStockSharesOutstanding"})
_LAST_REQUEST = 0.0


def pad_cik(cik: str | int) -> str:
    """Zero-pad to the 10-digit CIK EDGAR uses in the companyfacts URL."""
    return str(cik).zfill(10)


def user_agent(value: str | None = None) -> str:
    """Contact string from the argument or ``SEC_EDGAR_USER_AGENT``."""
    text = (value if value is not None else os.environ.get("SEC_EDGAR_USER_AGENT") or "").strip()
    if not text or "example.com" in text:
        raise ValueError(
            "SEC_EDGAR_USER_AGENT must be a real contact string, for example 'signal4orge you@email'."
        )
    return text


def fetch_companyfacts(
    cik: str | int,
    *,
    user_agent_value: str | None = None,
    min_interval: float = 0.25,
    max_retries: int = 3,
    timeout: float = 60.0,
) -> dict[str, Any]:
    """GET one company's companyfacts JSON. Raises on HTTP errors other than a retry."""
    agent = user_agent(user_agent_value)
    url = f"{EDGAR_BASE}/api/xbrl/companyfacts/CIK{pad_cik(cik)}.json"
    headers = {"User-Agent": agent, "Accept-Encoding": "gzip, deflate"}
    last: httpx.Response | None = None
    for attempt in range(max_retries):
        _pace(min_interval)
        last = httpx.get(url, headers=headers, timeout=timeout, verify=_verify())
        if last.status_code in RETRYABLE and attempt < max_retries - 1:
            delay = min(60.0, 2.0**attempt)
            if last.status_code == 429:
                delay = max(delay, 5.0)
            time.sleep(delay)
            continue
        last.raise_for_status()
        payload = last.json()
        if not isinstance(payload, dict):
            raise TypeError(f"EDGAR returned non-object JSON from {url}")
        return payload
    assert last is not None
    last.raise_for_status()
    raise RuntimeError(f"EDGAR fetch failed for {url}")


def rows_from_companyfacts_payload(
    payload: dict[str, Any],
    *,
    cik: str | int | None = None,
    ticker: str | None = None,
) -> list[dict[str, Any]]:
    """Map companyfacts JSON to fact dicts. Every us-gaap concept, plus the DEI share count."""
    if not isinstance(payload, dict):
        raise TypeError("companyfacts payload must be a JSON object")
    raw_cik = cik if cik is not None else payload.get("cik")
    if raw_cik is None or str(raw_cik).strip() == "":
        raise ValueError("companyfacts payload needs cik= or payload['cik']")
    entity_cik = pad_cik(raw_cik)
    facts_root = payload.get("facts")
    if not isinstance(facts_root, dict):
        return []
    rows: list[dict[str, Any]] = []
    us_gaap = facts_root.get("us-gaap")
    if isinstance(us_gaap, dict):
        rows.extend(_rows_from_taxonomy(us_gaap, entity_cik=entity_cik, ticker=ticker))
    dei = facts_root.get("dei")
    if isinstance(dei, dict):
        rows.extend(
            _rows_from_taxonomy(dei, entity_cik=entity_cik, ticker=ticker, allowlist=DEI_SHARE_CONCEPTS)
        )
    return rows


def dedupe_min_filed(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep the earliest ``filed`` per CIK, concept, period, and unit."""
    best: dict[tuple, dict[str, Any]] = {}
    for row in rows:
        key = (
            pad_cik(row["cik"]),
            str(row["concept"]),
            row.get("period_start"),
            row.get("period_end"),
            row.get("unit"),
        )
        existing = best.get(key)
        if existing is None or row["filed"] < existing["filed"]:
            best[key] = row
    return list(best.values())


def _rows_from_taxonomy(
    taxonomy: dict[str, Any],
    *,
    entity_cik: str,
    ticker: str | None,
    allowlist: frozenset[str] | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for concept, concept_data in taxonomy.items():
        if not concept or not isinstance(concept_data, dict):
            continue
        if allowlist is not None and concept not in allowlist:
            continue
        units = concept_data.get("units")
        if not isinstance(units, dict):
            continue
        for unit, instances in units.items():
            if not isinstance(instances, list):
                continue
            for instance in instances:
                if not isinstance(instance, dict):
                    continue
                filed = _parse_date(instance.get("filed"))
                period_end = _parse_date(instance.get("end"))
                if filed is None or period_end is None:
                    continue
                rows.append(
                    {
                        "cik": entity_cik,
                        "ticker": ticker,
                        "concept": str(concept),
                        "unit": str(unit) if unit is not None else None,
                        "value": _parse_value(instance.get("val")),
                        "period_start": _parse_date(instance.get("start")),
                        "period_end": period_end,
                        "filed": filed,
                        "form": _optional_str(instance.get("form")),
                        "accession": _optional_str(instance.get("accn")),
                    }
                )
    return rows


def _parse_date(value: Any) -> date | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        return datetime.strptime(text[:10], "%Y-%m-%d").date()
    except ValueError:
        return None


def _parse_value(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _optional_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _pace(min_interval: float) -> None:
    global _LAST_REQUEST
    wait = min_interval - (time.monotonic() - _LAST_REQUEST)
    if wait > 0:
        time.sleep(wait)
    _LAST_REQUEST = time.monotonic()


def _verify() -> ssl.SSLContext | bool:
    """Use a CA bundle from the environment when one is set. Verification stays on."""
    for name in ("SSL_CERT_FILE", "CURL_CA_BUNDLE", "REQUESTS_CA_BUNDLE"):
        path = (os.environ.get(name) or "").strip()
        if path and os.path.isfile(path):
            return ssl.create_default_context(cafile=path)
    return True
