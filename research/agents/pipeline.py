"""Tavily gathers sources. OpenAI writes the landmine or goldmine conclusion.

The steps are a LangChain runnable. Search calls the Tavily API. The note
calls the OpenAI chat API. Both requests go out through curl, with the keys
on curl's stdin rather than its command line. This interpreter aborts if
Python opens TLS itself, and the LangChain vendor packages pull in that path.

Both keys are read from the environment inside this process. Callers return
the written conclusion and public source links, never the key values.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from collections.abc import Callable

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableLambda

B4_BRIEF = (
    "B4 is a histogram gradient boosting model with an isotonic calibration. "
    "It estimates the chance a stock finishes in the worst 10% of returns from "
    "TimePoint A to quarter-end. TimePoint A is the later of the quarter's first "
    "day and the day the company files its 10-Q or 10-K. The model may use only "
    "prices, filings, and fundamentals known that day. A FLAGGED name is in the "
    "highest 10% of scores for that quarter."
)

GOLDMINE_BRIEF = (
    "The goldmine model is a histogram gradient boosting tree with an isotonic "
    "calibration. It estimates the chance a NYSE or Nasdaq name worth at least "
    "$2 billion finishes in the top 10% of that quarter's $2 billion universe. "
    "TimePoint A is the later of the quarter's first day and the day the company "
    "files its 10-Q or 10-K. The model may use only prices, filings, and "
    "fundamentals known that day. A name is flagged by the goldmine model when "
    "its score is in the highest tenth of that mid-large quarter."
)

_TICKER = re.compile(r"[A-Z][A-Z0-9.-]{0,9}")
_QUARTER = re.compile(r"\d{4}Q[1-4]")
_MODEL = "gpt-4o-mini"


class MissingCredentials(RuntimeError):
    """A required key is absent. The message names the variable, not its value."""


def _curl_post(url: str, headers: dict[str, str], payload: dict) -> dict:
    """POST JSON through curl. Header values stay on stdin, not in the command line."""
    curl = shutil.which("curl") or shutil.which("curl.exe")
    if curl is None:
        raise RuntimeError("request failed")

    def quoted(value: str) -> str:
        return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'

    lines = [
        "silent",
        "show-error",
        "request = POST",
        f"url = {quoted(url)}",
        f"data-binary = {quoted(json.dumps(payload))}",
    ]
    lines.extend(f"header = {quoted(key + ': ' + value)}" for key, value in headers.items())
    result = subprocess.run(
        [curl, "--config", "-"],
        input=("\n".join(lines) + "\n").encode("utf-8"),
        capture_output=True,
        check=False,
    )
    if result.returncode != 0 or not result.stdout:
        raise RuntimeError("request failed")
    try:
        body = json.loads(result.stdout.decode("utf-8"))
    except json.JSONDecodeError:
        raise RuntimeError("request failed") from None
    if not isinstance(body, dict):
        raise RuntimeError("request failed")
    return body


class TavilySearch:
    """Search step. ``invoke`` takes ``{"query": ...}`` and returns Tavily's payload."""

    def __init__(self, **kwargs: object) -> None:
        self.max_results = int(kwargs.get("max_results", 5))
        self.topic = str(kwargs.get("topic", "news"))

    def invoke(self, payload: dict) -> dict:
        return _curl_post(
            "https://api.tavily.com/search",
            {"Content-Type": "application/json"},
            {
                "api_key": os.environ["TAVILY_API_KEY"],
                "query": str(payload["query"]),
                "max_results": self.max_results,
                "topic": self.topic,
                "include_answer": False,
            },
        )


class ChatOpenAI:
    """One chat completion. The key travels only inside the curl request."""

    def __init__(self, **kwargs: object) -> None:
        self.model = str(kwargs.get("model", _MODEL))
        self.temperature = kwargs.get("temperature", 0)

    def invoke(self, messages: list) -> object:
        text = messages[0].content if messages else ""
        body = _curl_post(
            "https://api.openai.com/v1/chat/completions",
            {
                "Authorization": "Bearer " + os.environ["OPENAI_API_KEY"],
                "Content-Type": "application/json",
            },
            {
                "model": self.model,
                "temperature": self.temperature,
                "messages": [{"role": "user", "content": text}],
            },
        )
        if "choices" not in body:
            raise RuntimeError("model failed")
        content = body["choices"][0]["message"]["content"]
        return type("Reply", (), {"content": content})()


def search_query(ticker: str, quarter: str) -> str:
    """The search string. It names the flag and what B4 is scoring."""
    return (
        f"{ticker} stock news, filings, and business risks during {quarter}. "
        f"{B4_BRIEF} {ticker} was FLAGGED for {quarter}."
    )


def conclusion_prompt(ticker: str, quarter: str, snippets: list[dict]) -> str:
    """Instructions for the chat model, including the search snippets."""
    lines = []
    for item in snippets:
        lines.append(f"- {item['title']} ({item['url']}): {item['content']}")
    evidence = "\n".join(lines) if lines else "No search results."
    return (
        f"Ticker {ticker} was FLAGGED for nowcast quarter {quarter}.\n"
        f"{B4_BRIEF}\n\n"
        f"Search results:\n{evidence}\n\n"
        "Decide whether this stock is likely to be a landmine in that quarter, "
        "meaning it finishes in the worst 10% of returns. Start with Likely or "
        "Unlikely, then give a short explanation. Use only the search results. "
        "Do not invent prices or filings."
    )


def goldmine_search_query(ticker: str, quarter: str) -> str:
    """The goldmine search string. It names filings, growth, and the goldmine flag."""
    return (
        f"{ticker} stock filings, growth, and financial condition during {quarter}. "
        f"{GOLDMINE_BRIEF} {ticker} was flagged by the goldmine model for {quarter}."
    )


def goldmine_conclusion_prompt(ticker: str, quarter: str, snippets: list[dict]) -> str:
    """Instructions for the goldmine note, including the search snippets."""
    lines = []
    for item in snippets:
        lines.append(f"- {item['title']} ({item['url']}): {item['content']}")
    evidence = "\n".join(lines) if lines else "No search results."
    return (
        f"Ticker {ticker} was flagged by the goldmine model for nowcast quarter {quarter}.\n"
        f"{GOLDMINE_BRIEF}\n\n"
        f"Search results:\n{evidence}\n\n"
        "Ask whether this name shows financial promise, high growth potential, and "
        "looks like a likely strong-buy candidate. Decide Gold or Landmine. "
        "Gold means the search results support financial promise and high growth "
        "potential. Landmine means they do not. Start with Gold or Landmine, then "
        "give a short explanation. Use only the search results. "
        "Do not invent prices or filings."
    )


def _load_env() -> None:
    load_dotenv()


def _require_keys() -> None:
    _load_env()
    missing = [name for name in ("TAVILY_API_KEY", "OPENAI_API_KEY") if not os.getenv(name)]
    if missing:
        raise MissingCredentials(
            "Set " + " and ".join(missing) + " in .env and restart the report server."
        )


def _snippets(raw: object) -> list[dict]:
    rows: list = []
    if isinstance(raw, dict):
        if "error" in raw and not raw.get("results"):
            raise RuntimeError("search failed")
        found = raw.get("results")
        if isinstance(found, list):
            rows = found
    elif isinstance(raw, list):
        rows = raw
    clean = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        url = str(row.get("url") or "")
        if not url.startswith(("http://", "https://")):
            url = ""
        clean.append(
            {
                "title": str(row.get("title") or url or "Source")[:200],
                "url": url,
                "content": str(row.get("content") or "")[:1200],
            }
        )
    return clean[:5]


def _message_text(message: object) -> str:
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                parts.append(str(block.get("text") or ""))
        return "\n".join(part for part in parts if part).strip()
    return str(content).strip()


def analyze_flag(
    ticker: str,
    quarter: str,
    *,
    search_factory: Callable[..., object] | None = None,
    model_factory: Callable[..., object] | None = None,
) -> dict:
    """Search, then ask the chat model for a landmine conclusion.

    The returned dict has ``conclusion`` and ``sources``. It does not contain
    either API key.
    """
    _require_keys()
    query = search_query(ticker, quarter)
    search = (search_factory or TavilySearch)(max_results=5, topic="news", include_answer=False)
    model = (model_factory or ChatOpenAI)(model=_MODEL, temperature=0)

    def _conclude(inputs: dict) -> dict:
        raw = search.invoke({"query": inputs["query"]})
        snippets = _snippets(raw)
        message = model.invoke([HumanMessage(content=conclusion_prompt(ticker, quarter, snippets))])
        return {
            "conclusion": _message_text(message),
            "sources": [{"title": item["title"], "url": item["url"]} for item in snippets if item["url"]],
        }

    return RunnableLambda(_conclude).invoke({"query": query})


def analyze_goldmine(
    ticker: str,
    quarter: str,
    *,
    search_factory: Callable[..., object] | None = None,
    model_factory: Callable[..., object] | None = None,
) -> dict:
    """Search, then ask the chat model for a Gold or Landmine conclusion.

    The returned dict has ``conclusion`` and ``sources``. It does not contain
    either API key.
    """
    _require_keys()
    query = goldmine_search_query(ticker, quarter)
    search = (search_factory or TavilySearch)(max_results=5, topic="news", include_answer=False)
    model = (model_factory or ChatOpenAI)(model=_MODEL, temperature=0)

    def _conclude(inputs: dict) -> dict:
        raw = search.invoke({"query": inputs["query"]})
        snippets = _snippets(raw)
        message = model.invoke(
            [HumanMessage(content=goldmine_conclusion_prompt(ticker, quarter, snippets))]
        )
        return {
            "conclusion": _message_text(message),
            "sources": [{"title": item["title"], "url": item["url"]} for item in snippets if item["url"]],
        }

    return RunnableLambda(_conclude).invoke({"query": query})


def analyze_request(body: dict, cache: dict[tuple[str, str], dict]) -> tuple[int, dict]:
    """Validate one Analyze call. Errors name the problem, not a secret."""
    ticker = str(body.get("ticker", "")).upper().strip()
    quarter = str(body.get("quarter", "")).upper().strip()
    if not _TICKER.fullmatch(ticker):
        return 400, {"error": "Ticker is not a symbol."}
    if not _QUARTER.fullmatch(quarter):
        return 400, {"error": "Quarter must look like 2026Q3."}
    key = (ticker, quarter)
    if key not in cache:
        try:
            cache[key] = analyze_flag(ticker, quarter)
        except MissingCredentials as exc:
            return 400, {"error": str(exc)}
        except Exception:
            return 502, {"error": "The search did not finish. Check the keys in .env and try again."}
    saved = cache[key]
    return 200, {"conclusion": saved["conclusion"], "sources": saved["sources"]}


def analyze_goldmine_request(body: dict, cache: dict[tuple[str, str], dict]) -> tuple[int, dict]:
    """Validate one goldmine Analyze call. Errors name the problem, not a secret."""
    ticker = str(body.get("ticker", "")).upper().strip()
    quarter = str(body.get("quarter", "")).upper().strip()
    if not _TICKER.fullmatch(ticker):
        return 400, {"error": "Ticker is not a symbol."}
    if not _QUARTER.fullmatch(quarter):
        return 400, {"error": "Quarter must look like 2026Q3."}
    key = (ticker, quarter)
    if key not in cache:
        try:
            cache[key] = analyze_goldmine(ticker, quarter)
        except MissingCredentials as exc:
            return 400, {"error": str(exc)}
        except Exception:
            return 502, {"error": "The search did not finish. Check the keys in .env and try again."}
    saved = cache[key]
    return 200, {"conclusion": saved["conclusion"], "sources": saved["sources"]}
