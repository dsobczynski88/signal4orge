"""The Analyze pipeline searches, then asks the chat model. Keys stay out of the result."""

import json

import pytest

from research.agents.pipeline import (
    MissingCredentials,
    analyze_flag,
    analyze_goldmine,
    analyze_goldmine_request,
    analyze_request,
    conclusion_prompt,
    goldmine_conclusion_prompt,
    goldmine_search_query,
    search_query,
)


def test_search_query_names_the_flag_and_the_model():
    text = search_query("AAA", "2026Q4")
    assert "AAA" in text
    assert "2026Q4" in text
    assert "FLAGGED" in text
    assert "worst 10%" in text


def test_analyze_sends_snippets_to_the_model_and_hides_keys(monkeypatch):
    monkeypatch.setattr("research.agents.pipeline._load_env", lambda: None)
    monkeypatch.setenv("TAVILY_API_KEY", "test-tavily-secret")
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-secret")
    seen = {}

    class FakeSearch:
        def __init__(self, **kwargs):
            seen["search"] = kwargs

        def invoke(self, payload):
            seen["query"] = payload["query"]
            return {
                "results": [
                    {
                        "title": "Debt rose",
                        "url": "https://example.com/aaa",
                        "content": "The company added debt in the quarter.",
                    }
                ]
            }

    class FakeModel:
        def __init__(self, **kwargs):
            seen["model"] = kwargs

        def invoke(self, messages):
            seen["prompt"] = messages[0].content
            return type("Reply", (), {"content": "Unlikely. The debt note is thin."})()

    result = analyze_flag("AAA", "2026Q4", search_factory=FakeSearch, model_factory=FakeModel)
    assert result["conclusion"].startswith("Unlikely")
    assert result["sources"] == [{"title": "Debt rose", "url": "https://example.com/aaa"}]
    assert "FLAGGED" in seen["prompt"]
    assert "The company added debt" in seen["prompt"]
    assert "AAA" in seen["query"]
    blob = json.dumps(result)
    assert "test-tavily-secret" not in blob
    assert "test-openai-secret" not in blob
    assert seen["model"]["model"] == "gpt-4o-mini"


def test_prompt_still_asks_for_a_decision_when_search_is_empty():
    text = conclusion_prompt("AAA", "2026Q4", [])
    assert "No search results." in text
    assert "FLAGGED" in text


def test_missing_key_names_the_variable_and_not_the_other_secret(monkeypatch):
    monkeypatch.setattr("research.agents.pipeline._load_env", lambda: None)
    monkeypatch.setenv("TAVILY_API_KEY", "test-tavily-secret")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(MissingCredentials) as caught:
        analyze_flag("AAA", "2026Q4")
    message = str(caught.value)
    assert "OPENAI_API_KEY" in message
    assert "test-tavily-secret" not in message


def test_curl_post_keeps_the_key_off_the_command_line(monkeypatch):
    seen = {}

    def fake_run(command, input, capture_output, check):
        seen["command"] = command
        seen["input"] = input
        return type("Result", (), {"returncode": 0, "stdout": b'{"ok": true}', "stderr": b""})()

    monkeypatch.setattr("research.agents.pipeline.subprocess.run", fake_run)
    monkeypatch.setattr("research.agents.pipeline.shutil.which", lambda name: "curl.exe")
    from research.agents.pipeline import _curl_post

    _curl_post("https://example.com/search", {"Authorization": "Bearer secret-key"}, {"q": "hi"})
    assert "secret-key" not in " ".join(seen["command"])
    assert b"secret-key" in seen["input"]


def test_request_caches_and_rejects_a_bad_ticker(monkeypatch):
    monkeypatch.setattr("research.agents.pipeline._load_env", lambda: None)
    monkeypatch.setenv("TAVILY_API_KEY", "present")
    monkeypatch.setenv("OPENAI_API_KEY", "present")
    calls = {"n": 0}

    class FakeSearch:
        def __init__(self, **kwargs):
            pass

        def invoke(self, payload):
            calls["n"] += 1
            return {"results": [{"title": "Note", "url": "https://example.com/n", "content": "A filing."}]}

    class FakeModel:
        def __init__(self, **kwargs):
            pass

        def invoke(self, messages):
            return type("Reply", (), {"content": "Likely. The filing is late."})()

    monkeypatch.setattr("research.agents.pipeline.TavilySearch", FakeSearch)
    monkeypatch.setattr("research.agents.pipeline.ChatOpenAI", FakeModel)
    cache: dict = {}
    status, payload = analyze_request({"ticker": "aaa", "quarter": "2026q3"}, cache)
    assert status == 200
    assert payload["conclusion"].startswith("Likely")
    again, _ = analyze_request({"ticker": "AAA", "quarter": "2026Q3"}, cache)
    assert again == 200
    assert calls["n"] == 1
    bad, error = analyze_request({"ticker": "not a ticker", "quarter": "2026Q3"}, cache)
    assert bad == 400
    assert "present" not in error["error"]


def test_goldmine_search_query_names_growth_filings_and_the_flag():
    text = goldmine_search_query("AAA", "2026Q4")
    assert "AAA" in text
    assert "2026Q4" in text
    assert "filings" in text
    assert "growth" in text
    assert "financial condition" in text
    assert "flagged by the goldmine model" in text
    assert "worst 10%" not in text


def test_goldmine_prompt_asks_for_gold_or_landmine():
    text = goldmine_conclusion_prompt("AAA", "2026Q4", [])
    assert "No search results." in text
    assert "financial promise" in text
    assert "high growth potential" in text
    assert "Gold or Landmine" in text
    assert "worst 10%" not in text


def test_goldmine_analyze_sends_snippets_and_hides_keys(monkeypatch):
    monkeypatch.setattr("research.agents.pipeline._load_env", lambda: None)
    monkeypatch.setenv("TAVILY_API_KEY", "test-tavily-secret")
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-secret")
    seen = {}

    class FakeSearch:
        def __init__(self, **kwargs):
            seen["search"] = kwargs

        def invoke(self, payload):
            seen["query"] = payload["query"]
            return {
                "results": [
                    {
                        "title": "Revenue rose",
                        "url": "https://example.com/aaa",
                        "content": "The company raised guidance after a strong quarter.",
                    }
                ]
            }

    class FakeModel:
        def __init__(self, **kwargs):
            seen["model"] = kwargs

        def invoke(self, messages):
            seen["prompt"] = messages[0].content
            return type("Reply", (), {"content": "Gold. Guidance and growth both improved."})()

    result = analyze_goldmine("AAA", "2026Q4", search_factory=FakeSearch, model_factory=FakeModel)
    assert result["conclusion"].startswith("Gold")
    assert result["sources"] == [{"title": "Revenue rose", "url": "https://example.com/aaa"}]
    assert "flagged by the goldmine model" in seen["prompt"]
    assert "The company raised guidance" in seen["prompt"]
    assert "AAA" in seen["query"]
    blob = json.dumps(result)
    assert "test-tavily-secret" not in blob
    assert "test-openai-secret" not in blob
    assert seen["model"]["model"] == "gpt-4o-mini"


def test_goldmine_request_caches_and_rejects_a_bad_ticker(monkeypatch):
    monkeypatch.setattr("research.agents.pipeline._load_env", lambda: None)
    monkeypatch.setenv("TAVILY_API_KEY", "present")
    monkeypatch.setenv("OPENAI_API_KEY", "present")
    calls = {"n": 0}

    class FakeSearch:
        def __init__(self, **kwargs):
            pass

        def invoke(self, payload):
            calls["n"] += 1
            return {"results": [{"title": "Note", "url": "https://example.com/n", "content": "A filing."}]}

    class FakeModel:
        def __init__(self, **kwargs):
            pass

        def invoke(self, messages):
            return type("Reply", (), {"content": "Landmine. The filing shows slowing growth."})()

    monkeypatch.setattr("research.agents.pipeline.TavilySearch", FakeSearch)
    monkeypatch.setattr("research.agents.pipeline.ChatOpenAI", FakeModel)
    cache: dict = {}
    status, payload = analyze_goldmine_request({"ticker": "aaa", "quarter": "2026q3"}, cache)
    assert status == 200
    assert payload["conclusion"].startswith("Landmine")
    again, _ = analyze_goldmine_request({"ticker": "AAA", "quarter": "2026Q3"}, cache)
    assert again == 200
    assert calls["n"] == 1
    bad, error = analyze_goldmine_request({"ticker": "not a ticker", "quarter": "2026Q3"}, cache)
    assert bad == 400
    assert "present" not in error["error"]
