# Tests for saaransh.llm.
import io
import json
import urllib.error
import urllib.request

import pytest

from saaransh.llm import MAX_TOKENS_CAP, LLMError, ask


@pytest.fixture
def mock(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "mock")


@pytest.fixture
def captured(monkeypatch):
    """Stand in for the provider and record the request body."""
    seen = {}

    def fake(req, timeout=None):
        seen["body"] = json.loads(req.data)
        return io.BytesIO(json.dumps({"choices": [{"message": {"content": "ok"}}]}).encode())

    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-real")
    monkeypatch.setattr(urllib.request, "urlopen", fake)
    return seen


def test_mock_returns_text(mock):
    assert ask("hello").startswith("[mock] 5 chars")


@pytest.mark.parametrize("prompt", ["", "   \n ", None])
def test_empty_prompt_is_rejected(mock, prompt):
    with pytest.raises(LLMError, match="non-empty"):
        ask(prompt)


@pytest.mark.parametrize("kwargs", [{"temperature": 9}, {"temperature": "hot"},
                                    {"max_tokens": 0}, {"max_tokens": -5},
                                    {"timeout": 0}, {"timeout": -1}])
def test_bad_parameters_are_rejected(mock, kwargs):
    with pytest.raises(LLMError):
        ask("hi", **kwargs)


def test_unknown_provider(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    with pytest.raises(LLMError, match="unknown"):
        ask("hi")


def test_missing_key(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "")
    with pytest.raises(LLMError, match="needs OPENAI_API_KEY"):
        ask("hi")


def test_request_body(captured):
    assert ask("hi") == "ok"
    body = captured["body"]
    assert [m["role"] for m in body["messages"]] == ["system", "user"]
    assert body["temperature"] == 0.0
    assert body["model"] == "gpt-4o-mini"


def test_max_tokens_is_clamped(captured):
    ask("hi", max_tokens=999_999)
    assert captured["body"]["max_tokens"] == MAX_TOKENS_CAP


@pytest.mark.parametrize("exc, fragment", [
    (TimeoutError(), "timed out"),
    (urllib.error.URLError("dns"), "cannot reach"),
])
def test_transport_failures(monkeypatch, exc, fragment):
    def boom(req, timeout=None):
        raise exc

    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-real")
    monkeypatch.setattr(urllib.request, "urlopen", boom)
    with pytest.raises(LLMError, match=fragment):
        ask("hi")


@pytest.mark.parametrize("payload, fragment", [
    (b"<html>", "not JSON"),
    (b'{"id":1}', "unexpected shape"),
])
def test_bad_responses(monkeypatch, payload, fragment):
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-real")
    monkeypatch.setattr(urllib.request, "urlopen",
                        lambda req, timeout=None: io.BytesIO(payload))
    with pytest.raises(LLMError, match=fragment):
        ask("hi")


def test_http_error_reports_status(monkeypatch):
    def boom(req, timeout=None):
        raise urllib.error.HTTPError("u", 429, "Too Many", {}, io.BytesIO(b'{"e":"rate"}'))

    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-real")
    monkeypatch.setattr(urllib.request, "urlopen", boom)
    with pytest.raises(LLMError, match="HTTP 429"):
        ask("hi")


def test_key_is_redacted_in_errors(monkeypatch):
    secret = "sk_" + "live_" + "0" * 12

    def boom(req, timeout=None):
        raise urllib.error.HTTPError("u", 401, "Unauthorized", {},
                                     io.BytesIO(f'{{"e":"{secret}"}}'.encode()))

    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", secret)
    monkeypatch.setattr(urllib.request, "urlopen", boom)
    with pytest.raises(LLMError) as info:
        ask("hi")
    assert secret not in str(info.value)
