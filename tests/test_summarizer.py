# Tests for saaransh.summarizer.
from pathlib import Path
from types import SimpleNamespace

import pytest

from saaransh.ingest import Document
from saaransh.summarizer import summarise


def make(text, truncated=False):
    return Document(Path("x.txt"), text, 1, 0, truncated)


@pytest.fixture
def fake_ask(monkeypatch):
    """Replace the model. Set `.replies`; inspect `.calls` afterwards."""
    calls, replies = [], []

    def ask(prompt, system=None, **kwargs):
        calls.append(prompt)
        return replies.pop(0) if replies else "fallback"

    monkeypatch.setattr("saaransh.summarizer.ask", ask)
    return SimpleNamespace(calls=calls, replies=replies)


def test_empty_document_is_not_sent_to_the_model(fake_ask):
    assert summarise(make("   ")).startswith("This document contains no readable text")
    assert fake_ask.calls == []


def test_short_document_uses_one_call(fake_ask):
    fake_ask.replies.append("Amount Rs 1,24,500.")
    out = summarise(make("Amount Rs 1,24,500 due in March."))
    assert "1,24,500" in out
    assert len(fake_ask.calls) == 1


def test_invented_figure_triggers_a_retry(fake_ask):
    fake_ask.replies.extend(["Amount Rs 1,42,500.", "Amount Rs 1,24,500."])
    out = summarise(make("Amount Rs 1,24,500 due in March."))
    assert "1,42,500" not in out
    assert len(fake_ask.calls) == 2


def test_persistent_invention_is_flagged(fake_ask):
    fake_ask.replies.extend(["Amount Rs 1,42,500.", "Amount Rs 1,42,500."])
    out = summarise(make("Amount Rs 1,24,500 due in March."))
    assert "[unverified figures: 142500]" in out


def test_truncated_document_is_noted(fake_ask):
    fake_ask.replies.append("Rs 1,24,500.")
    assert "truncated" in summarise(make("Rs 1,24,500", truncated=True))


def test_temperature_is_zero(fake_ask, monkeypatch):
    seen = []

    def ask(prompt, system=None, **kwargs):
        seen.append(kwargs.get("temperature"))
        return "Rs 1,24,500."

    monkeypatch.setattr("saaransh.summarizer.ask", ask)
    summarise(make("Rs 1,24,500"))
    assert seen == [0.0]


def test_oversized_document_is_refused(monkeypatch, fake_ask):
    big = make("para. " * 300_000)
    assert summarise(big).startswith("This document is too large")
