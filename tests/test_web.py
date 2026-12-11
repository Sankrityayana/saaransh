# Tests for saaransh.web.
import io

import pytest
from fastapi.testclient import TestClient

from saaransh import web


@pytest.fixture
def client():
    web._hits.clear()
    return TestClient(web.app)


@pytest.fixture
def stubbed(monkeypatch):
    """Replace the task functions; return what was asked of them."""
    seen = {}

    def run(name, value):
        def inner(*args, **kwargs):
            seen[name] = (args, kwargs)
            return value
        return inner

    monkeypatch.setattr(web, "summarise", run("summarise", "a summary"))
    monkeypatch.setattr(web, "answer", run("answer", "an answer"))
    monkeypatch.setattr(web, "extract", run("extract", {"amount": 124500}))
    monkeypatch.setattr(web, "classify", run("classify", "invoice"))
    return seen


def upload(client, name="doc.txt", data=b"hello", **form):
    return client.post(
        "/analyze",
        files={"file": (name, io.BytesIO(data), "text/plain")},
        data=form or {"task": "summarise"},
    )


def test_health(client):
    body = client.get("/health").json()
    assert body["ok"] is True
    assert "version" in body


def test_index_is_served(client):
    res = client.get("/")
    assert res.status_code == 200
    assert "saaransh" in res.text
    assert "build" in res.text


def test_summarise_round_trip(client, stubbed):
    res = upload(client)
    assert res.status_code == 200
    assert res.json()["result"] == "a summary"


def test_ask_requires_a_question(client, stubbed):
    res = upload(client, task="ask")
    assert res.status_code == 400
    assert "question is required" in res.json()["error"]


def test_ask_passes_the_question(client, stubbed):
    upload(client, task="ask", question="how much?")
    assert stubbed["answer"][0][1] == "how much?"


def test_extract_parses_fields(client, stubbed):
    res = upload(client, task="extract", fields='{"amount": "number"}')
    assert res.json()["result"] == {"amount": 124500}
    assert stubbed["extract"][0][1] == {"amount": "number"}


def test_extract_rejects_bad_json(client, stubbed):
    res = upload(client, task="extract", fields="{nope")
    assert res.status_code == 400
    assert "not valid JSON" in res.json()["error"]


def test_classify_splits_labels(client, stubbed):
    upload(client, task="classify", labels="invoice, contract")
    assert stubbed["classify"][0][1] == ["invoice", "contract"]


def test_unknown_task_is_rejected(client, stubbed):
    res = upload(client, task="destroy")
    assert res.status_code == 400
    assert "task must be one of" in res.json()["error"]


@pytest.mark.parametrize("name", ["evil.exe", "shell.sh", "noext"])
def test_bad_extension_is_rejected(client, stubbed, name):
    res = upload(client, name=name)
    assert res.status_code == 400
    assert "unsupported file type" in res.json()["error"]


def test_oversized_upload_is_stopped(client, stubbed, monkeypatch):
    monkeypatch.setattr(web, "MAX_FILE_BYTES", 1024)
    res = upload(client, data=b"x" * 4096)
    assert res.status_code == 400
    assert "larger than" in res.json()["error"]


def test_client_filename_is_not_used(client, stubbed, monkeypatch):
    """A traversal attempt in the filename must never reach the filesystem."""
    seen = {}
    monkeypatch.setattr(web, "read_document", lambda p: seen.update(path=p) or _fake_doc())
    res = upload(client, name="../../etc/passwd.txt")
    assert res.status_code == 200
    assert ".." not in str(seen["path"])
    assert seen["path"].name.startswith("upload")


def _fake_doc():
    from pathlib import Path

    from saaransh.ingest import Document
    return Document(Path("x"), "hello", 1, 0, False)


def test_temp_files_are_removed(client, stubbed, monkeypatch):
    import tempfile
    from pathlib import Path

    made = []
    real = tempfile.mkdtemp

    def spy(*args, **kwargs):
        path = real(*args, **kwargs)
        made.append(Path(path))
        return path

    monkeypatch.setattr(web.tempfile, "mkdtemp", spy)
    upload(client)
    assert made and all(not p.exists() for p in made)


def test_validation_error_uses_the_error_key(client):
    """FastAPI's 422 body is {"detail": [...]}; the page reads .error."""
    res = client.post("/analyze", data={"task": "summarise"})
    assert res.status_code == 422
    assert "error" in res.json()
    assert "detail" not in res.json()


def test_empty_upload_says_so(client, stubbed):
    res = upload(client, data=b"")
    assert res.status_code == 400
    assert res.json()["error"] == "the uploaded file is empty"   # no temp name leaked


def test_security_headers(client):
    headers = client.get("/").headers
    assert headers["x-content-type-options"] == "nosniff"
    assert headers["x-frame-options"] == "DENY"
    assert headers["referrer-policy"] == "no-referrer"
    assert "default-src 'self'" in headers["content-security-policy"]


def test_rate_limit(client, stubbed):
    for _ in range(web.RATE_LIMIT):
        assert upload(client).status_code == 200
    res = upload(client)
    assert res.status_code == 429


def test_model_failure_does_not_leak_detail(client, monkeypatch):
    from saaransh.llm import LLMError

    def boom(*args, **kwargs):
        raise LLMError("provider said: secret internals")

    monkeypatch.setattr(web, "summarise", boom)
    res = upload(client)
    assert res.status_code == 502
    assert res.json()["error"] == "the model call failed"
