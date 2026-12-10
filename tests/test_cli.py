# Tests for saaransh.cli.
import json

import pytest

from saaransh import __version__, cli


@pytest.fixture
def doc_file(tmp_path):
    path = tmp_path / "doc.txt"
    path.write_text("Invoice INV-2024-0042 for Rs 1,24,500.", encoding="utf-8")
    return path


@pytest.fixture
def stubbed(monkeypatch):
    """Replace the four task functions so no model is called."""
    calls = {}

    def fake(name, result):
        def run(*args, **kwargs):
            calls[name] = (args, kwargs)
            return result
        return run

    monkeypatch.setattr(cli, "summarise", fake("summarise", "a summary"))
    monkeypatch.setattr(cli, "answer", fake("answer", "an answer"))
    monkeypatch.setattr(cli, "extract", fake("extract", {"amount": 124500}))
    monkeypatch.setattr(cli, "classify", fake("classify", "invoice"))
    return calls


def test_version(capsys):
    with pytest.raises(SystemExit) as info:
        cli.main(["--version"])
    assert info.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_summarise(capsys, doc_file, stubbed):
    assert cli.main(["summarise", str(doc_file)]) == 0
    assert "a summary" in capsys.readouterr().out


def test_summarise_passes_style(doc_file, stubbed):
    cli.main(["summarise", str(doc_file), "--style", "one paragraph"])
    assert stubbed["summarise"][1]["style"] == "one paragraph"


def test_ask(capsys, doc_file, stubbed):
    cli.main(["ask", str(doc_file), "-q", "what is the amount"])
    assert "an answer" in capsys.readouterr().out
    assert stubbed["answer"][0][1] == "what is the amount"


def test_extract_prints_json(capsys, doc_file, stubbed):
    cli.main(["extract", str(doc_file), "--fields", '{"amount": "number"}'])
    assert json.loads(capsys.readouterr().out) == {"amount": 124500}


def test_extract_schema_from_file(tmp_path, doc_file, stubbed):
    schema = tmp_path / "schema.json"
    schema.write_text('{"amount": "number"}', encoding="utf-8")
    assert cli.main(["extract", str(doc_file), "--fields-file", str(schema)]) == 0
    assert stubbed["extract"][0][1] == {"amount": "number"}


def test_extract_rejects_bad_json(capsys, doc_file, stubbed):
    assert cli.main(["extract", str(doc_file), "--fields", "{not json"]) == 1
    assert "not valid JSON" in capsys.readouterr().err


def test_extract_rejects_non_object(capsys, doc_file, stubbed):
    assert cli.main(["extract", str(doc_file), "--fields", '["a"]']) == 1
    assert "JSON object" in capsys.readouterr().err


def test_extract_reports_missing_schema_file(capsys, doc_file, stubbed):
    assert cli.main(["extract", str(doc_file), "--fields-file", "nope.json"]) == 1
    assert "cannot read" in capsys.readouterr().err


def test_classify(capsys, doc_file, stubbed):
    cli.main(["classify", str(doc_file), "--labels", "invoice, contract,report"])
    assert "invoice" in capsys.readouterr().out
    assert stubbed["classify"][0][1] == ["invoice", "contract", "report"]


def test_missing_file(capsys, tmp_path, stubbed):
    assert cli.main(["summarise", str(tmp_path / "nope.pdf")]) == 1
    assert "error:" in capsys.readouterr().err


def test_provider_flag_sets_env(monkeypatch, doc_file, stubbed):
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    cli.main(["--provider", "mock", "summarise", str(doc_file)])
    import os
    assert os.environ["LLM_PROVIDER"] == "mock"


def test_ask_requires_question(doc_file):
    with pytest.raises(SystemExit) as info:
        cli.main(["ask", str(doc_file)])
    assert info.value.code == 2
