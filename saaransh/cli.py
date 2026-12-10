# Command line: one document in, one result out.
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

from . import __version__
from .classifier import ClassifyError, classify
from .extractor import ExtractError, extract
from .ingest import Document, IngestError, read_document
from .llm import LLMError, load_env
from .qa import answer
from .summarizer import summarise

PROVIDERS = ["mock", "sarvam", "openai", "ollama"]


def main(argv: list[str] | None = None) -> int:
    # parse, load settings, run one command, report failure as a message
    args = _parse_args(argv)
    load_env()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    if args.provider:
        os.environ["LLM_PROVIDER"] = args.provider
    if args.model:
        os.environ["LLM_MODEL"] = args.model

    try:
        doc = read_document(args.file)
        print(_run(args, doc))
        return 0
    except (IngestError, LLMError, ExtractError, ClassifyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


def _run(args: argparse.Namespace, doc: Document) -> str:
    if args.command == "summarise":
        return summarise(doc, style=args.style)
    if args.command == "ask":
        return answer(doc, args.question)
    if args.command == "extract":
        return json.dumps(extract(doc, _fields(args)), indent=2, ensure_ascii=False)
    return classify(doc, _labels(args))


def _fields(args: argparse.Namespace) -> dict[str, str]:
    # schema comes from the command line or a file; both are untrusted input
    if args.fields:
        raw = args.fields
    else:
        try:
            raw = Path(args.fields_file).read_text(encoding="utf-8")
        except OSError as exc:
            raise ExtractError(f"cannot read {args.fields_file}: {exc.strerror}") from exc
    try:
        fields = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ExtractError(f"schema is not valid JSON: {exc.msg}") from exc
    if not isinstance(fields, dict):
        raise ExtractError("schema must be a JSON object of name -> type")
    return fields


def _labels(args: argparse.Namespace) -> list[str]:
    return [label.strip() for label in args.labels.split(",") if label.strip()]


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="saaransh", description="Document analysis with LLMs.")
    parser.add_argument("--version", action="version", version=f"saaransh {__version__}")
    parser.add_argument("--provider", choices=PROVIDERS, help="model backend")
    parser.add_argument("--model", help="model id override")
    parser.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("summarise", help="summarise a document")
    p.add_argument("file")
    p.add_argument("--style", default="bullet points", help="how the summary is written")

    p = sub.add_parser("ask", help="answer a question about a document")
    p.add_argument("file")
    p.add_argument("-q", "--question", required=True)

    p = sub.add_parser("extract", help="extract fields as JSON")
    p.add_argument("file")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--fields", help='JSON schema, e.g. {"amount": "number"}')
    group.add_argument("--fields-file", help="path to a JSON schema file")

    p = sub.add_parser("classify", help="pick one label for a document")
    p.add_argument("file")
    p.add_argument("--labels", required=True, help="comma separated, at least two")
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(main())
