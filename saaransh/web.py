# Web layer: upload one document, get one analysis back.
from __future__ import annotations

import json
import logging
import secrets
import shutil
import tempfile
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response

from . import __version__
from .classifier import ClassifyError, classify
from .extractor import ExtractError, extract
from .ingest import MAX_FILE_BYTES, Document, IngestError, read_document
from .llm import LLMError
from .qa import answer
from .summarizer import summarise

log = logging.getLogger(__name__)

RATE_LIMIT = 10                  # requests per client
RATE_WINDOW = 60                 # seconds
ALLOWED_SUFFIXES = (".pdf", ".docx", ".txt")
TASKS = ("summarise", "ask", "extract", "classify")
STATIC = Path(__file__).parent / "static" / "index.html"

app = FastAPI(title="saaransh", version=__version__,
              docs_url=None, redoc_url=None, openapi_url=None)
_hits: dict[str, deque] = defaultdict(deque)


@app.exception_handler(HTTPException)
def _http_error(request: Request, exc: HTTPException) -> JSONResponse:
    # one error shape everywhere: the page reads `error`, never `detail`
    return JSONResponse({"error": exc.detail}, status_code=exc.status_code)


@app.exception_handler(RequestValidationError)
def _validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
    # FastAPI's 422 body is {"detail": [...]}; the page expects {"error": ...}
    missing = [e["loc"][-1] for e in exc.errors() if e.get("type") == "missing"]
    message = f"missing field: {', '.join(missing)}" if missing else "invalid request"
    return JSONResponse({"error": message}, status_code=422)


@app.middleware("http")
async def _security_headers(request: Request, call_next):
    # defence in depth: the page renders model output, so restrict what it can load
    response = await call_next(request)
    response.headers.setdefault("Content-Security-Policy",
                                "default-src 'self'; script-src 'self' 'unsafe-inline'; "
                                "style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
                                "frame-ancestors 'none'; base-uri 'none'; form-action 'self'")
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    return response


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC)


@app.get("/health")
def health() -> dict:
    return {"ok": True, "version": __version__}


@app.post("/analyze")
def analyze(
    request: Request,
    file: Annotated[UploadFile, File()],
    task: Annotated[str, Form()] = "summarise",
    question: Annotated[str, Form()] = "",
    fields: Annotated[str, Form()] = "",
    labels: Annotated[str, Form()] = "",
) -> Response:
    _rate_limit(request)
    if task not in TASKS:
        raise HTTPException(400, f"task must be one of {TASKS}")

    workdir = Path(tempfile.mkdtemp(prefix="saaransh-"))
    try:
        path = _save(file, workdir)
        doc = read_document(path)
        return {"result": _run(task, doc, question, fields, labels)}
    except (IngestError, ExtractError, ClassifyError) as exc:
        log.info("%s rejected: %s", task, exc)
        return JSONResponse({"error": str(exc)}, status_code=400)
    except LLMError as exc:
        log.warning("%s failed: %s", task, exc)        # detail stays in the log
        return JSONResponse({"error": "the model call failed"}, status_code=502)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)     # temp files never outlive the request


def _save(upload: UploadFile, workdir: Path) -> Path:
    # the client's filename is never used; only its suffix, after an allowlist check
    suffix = Path(upload.filename or "").suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise IngestError(f"unsupported file type {suffix!r}; use .pdf, .docx or .txt")

    path = workdir / f"upload{secrets.token_hex(8)}{suffix}"
    written = 0
    with path.open("wb") as out:
        while chunk := upload.file.read(64 * 1024):
            written += len(chunk)
            if written > MAX_FILE_BYTES:
                raise IngestError(f"file is larger than {MAX_FILE_BYTES / 2**20:.1f} MiB")
            out.write(chunk)
    if written == 0:
        raise IngestError("the uploaded file is empty")
    return path


def _run(task: str, doc: Document, question: str, fields: str, labels: str) -> object:
    if task == "summarise":
        return summarise(doc)
    if task == "ask":
        if not question.strip():
            raise IngestError("question is required for task=ask")
        return answer(doc, question)
    if task == "extract":
        try:
            schema = json.loads(fields or "{}")
        except json.JSONDecodeError as exc:
            raise ExtractError(f"fields is not valid JSON: {exc.msg}") from exc
        return extract(doc, schema)
    parsed = [label.strip() for label in labels.split(",") if label.strip()]
    return classify(doc, parsed)


def _rate_limit(request: Request) -> None:
    # in-memory, per client: a public endpoint spends real money per request
    key = request.client.host if request.client else "unknown"
    now = time.monotonic()
    hits = _hits[key]
    while hits and now - hits[0] > RATE_WINDOW:
        hits.popleft()
    if len(hits) >= RATE_LIMIT:
        raise HTTPException(429, "too many requests, slow down")
    hits.append(now)
    if len(_hits) > 10_000:                            # keep the map bounded
        for stale in [k for k, v in _hits.items() if not v]:
            _hits.pop(stale, None)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)       # local only until you expose it deliberately
