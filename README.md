# saaransh

Document analysis with LLMs. A PDF, DOCX or TXT file goes in; a summary, an answer, structured
fields or a category comes out. The model backend is one config value: Sarvam, OpenAI, a local
Ollama model, or `mock` for offline work.

Built to answer one question honestly: **can the output be trusted?** Every capability either
cites its source or refuses to answer.

---

## What it does

| Capability | Command | Returns |
|---|---|---|
| Summarise | `saaransh summarise file.pdf` | prose summary; figures checked against the source |
| Ask | `saaransh ask file.pdf -q "..."` | answer plus a verbatim quote from the document |
| Extract | `saaransh extract file.pdf --fields '{"amount": "number"}'` | JSON with exactly those keys |
| Classify | `saaransh classify file.pdf --labels invoice,contract` | one of your labels |

Unsupported: images, charts, `.doc`, password-protected PDFs. Those are refused with a reason,
not silently ignored.

---

## Quickstart

```bash
pip install -e .            # or: pip install -r requirements.txt

cp .env.example .env        # then set LLM_PROVIDER and one key
saaransh --version
saaransh summarise data/sample.pdf
```

Providers:

| `LLM_PROVIDER` | Needs | Default model |
|---|---|---|
| `sarvam` | `SARVAM_API_KEY` | `sarvam-105b` |
| `openai` | `OPENAI_API_KEY` | `gpt-4o-mini` |
| `ollama` | a local server on `:11434` | `llama3.2` |
| `mock` | nothing | returns a stub; used for tests |

Web interface:

```bash
python -m saaransh.web        # http://127.0.0.1:8000
```

It binds to loopback only. Exposing it is a deliberate act, because every request spends real
money on a real API.

---

## Architecture

```
file.pdf ──▶ ingest ──▶ Document(text, pages, ocr_pages, truncated)
                          │
                          ▼
                       chunker ──▶ ["chunk", "chunk", ...]
                          │
                          ▼
        summarizer · qa · extractor · classifier
                          │
                          ▼
                        llm ──▶ sarvam / openai / ollama / mock
                          │
                    ┌─────┴─────┐
                    ▼           ▼
                  cli          web
```

Each layer imports only the layer below it. `ingest` and `llm` import nothing of the project;
the four task modules own prompts and never parse files; `cli` and `web` are thin doors, and
logic inside them is a bug.

| Module | Lines | Job |
|---|---|---|
| `ingest.py` | 203 | file → text, with every input bounded |
| `llm.py` | 136 | one prompt in, one reply out, any provider |
| `chunker.py` | 60 | overlapping splits on natural boundaries |
| `summarizer.py` | 107 | map-reduce summary, figures verified |
| `qa.py` | 121 | keyword retrieval, answer + verified quote |
| `extractor.py` | 146 | schema-validated JSON, one retry |
| `classifier.py` | 78 | forced choice from a label list |
| `cli.py` / `web.py` | 105 / 159 | thin entry points |

---

## Design decisions

**One dict of providers, not a class hierarchy.** Sarvam, OpenAI and Ollama all speak
OpenAI-compatible chat completions; they differ in a URL, a key variable and a model name.
A `BaseProvider` and three subclasses would be ~400 lines doing the same work and would hide
that fact.

**No LangChain, no LlamaIndex.** They wrap what these 1,142 lines already do. The pipeline is
readable end to end, and a bug shows up in a file you wrote rather than in a framework.

**Refusal beats a confident wrong answer.** `qa` will not return an answer unless it can quote
the passage it came from. `summarizer` and `extractor` check every figure against the source and
flag what they cannot verify.

**Every input is bounded.** 25 MiB per file, 300 pages, 560,000 characters, 200 chunks, 8,192
output tokens. Each limit exists to stop a specific failure, and each is a module constant so
tests can lower it instead of building a pathological input.

**Deferred deliberately.** Retries on 429, token accounting, embeddings, recursive reduce. Each
has a home later; none forces a redesign.

---

## Security

| Defended | How |
|---|---|
| Disguised files | extension allowlist **and** magic-byte check |
| Zip bombs | a DOCX's declared uncompressed size is summed before it is opened |
| Oversized uploads | size cap enforced while streaming, not after |
| Path traversal | the client filename is never used; only its suffix, after validation |
| Symlinks | refused at ingestion |
| Cost abuse | 10 requests/minute per client; loopback binding by default |
| Key leakage | keys come from env, are never logged, and are redacted from provider errors |
| Prompt injection | document text is wrapped in an unguessable per-call marker and declared data |
| Error leakage | provider detail goes to the log; the client sees `the model call failed` |
| XSS | JSON responses, `textContent` only, plus CSP and `nosniff` headers |

**Prompt injection is mitigated, not prevented.** No technique stops a model following text in
its input. What is prevented is the model *acting*: nothing in this pipeline takes an action
from model output, so the worst case is a bad summary — not a wrong transfer.

**Licensing:** PyMuPDF is AGPL-3.0. Fine for open source and personal use; commercial
distribution needs a licence from Artifex or a swap to `pypdf` (BSD).

---

## Limitations

- Images, charts and figure captions are ignored. OCR recovers text inside a scan, not data in a chart.
- PDF tables have no reliable structure. DOCX tables are flattened to `Cell | Cell`.
- Documents above ~280 pages are refused; `ingest.MAX_CHARS` and `chunker.MAX_CHUNKS` are matched deliberately.
- Retrieval is keyword-based. An answer living in a chunk outside the top 3 returns "not found".
- Repeated headers and footers are not stripped; they appear in every chunk.
- Figures are verified; invented *sentences* are not.
- No authentication. One instance, one user, one key.

---

## Checks

```bash
python verify.py            # 40 checks, no API key needed
pytest -q                   # 134 tests
```

`verify.py` covers lint, tests, imports, the project's own rules (no docstrings, no bare
`except`, caps everywhere, no secrets), dependency pins, every CLI command and exit code, the
web endpoints including traversal and rate limiting, packaging, and a headless browser pass for
console errors and mobile overflow.

**Not checked:** a real model call. Every test fakes the provider, so the model's actual output
quality is unproven — that is the honest gap, and the reason the next step is a real document
through the real pipeline.
