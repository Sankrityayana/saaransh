"""Run every check that can be run without an API key. Exit 1 on any failure."""
from __future__ import annotations

import io
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent
rows: list[tuple[str, bool, str]] = []


def record(name: str, ok: bool, detail: str = "") -> None:
    rows.append((name, ok, detail))


def run(cmd: list[str]) -> tuple[int, str]:
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=False)
    return p.returncode, (p.stdout + p.stderr).strip()


def check_tooling() -> None:
    code, out = run([sys.executable, "-m", "ruff", "check", "saaransh", "tests", "verify.py"])
    record("ruff clean", code == 0, out.splitlines()[-1] if out else "")

    code, out = run([sys.executable, "-m", "pytest", "-q"])
    m = re.search(r"(\d+) passed", out)
    record("pytest", code == 0, f"{m.group(1)} passed" if m else out[-120:])


def check_imports() -> None:
    mods = ["ingest", "llm", "chunker", "checks", "summarizer", "qa",
            "extractor", "classifier", "cli", "web"]
    try:
        for m in mods:
            __import__(f"saaransh.{m}")
        record("all modules import", True, f"{len(mods)} modules")
    except Exception as exc:  # noqa: BLE001 - report any import failure as a check result
        record("all modules import", False, str(exc))


def check_rules() -> None:
    import ast

    files = sorted((ROOT / "saaransh").glob("*.py"))
    src = {f.name: f.read_text() for f in files}
    alltext = "\n".join(src.values())

    doc = []
    for f in files:
        for n in ast.walk(ast.parse(src[f.name])):
            if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef)) and ast.get_docstring(n, clean=False):
                doc.append(f"{f.name}:{getattr(n, 'lineno', '?')}")
    record("no docstrings", not doc, ", ".join(doc))

    lib = "\n".join(v for k, v in src.items() if k != "cli.py")
    record("no print() outside cli.py", "print(" not in lib)
    record("no bare except", not re.search(r"except\s*:", alltext))
    record("no TODO/FIXME", not re.search(r"TODO|FIXME|XXX", alltext))
    record("no commented-out code",
           not re.search(r"#\s*(import |from |def |return |if |for |while )", alltext))
    record("no secrets", not re.search(r"sk_[A-Za-z0-9]{12,}|password\s*=", alltext))
    record("no eval/exec/shell/pickle",
           not re.search(r"\beval\(|\bexec\(|shell=True|pickle|os\.system|subprocess", alltext))
    record("http only for localhost",
           all(h == "localhost" for h in re.findall(r"http://([^/:]+)", alltext)))

    untyped = []
    for f in files:
        for n in ast.walk(ast.parse(src[f.name])):
            if isinstance(n, ast.FunctionDef):
                miss = [a.arg for a in n.args.args if a.annotation is None]
                if n.returns is None or miss:
                    untyped.append(f"{f.name}:{n.name}")
    record("typed signatures", not untyped, ", ".join(untyped))

    caps = {f.name: re.findall(r"^[A-Z_]+ = ", src[f.name], re.MULTILINE) for f in files}
    required = ("ingest.py", "chunker.py", "llm.py", "qa.py", "summarizer.py",
                "extractor.py", "classifier.py", "web.py")
    missing = [m for m in required if not caps[m]]
    record("caps in every input module", not missing, ", ".join(missing))


def check_deps() -> None:
    import importlib.metadata as md

    drift = []
    for line in (ROOT / "requirements.txt").read_text().splitlines():
        if not line.strip():
            continue
        name, _, want = line.partition("==")
        try:
            have = md.version(name)
        except md.PackageNotFoundError:
            continue                        # absent here, not a version mismatch
        if want and have != want:
            drift.append(f"{name} {want}!={have}")
    record("requirements match installed", not drift, "; ".join(drift))

    record(".env.example documents settings",
           "LLM_PROVIDER" in (ROOT / ".env.example").read_text())


def check_cli() -> None:
    os.environ["LLM_PROVIDER"] = "mock"
    code, out = run([sys.executable, "-m", "saaransh.cli", "--version"])
    record("cli --version", code == 0 and "saaransh" in out, out)

    pdf = ROOT / "data" / "_verify.pdf"
    pdf.parent.mkdir(exist_ok=True)
    import pymupdf
    d = pymupdf.open(); d.new_page().insert_text((72, 100), "Invoice INV-1 for Rs 1,24,500."); d.save(pdf); d.close()

    for args, want in [
        (["summarise", str(pdf)], 0),
        (["ask", str(pdf), "-q", "amount?"], 0),
        (["extract", str(pdf), "--fields", '{"amount":"number"}'], 1),
        (["classify", str(pdf), "--labels", "invoice,contract"], 1),
        (["summarise", str(pdf) + ".missing"], 1),
    ]:
        code, out = run([sys.executable, "-m", "saaransh.cli", *args])
        record(f"cli {' '.join(args[:1])} exit {want}", code == want, out.splitlines()[0][:60] if out else "")
    pdf.unlink(missing_ok=True)


def check_web() -> None:
    from fastapi.testclient import TestClient

    from saaransh import web
    web._hits.clear()
    client = TestClient(web.app)

    record("web /health", client.get("/health").json().get("ok") is True)
    record("web / serves the page", "saaransh" in client.get("/").text)

    pdf = io.BytesIO()
    import pymupdf
    d = pymupdf.open(); d.new_page().insert_text((72, 100), "Invoice INV-1."); d.save(pdf); d.close()
    pdf.seek(0)

    shapes = set()
    for task, form in [("summarise", {}), ("ask", {"question": "x"}),
                       ("extract", {"fields": '{"a":"string"}'}),
                       ("classify", {"labels": "invoice,contract"}), ("bogus", {})]:
        pdf.seek(0)
        r = client.post("/analyze", files={"file": ("d.pdf", pdf, "application/pdf")},
                        data={"task": task, **form})
        body = r.json()
        shapes.add("error" if "error" in body else "result")
        if task == "bogus":
            record("web rejects unknown task", r.status_code == 400 and "error" in body)
    record("web error shape is always {error}", shapes <= {"error", "result"}, str(shapes))

    web._hits.clear()
    pdf.seek(0)
    r = client.post("/analyze", files={"file": ("../../etc/passwd.pdf", pdf, "application/pdf")},
                    data={"task": "summarise"})
    record("web ignores client filename", r.status_code == 200)

    web._hits.clear()
    r = client.post("/analyze", data={"task": "summarise"})
    record("web 422 uses the error key", "error" in r.json() and "detail" not in r.json())

    web._hits.clear()
    r = client.post("/analyze", files={"file": ("a.pdf", io.BytesIO(b""), "application/pdf")},
                    data={"task": "summarise"})
    record("web empty upload message", "empty" in r.json().get("error", ""))

    headers = client.get("/").headers
    record("web security headers",
           headers.get("x-content-type-options") == "nosniff"
           and headers.get("x-frame-options") == "DENY"
           and "default-src" in headers.get("content-security-policy", ""))

    web._hits.clear()
    for _ in range(web.RATE_LIMIT + 1):
        pdf.seek(0)
        last = client.post("/analyze", files={"file": ("d.pdf", pdf, "application/pdf")},
                           data={"task": "summarise"})
    record("web rate limits", last.status_code == 429)


def check_packaging() -> None:
    import tomllib

    meta = tomllib.loads((ROOT / "pyproject.toml").read_text())
    project = meta.get("project", {})
    record("pyproject parses", bool(project))
    record("console script declared",
           project.get("scripts", {}).get("saaransh") == "saaransh.cli:main")
    record("version is dynamic",
           meta.get("tool", {}).get("setuptools", {}).get("dynamic", {}).get("version")
           == {"attr": "saaransh.__version__"})
    record("static page is package data",
           "static/*.html" in meta.get("tool", {}).get("setuptools", {})
           .get("package-data", {}).get("saaransh", []))

    import saaransh
    page = Path(saaransh.__file__).parent / "static" / "index.html"
    record("static page ships with the package", page.is_file())


def check_page() -> None:
    html = (ROOT / "saaransh" / "static" / "index.html").read_text()
    record("page never assigns innerHTML", not re.search(r"\.innerHTML\s*=", html))
    record("page has a build stamp", "build" in html and "stamp" in html)

    script = ROOT / "_page_check.js"
    script.write_text(PAGE_JS.replace("__HTML__", str(ROOT / "saaransh/static/index.html")))
    _, out = run(["node", str(script)])
    script.unlink(missing_ok=True)
    try:
        data = json.loads(out.splitlines()[-1])
    except (json.JSONDecodeError, IndexError):
        record("page renders without console errors", False, out[-100:])
        return
    record("page: no console errors", not data["consoleErrors"], str(data["consoleErrors"])[:60])
    record("page: no horizontal overflow", not data["horizontalOverflow"])
    record("page: task swap works", data["extractInputAppears"])


PAGE_JS = r"""
const puppeteer = require('puppeteer-core');
(async () => {
  const b = await puppeteer.launch({ executablePath: process.env.PUPPETEER_EXECUTABLE_PATH || '/usr/local/bin/chromium',
    args: ['--no-sandbox', '--disable-gpu'] });
  const p = await b.newPage();
  const errors = [];
  p.on('console', m => { if (m.type() === 'error') errors.push(m.text()); });
  p.on('pageerror', e => errors.push('pageerror: ' + e.message));
  await p.setViewport({ width: 390, height: 844, isMobile: true, hasTouch: true });
  await p.goto('file://__HTML__', { waitUntil: 'load' });
  await new Promise(r => setTimeout(r, 250));
  await p.select('#task', 'extract');
  await new Promise(r => setTimeout(r, 100));
  const has = await p.$('#fields') !== null;
  const over = await p.evaluate(() => document.documentElement.scrollWidth > window.innerWidth);
  console.log(JSON.stringify({ consoleErrors: errors, extractInputAppears: has, horizontalOverflow: over }));
  await b.close();
})();
"""


def main() -> int:
    for check in (check_tooling, check_imports, check_rules, check_deps,
                  check_cli, check_web, check_packaging, check_page):
        try:
            check()
        except Exception as exc:  # noqa: BLE001 - a crashing check is a failed check
            record(f"{check.__name__} crashed", False, f"{type(exc).__name__}: {exc}")

    width = max(len(n) for n, _, _ in rows)
    for name, ok, detail in rows:
        print(f"{'PASS' if ok else 'FAIL'}  {name:<{width}}  {detail[:70]}")
    failed = [n for n, ok, _ in rows if not ok]
    print(f"\n{len(rows) - len(failed)}/{len(rows)} passed")
    if failed:
        print("failed: " + ", ".join(failed))
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
