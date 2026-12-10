# the model layer: one prompt in, one reply out, any provider.
from __future__ import annotations

import json
import logging
import os
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import NamedTuple

log = logging.getLogger(__name__)

MAX_PROMPT_CHARS = 400_000          # ~ 100k tokens
MAX_TOKENS_CAP = 8_192              # bound the reply and the bill
USER_AGENT = "saaransh/0.1"


class LLMError(RuntimeError):
    pass        # any failure talking to a model


class Provider(NamedTuple):
    url: str
    key_env: str | None             # None = local server, no key
    default_model: str


PROVIDERS = {
    "sarvam": Provider("https://api.sarvam.ai/v1/chat/completions", "SARVAM_API_KEY", "sarvam-105b"),
    "openai": Provider("https://api.openai.com/v1/chat/completions", "OPENAI_API_KEY", "gpt-4o-mini"),
    "ollama": Provider("http://localhost:11434/v1/chat/completions", None, "llama3.2"),
}


def load_env(path: str | Path = ".env") -> None:
    # copy KEY=VALUE lines into os.environ; real env vars win. Call once from cli/web.
    p = Path(path)
    if not p.is_file():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def ask(
        prompt: str,
        system: str = "You are a precise document analyst.",
        *,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        timeout: int = 120,
) -> str:
    # send one prompt to the configured provider; raise LLMError
    if not isinstance(prompt, str) or not prompt.strip():
        raise LLMError("prompt must be a non-empty string")
    if len(prompt) > MAX_PROMPT_CHARS:
        raise LLMError(f"prompt is {len(prompt):,} chars; limit is {MAX_PROMPT_CHARS:,}")
    if not isinstance(temperature, (int, float)) or not 0.0 <= temperature <= 2.0:
        raise LLMError("temperature must be a number between 0 and 2")
    if not isinstance(max_tokens, int) or max_tokens < 1:
        raise LLMError("max_tokens must be a positive integer")
    if not isinstance(timeout, (int, float)) or timeout <= 0:
        raise LLMError("timeout must be a positive number")

    name = os.getenv("LLM_PROVIDER", "mock").strip().lower()
    if name == "mock":
        return f"[mock] {len(prompt)} chars, system={system!r}, temp={temperature}"

    prov = PROVIDERS.get(name)
    if prov is None:
        raise LLMError(f"LLM_PROVIDER={name!r} is unknown; use one of {[*PROVIDERS, 'mock']}")

    model = (os.getenv("LLM_MODEL") or prov.default_model).strip()
    body = {
        "model": model,
        "temperature": temperature,
        "max_tokens": min(max_tokens, MAX_TOKENS_CAP),
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
    }
    req = urllib.request.Request(
        prov.url,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {_api_key(prov, name)}",
            "User-Agent": USER_AGENT,
        },
    )

    log.debug("ask provider=%s model=%s chars=%d", name, model, len(prompt))
    payload = _post(req, prov, name, timeout)

    try:
        return payload["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise LLMError(f"{name} returned an unexpected shape: {_redact(str(payload)[:300])}") from exc


def _api_key(prov: Provider, name: str) -> str:
    # read the key, or fail now instead of a confusing 401 later
    if prov.key_env is None:
        return "local"
    key = os.getenv(prov.key_env, "").strip()
    if not key:
        raise LLMError(f"{name} needs {prov.key_env}; set it in .env or your environment")
    return key


def _post(req: urllib.request.Request, prov: Provider, name: str, timeout: int) -> dict:
    # do the HTTP call and turn every failure into one clear LLMError

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.load(resp)
    except urllib.error.HTTPError as exc:
        detail = _redact(exc.read().decode("utf-8", "replace")[:400])
        raise LLMError(f"{name} returned HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise LLMError(f"cannot reach {name} at {prov.url}: {exc.reason}") from exc
    except TimeoutError as exc:
        raise LLMError(f"{name} timed out after {timeout}s") from exc
    except json.JSONDecodeError as exc:
        raise LLMError(f"{name} returned something that is not JSON") from exc


def _redact(text: str) -> str:
    # strip anything key-shaped before it reaches a log or an error message
    return re.sub(r"sk_[A-Za-z0-9_\-]{8,}", "sk_********", text)
