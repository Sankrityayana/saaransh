# Shared helpers: prompt delimiters and figure verification.
from __future__ import annotations

import re
import secrets


def wrap(text: str) -> str:
    # random marker the document cannot guess, and cannot contain
    token = f"<<{secrets.token_hex(8)}>>"
    return f"{token}\n{text.replace(token, '')}\n{token}"


def figures(text: str) -> set[str]:
    # amounts, IDs and dates; small counts are noise
    out: set[str] = set()
    for token in re.findall(r"\d[\d,.]*\d|\d", text):
        clean = token.replace(",", "").rstrip(".")
        if len(clean) >= 4 or "," in token or "." in token:
            out.add(clean)
    return out


def unverified(claimed: str, source: str) -> set[str]:
    return figures(claimed) - figures(source)
