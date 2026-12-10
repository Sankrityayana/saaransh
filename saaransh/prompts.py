# Prompt helpers shared by the task modules.
from __future__ import annotations

import secrets


def wrap(text: str) -> str:
    # random marker the document cannot guess, and cannot contain
    token = f"<<{secrets.token_hex(8)}>>"
    return f"{token}\n{text.replace(token, '')}\n{token}"
