"""Shared literal recognizers for source and PDG expressions."""

from __future__ import annotations

import re


_LITERAL_RE = re.compile(
    r"^\s*(?:"
    r'(?P<string>"(?:[^"\\]|\\.)*")'
    r"|(?P<number>-?(?:0x[0-9a-fA-F]+|\d+)(?:[uUlL]*))"
    r"|(?P<bool>true|false)"
    r"|(?P<null>nullptr|NULL|null)"
    r")\s*$"
)


def literal_text(text: str) -> str | None:
    """Return a normalized literal spelling, or ``None`` when unresolved."""

    return (text or "").strip() if _LITERAL_RE.match(text or "") else None
