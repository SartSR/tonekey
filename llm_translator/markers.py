"""Hide parts the model must not change behind markers <x1/>, <x2/>… and restore them.

The model never sees the hidden parts, so it cannot change them
("pomoc@example.com" once came back as "допомога@example.com").
"""

from __future__ import annotations

import re

from .checks import _PROTECTED_RE

MARKER_RE = re.compile(r"<x(\d+)\s*/?>", re.IGNORECASE)
_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")


def mask(text: str, emails_only: bool = False) -> tuple[str, list[str]]:
    """Replace protected parts with markers; marker <xN/> stands for tokens[N - 1]."""
    if MARKER_RE.search(text):
        return text, []  # the user's own <x1/> would be mixed up with ours
    tokens: list[str] = []

    def marker(match: re.Match) -> str:
        token = match.group()
        if emails_only and not _EMAIL_RE.fullmatch(token):
            return token
        if token not in tokens:
            tokens.append(token)
        return f"<x{tokens.index(token) + 1}/>"

    return _PROTECTED_RE.sub(marker, text), tokens


def unmask(text: str, tokens: list[str]) -> str:
    def original(match: re.Match) -> str:
        n = int(match.group(1))
        return tokens[n - 1] if 1 <= n <= len(tokens) else match.group()

    return MARKER_RE.sub(original, text)
