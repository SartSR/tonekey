"""Split a text into sentences, so that only new or changed ones have to be translated."""

from __future__ import annotations

import re

from .checks import _PROTECTED_RE

# A line break, or the end of a sentence (with closing quotes or brackets) before a space.
_BOUNDARY_RE = re.compile(r"\s*\n\s*|(?P<mark>[.!?…]+)[\"'”»)\]]*(?P<space>[^\S\n]+)")
_LAST_WORD_RE = re.compile(r"[^\W_]+$")
_LIST_NUMBER_RE = re.compile(r"(?:^|\n)\s*\d{1,3}$")
# A period after these does not end a sentence. Single letters (initials, "т. д.") are handled in split().
_ABBREVIATIONS = {
    "mr", "mrs", "ms", "dr", "prof", "vs", "approx", "inc", "st",
    "np", "tzn", "tj", "ul", "al", "nr", "godz", "inż", "mgr", "pt", "św", "wg", "tys", "mln",
    "напр", "ін", "див", "вул", "просп", "буд", "кв", "ст", "грн", "тис", "млн", "млрд", "хв", "год", "проф", "ім",
}  # fmt: skip


def split(text: str) -> list[tuple[str, str]]:
    """[(sentence, the whitespace after it), …]. Joined together they are exactly `text`."""
    protected = [match.span() for match in _PROTECTED_RE.finditer(text)]
    parts, start = [], 0
    for match in _BOUNDARY_RE.finditer(text):
        if match["mark"]:
            before = text[start : match.start()]
            word = _LAST_WORD_RE.search(before)
            if match["mark"] == "." and word and (
                (len(word.group()) == 1 and word.group().isalpha())
                or word.group().lower() in _ABBREVIATIONS
                or _LIST_NUMBER_RE.search(before)
            ):
                continue
            if any(a < match.start("space") < b for a, b in protected):  # inside `code. Like this`
                continue
            end = match.start("space")
        else:
            end = match.start()
        if text[start:end].strip():
            parts.append((text[start:end], text[end : match.end()]))
            start = match.end()
    if start < len(text):
        parts.append((text[start:], ""))
    return parts
