"""Which language is the text in: "en", "pl", "de", "uk", or "ru" (recognized, not supported).

Letters found in only one language decide first. The rest goes to Apple's
NLLanguageRecognizer (built into macOS, on-device, ported from Proofkey).
Ukrainian text full of English terms is Ukrainian, so when there is enough
Cyrillic only the Cyrillic words are looked at.
"""

from __future__ import annotations

import re
from collections.abc import Callable

from .markers import MARKER_RE, mask

MIN_CYRILLIC_SHARE = 0.2
MIN_CONFIDENCE = 0.6
MIN_CONFIDENCE_RU = 0.9  # a wrong "Russian is not supported" is worse than a guess
MIN_CONFIDENCE_UMLAUT = 0.9  # "Müller" and "Köln" also occur in English and Polish texts
MIN_LETTERS = 4  # "ok" says nothing: keep the previous language

_CYRILLIC_WORD_RE = re.compile(r"[а-яёіїєґ'’ʼ]+", re.IGNORECASE)
_UKRAINIAN_RE = re.compile(r"[іїєґ]", re.IGNORECASE)
_RUSSIAN_RE = re.compile(r"[ыэъё]", re.IGNORECASE)
_POLISH_RE = re.compile(r"[ąćęłńóśźż]", re.IGNORECASE)
_GERMAN_RE = re.compile(r"[äöüß]", re.IGNORECASE)
_LATIN = ("en", "pl", "de")

# recognize(text, candidates) -> (language or None, probability)
Recognizer = Callable[[str, tuple[str, ...]], tuple[str | None, float]]


def _recognize(text: str, candidates: tuple[str, ...]) -> tuple[str | None, float]:
    from NaturalLanguage import NLLanguageRecognizer  # macOS only; not needed by the tests

    recognizer = NLLanguageRecognizer.alloc().init()  # cheap; one per call keeps it thread-safe
    recognizer.setLanguageConstraints_(list(candidates))
    recognizer.processString_(text)
    hypotheses = recognizer.languageHypothesesWithMaximum_(1) or {}
    if not hypotheses:
        return None, 0.0
    lang, probability = max(hypotheses.items(), key=lambda kv: kv[1])
    return str(lang), float(probability)


def detect(text: str, previous: str | None = None, recognize: Recognizer = _recognize) -> str | None:
    """Language of `text`. An unclear text keeps `previous`; None = unclear and nothing to keep."""
    text = MARKER_RE.sub(" ", mask(text)[0])  # links and commands say nothing about the language
    letters = [c for c in text if c.isalpha()]
    cyrillic = " ".join(_CYRILLIC_WORD_RE.findall(text))
    cyrillic_letters = sum(c.isalpha() for c in cyrillic)

    if letters and cyrillic_letters >= len(letters) * MIN_CYRILLIC_SHARE:
        if _UKRAINIAN_RE.search(cyrillic):
            return "uk"
        if _RUSSIAN_RE.search(cyrillic):
            return "ru"
        if cyrillic_letters >= MIN_LETTERS:
            lang, probability = recognize(cyrillic, ("uk", "ru"))
            if lang == "ru" and probability >= MIN_CONFIDENCE_RU:
                return "ru"
        return "uk"

    if _POLISH_RE.search(text):
        return "pl"
    if _GERMAN_RE.search(text):
        lang, probability = recognize(text, _LATIN)
        return lang if lang and probability >= MIN_CONFIDENCE_UMLAUT else "de"
    latin_previous = previous if previous in _LATIN else None
    if len(letters) < MIN_LETTERS:
        return latin_previous or ("en" if letters else previous)
    lang, probability = recognize(text, _LATIN)
    if lang and (probability >= MIN_CONFIDENCE or not latin_previous):
        return lang
    return latin_previous
