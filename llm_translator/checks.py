"""Clean a model answer and check it against the rules a translation must keep.

The checks are cheap heuristics: they catch lost commands, numbers and wrong
languages, not bad wording. Output cleaning is ported from Proofkey / GrammarLLM
(MIT, see LICENSE). Unlike there, text after a blank line is kept: here it is the
next paragraph, not an explanation.
"""

from __future__ import annotations

import re
from collections import Counter

# Copied by the model character by character. No capturing groups: findall() returns full matches.
_PROTECTED_RE = re.compile(
    r"""
      https?://[^\s<>"]+?(?=[.,!?;:)\]]*(?:\s|$))    # URL, without trailing punctuation
    | www\.[^\s<>"]+?(?=[.,!?;:)\]]*(?:\s|$))
    | [\w.+-]+@[\w-]+(?:\.[\w-]+)+                    # e-mail
    | (?<![\w@])[@\#]\w(?:[\w.-]*\w)?                 # @mention, #channel
    | `[^`\n]+`                                       # inline code
    | (?<!\w):[a-z_+-][a-z0-9_+-]*:                   # :emoji:
    | \bgit\ (?:add|bisect|checkout|cherry-pick|clone|commit|diff|fetch|init|log|merge|pull|push|rebase
        |reset|restore|revert|stash|status|switch|tag)\b
    | \b(?:npm|yarn|pnpm|pip|brew)\ (?:run|install|test|start|build)\b
    | \bdocker\ (?:build|compose|exec|logs|ps|pull|push|run)\b
    | (?<!\S)--?[A-Za-z][A-Za-z0-9-]*                 # --flag, -f
    | (?<![\w./-])[A-Za-z0-9_./-]*[A-Za-z0-9_-]\.(?:py|js|ts|json|toml|ya?ml|md|sh|txt|env|sql|html|css|log)\b
    | (?<!\S)\.env\b
    | (?<![\w/])(?:~|\.{1,2})?(?:/[\w.-]*\w)+         # /path/to
    | \b[A-Za-z0-9]+(?:_[A-Za-z0-9]+)+\b              # snake_case, ENV_VAR
    """,
    re.VERBOSE,
)

_THINK_RE = re.compile(r"<think>.*?(?:</think>|$)", re.DOTALL | re.IGNORECASE)
_SPECIAL_TOKEN_RE = re.compile(r"<\|[^|>]*\|>")
_TEXT_TAG_RE = re.compile(r"^\s*<text>\s*|\s*</text>\s*$", re.IGNORECASE)
_FENCE_RE = re.compile(r"^```[\w-]*\n(.*?)\n?```$", re.DOTALL)
_PREFIX_RE = re.compile(
    r"^(?:(?:here(?:\s+is|['’]s)\s+)?(?:the\s+|your\s+)?(?:(?:english|polish|ukrainian|german)\s+)?translation"
    r"(?:\s+(?:in|into|to)\s+\w+)?"
    r"|(?:ось\s+)?переклад(?:\s+\w+(?:\s+мовою)?)?"
    r"|(?:oto\s+)?tłumaczenie(?:\s+na\s+(?:język\s+)?\w+)?"
    r"|(?:hier\s+ist\s+)?(?:die\s+)?(?:(?:deutsche|englische|polnische|ukrainische)\s+)?übersetzung"
    r"(?:\s+(?:auf|ins)\s+\w+)?)\s*:\s*",
    re.IGNORECASE,
)
_QUOTE_PAIRS = (('"', '"'), ("'", "'"), ("“", "”"), ("„", "”"), ("„", "“"), ("«", "»"))

_CYRILLIC_RE = re.compile(r"[а-яіїєґ]", re.IGNORECASE)
_RUSSIAN_RE = re.compile(r"[ыэъё]", re.IGNORECASE)
_WORD_RE = re.compile(r"[^\W\d_]+")
_DIGIT_GAP_RE = re.compile(r"(?<=\d)[.,:\s](?=\d)")
_TIME_12H_RE = re.compile(r"\b(1[0-2]|0?[1-9])(?::([0-5]\d))?\s?([ap])\.?m\b", re.IGNORECASE)
# Words found in only one of the Latin-script languages ("i", "it" and "die" are left
# out on purpose: English "I" and "die", Polish "IT").
_FUNCTION_WORDS = {
    "en": {"the", "is", "are", "was", "and", "of", "for", "this", "that", "with", "you", "have", "not"},
    "pl": {"w", "z", "się", "nie", "jest", "że", "na", "tego", "ten", "ta", "był", "już", "jak", "po", "czy"},
    "de": {"der", "das", "und", "ist", "nicht", "ich", "wir", "sie", "mit", "für", "auf", "ein", "eine", "wird", "zu"},
}


def clean_output(raw: str, source: str) -> str:
    """Strip typical LLM wrapping that is not present in the source."""
    s = _SPECIAL_TOKEN_RE.sub("", _THINK_RE.sub("", raw)).strip()
    if "<text>" not in source.lower():
        s = _TEXT_TAG_RE.sub("", s)
    fence = _FENCE_RE.match(s)
    if fence and not source.lstrip().startswith("```"):
        s = fence.group(1).strip()
    if not _PREFIX_RE.match(source):
        s = _PREFIX_RE.sub("", s, count=1)
    for left, right in _QUOTE_PAIRS:
        inner = s[1:-1]
        if (
            len(s) >= 2
            and s.startswith(left)
            and s.endswith(right)
            and left not in inner  # «A» and «B» is not one quotation
            and source.strip()[:1] not in "\"'“„«"
        ):
            s = inner.strip()
            break
    if s.endswith(".") and not s.endswith("..") and not source.rstrip().endswith((".", "!", "?", "…")):
        s = s[:-1]  # chat messages often have no final period; do not add one
    return s


def protected_tokens(text: str) -> list[str]:
    return _PROTECTED_RE.findall(text)


def _numbers(text: str) -> Counter[str]:
    """Numbers without separators: "1,250.50" and "1 250,50" are the same number."""
    return Counter(re.findall(r"\d+", _DIGIT_GAP_RE.sub("", _PROTECTED_RE.sub(" ", text))))


def _to_24h(text: str) -> str:
    """One spelling for the same time: "2:30 PM" = "14:30", "2 PM" = "14:00" = "14", "09:30" = "9:30"."""
    def convert(match: re.Match[str]) -> str:
        hour = int(match[1]) % 12 + (12 if match[3].lower() == "p" else 0)
        return f"{hour}:{match[2] or '00'}"

    text = re.sub(r"\b0(\d:[0-5]\d)\b", r"\1", _TIME_12H_RE.sub(convert, text))
    return re.sub(r"\b(\d{1,2}):00\b", r"\1", text)


def _lost_numbers(source: str, output: str) -> Counter[str]:
    # As written first: "2 PM" may also become "2 in the afternoon".
    lost = _numbers(source) - _numbers(output)
    return lost if lost and _numbers(_to_24h(source)) - _numbers(_to_24h(output)) else Counter()


def _language_problem(output: str, tgt: str) -> str | None:
    text = _PROTECTED_RE.sub(" ", output)
    words = [w.lower() for w in _WORD_RE.findall(text)]
    if not words:
        return None
    count = {lang: sum(w in vocabulary for w in words) for lang, vocabulary in _FUNCTION_WORDS.items()}
    if tgt == "uk":
        if _RUSSIAN_RE.search(text):
            return "language: Russian letters"
        # English terms are fine, English, Polish or German sentences are not.
        if not _CYRILLIC_RE.search(text) or max(count.values()) >= 3:
            return "language: not Ukrainian"
        return None
    if _CYRILLIC_RE.search(text):
        return "language: Cyrillic left"
    other = max((lang for lang in count if lang != tgt), key=count.get)
    if count[other] >= 2 and count[other] > count[tgt]:
        return f"language: looks like {other}"
    return None


def check(source: str, output: str, tgt: str, done_reason: str = "stop") -> list[str]:
    """Problems in a cleaned translation; an empty list means all checks passed."""
    if not output.strip():
        return ["empty"]
    problems = []
    if done_reason == "length":
        problems.append("truncated")
    if output.strip() == source.strip() and _WORD_RE.search(_PROTECTED_RE.sub(" ", source)):
        problems.append("untranslated")
    if language := _language_problem(output, tgt):
        problems.append(language)
    for token in dict.fromkeys(protected_tokens(source)):
        if token not in output:
            problems.append(f"lost: {token}")
    problems += [f"number: {n}" for n in _lost_numbers(source, output)]
    return problems
