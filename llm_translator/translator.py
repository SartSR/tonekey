"""Translator translates one piece: hide protected parts, ask the model, check, retry once.
TextTranslator splits a text into sentences and translates only the new ones.

The prompt version (light or full) follows from the size of the client's model.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

from .checks import _WORD_RE, check, clean_output
from .markers import MARKER_RE, mask, unmask
from .ollama_client import Answer, Cancel, OllamaClient
from .prompts import build_messages, is_light
from .segments import split

CONTEXT_SENTENCES = 2  # how many sentences before the new ones the model sees
MAX_CONTEXT_CHARS = 600  # a longer piece is not worth reading again

# The start of a marker or a <text> tag at the end of an unfinished answer.
_PARTIAL_TAG_RE = re.compile(r"<(?:x\d*\s*/?|/?(?:t(?:e(?:xt?)?)?)?)$", re.IGNORECASE)


@dataclass
class Result:
    text: str
    problems: list[str]  # failed checks of the returned text; empty = all passed
    retried: bool
    answer: Answer  # the model answer behind `text`; times cover both attempts


class Translator:
    def __init__(self, client: OllamaClient):
        self.client = client
        self.light = is_light(client.model)

    def warm_up(self, src: str, tgt: str, style: str = "neutral", gender: str | None = None) -> None:
        """Let Ollama cache the prompt for these settings before the first real text."""
        self.client.complete(build_messages("ok", src, tgt, style, gender, self.light), num_predict=1)

    def _mask_pair(self, source: str, translation: str) -> tuple[str, str]:
        """Hide the same parts in both, each behind the same marker."""
        masked, tokens = mask(source, emails_only=self.light)
        for number, token in enumerate(tokens, 1):
            translation = translation.replace(token, f"<x{number}/>")
        return masked, translation

    def translate(
        self,
        text: str,
        src: str,
        tgt: str,
        style: str = "neutral",
        gender: str | None = None,
        think: bool = False,
        on_text: Callable[[str], None] | None = None,
        cancel: Cancel | None = None,
        context: Sequence[tuple[str, str]] = (),
    ) -> Result:
        """`context` is what comes before `text`: (source, translation) pairs.
        on_text gets the growing translation of the first attempt; the returned
        text may differ from its last value. Raises Cancelled after cancel.cancel()."""
        masked, tokens = mask(text, emails_only=self.light)
        if not any(c.isalpha() for c in MARKER_RE.sub("", mask(text)[0])):
            # Only links, numbers or punctuation: nothing to translate.
            return Result(text, [], False, Answer(text, "stop", "", 0, 0.0, 0.0))

        def readable(raw: str) -> str:
            return unmask(clean_output(raw, masked), tokens)

        def show(raw: str) -> None:
            if partial := readable(_PARTIAL_TAG_RE.sub("", raw)):
                on_text(partial)

        def attempt(messages: list[dict], num_predict: int, on_raw: Callable[[str], None] | None = None) -> Result:
            answer = self.client.complete(messages, num_predict, think, on_raw, cancel)
            output = readable(answer.raw)
            return Result(output, check(text, output, tgt, answer.done_reason), False, answer)

        messages = build_messages(
            masked, src, tgt, style, gender, self.light, [self._mask_pair(*pair) for pair in context]
        )
        # Cyrillic takes more tokens per character than English, hence the generous cap.
        first = attempt(messages, len(masked) * 2 + 128, show if on_text else None)
        if not first.problems:
            return first

        # At temperature 0 the same prompt gives the same answer, so the second
        # request names what went wrong.
        messages[-1]["content"] += (
            f"\nA previous attempt failed ({'; '.join(_hint(p, tokens) for p in first.problems)}). "
            "Reply with the complete, correct translation."
        )
        second = attempt(messages, len(masked) * 4 + 256)
        best = second if len(second.problems) < len(first.problems) else first
        total = first.answer.total_s + second.answer.total_s
        return replace(best, retried=True, answer=replace(best.answer, first_s=first.answer.first_s, total_s=total))


class TextTranslator:
    """Remembers the translated pieces of the current text (in memory only), so typing on or
    editing one sentence does not translate the rest again.

    New sentences next to each other are translated together: a pasted text as a whole,
    a typed one sentence by sentence.
    """

    def __init__(self, translator: Translator):
        self.translator = translator
        self.client = translator.client
        self._settings: tuple = ()
        self._known: dict[str, Result] = {}  # a sentence, or several that could not be told apart

    def translate(
        self,
        text: str,
        src: str,
        tgt: str,
        style: str = "neutral",
        gender: str | None = None,
        think: bool = False,
        on_text: Callable[[str], None] | None = None,
        cancel: Cancel | None = None,
    ) -> Result:
        """Like Translator.translate(). on_text gets the whole text: finished pieces and the growing one.
        Times and tokens in the result cover only what was translated now."""
        settings = (src, tgt, style, gender, think)
        # Forget what is no longer in the text: in another text the same words may mean something else.
        known = dict(self._known) if settings == self._settings else {}
        known = {source: result for source, result in known.items() if source in text}
        self._settings, self._known = settings, known

        pieces = _pieces(split(text), known)
        results = [known.get(source) for source, _ in pieces]
        fresh: list[Result] = []

        def whole(current: int = -1, partial: str = "") -> str:
            texts = [partial if i == current else r.text if r else "" for i, r in enumerate(results)]
            return "".join(t + space for t, (_, space) in zip(texts, pieces) if t).rstrip()

        if on_text and any(results) and not all(results):
            on_text(whole())
        for i, (source, _) in enumerate(pieces):
            if results[i]:
                continue
            show = (lambda partial, i=i: on_text(whole(i, partial))) if on_text else None
            context = _context(pieces[:i], results[:i])
            result = self.translator.translate(source, src, tgt, style, gender, think, show, cancel, context)
            if len(pieces) > 1 and result.text == source and len(_WORD_RE.findall(source)) <= 2:
                result = replace(result, problems=[])  # "LGTM!" between other sentences is fine as it is
            results[i] = result
            fresh.append(result)
            if "empty" not in result.problems:
                known.update(_by_sentence(source, result))

        answers = [r.answer for r in fresh] or [Answer("", "stop", "", 0, 0.0, 0.0)]
        return Result(
            whole(),
            list(dict.fromkeys(problem for r in results for problem in r.problems)),
            any(r.retried for r in fresh),
            Answer(
                raw="\n".join(a.raw for a in answers),
                done_reason=next((a.done_reason for a in answers if a.done_reason != "stop"), "stop"),
                thinking="\n".join(a.thinking for a in answers if a.thinking),
                tokens=sum(a.tokens for a in answers),
                first_s=answers[0].first_s,
                total_s=sum(a.total_s for a in answers),
            ),
        )


def _join(parts: list[tuple[str, str]]) -> tuple[str, str]:
    """Several sentences as one piece: (text, the whitespace after it)."""
    return "".join(a + b for a, b in parts[:-1]) + parts[-1][0], parts[-1][1]


def _pieces(parts: list[tuple[str, str]], known: dict[str, Result]) -> list[tuple[str, str]]:
    """Group the sentences: known pieces as they are, new sentences in a row together."""
    sizes = sorted({len(split(source)) for source in known}, reverse=True)
    pieces, new, i = [], [], 0
    while i < len(parts):
        size = next((n for n in sizes if i + n <= len(parts) and _join(parts[i : i + n])[0] in known), 0)
        if size:
            if new:
                pieces.append(_join(new))
                new = []
            pieces.append(_join(parts[i : i + size]))
        else:
            new.append(parts[i])
        i += size or 1
    return pieces + ([_join(new)] if new else [])


def _by_sentence(source: str, result: Result) -> dict[str, Result]:
    """Remember each sentence separately if source and translation match one to one, so a later
    edit in a pasted text translates one sentence and not all of it."""
    sources, targets = split(source), split(result.text)
    if result.problems or [s.count("\n") for _, s in sources] != [s.count("\n") for _, s in targets]:
        return {source: result}
    return {a: replace(result, text=b) for (a, _), (b, _) in zip(sources, targets)}


def _context(pieces: list[tuple[str, str]], results: list[Result]) -> list[tuple[str, str]]:
    """The last sentences with their translations."""
    context: list[tuple[str, str]] = []
    for (source, _), result in zip(pieces[::-1], results[::-1]):
        pairs = list(_by_sentence(source, result).items())[::-1]
        for sentence, translated in pairs:
            if len(context) == CONTEXT_SENTENCES or len(sentence) > MAX_CONTEXT_CHARS:
                return context[::-1]
            if translated.text:
                context.append((sentence, translated.text))
    return context[::-1]


def _hint(problem: str, tokens: list[str]) -> str:
    """The problem in the model's terms: it knows <x1/>, not the hidden e-mail."""
    kind, _, token = problem.partition(": ")
    return f"lost: <x{tokens.index(token) + 1}/>" if kind == "lost" and token in tokens else problem
