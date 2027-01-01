"""Choices kept between launches. Texts and translations are never stored."""

from __future__ import annotations

import json
import logging
import threading
from pathlib import Path

from . import APP_NAME
from .prompts import GENDERS, LANGUAGES, STYLES

log = logging.getLogger(__name__)

PATH = Path.home() / "Library" / "Application Support" / APP_NAME / "settings.json"
MIN_SIZE = (720, 420)
MAX_SIZE = (10_000, 10_000)
DEFAULTS = {
    "src": "auto",
    "tgt": "en",
    "style": "neutral",
    "gender": None,
    "model": "",  # "" = not chosen by the user yet
    "width": 1000,
    "height": 620,
}

_VALID = {
    "src": lambda v: v == "auto" or v in LANGUAGES,
    "tgt": lambda v: v in LANGUAGES,
    "style": lambda v: v in STYLES,
    "gender": lambda v: v is None or v in GENDERS,
    "model": lambda v: isinstance(v, str),
    "width": lambda v: type(v) is int and MIN_SIZE[0] <= v <= MAX_SIZE[0],
    "height": lambda v: type(v) is int and MIN_SIZE[1] <= v <= MAX_SIZE[1],
}


def _is_valid(key: str, value: object) -> bool:
    try:
        return key in _VALID and _VALID[key](value)
    except TypeError:  # an unhashable value, e.g. a list instead of a language
        return False


class Settings:
    """Unknown keys and wrong values are ignored, so a damaged file means defaults."""

    def __init__(self, path: Path = PATH):
        self._path = path
        self._lock = threading.Lock()
        self._values = dict(DEFAULTS)
        try:
            stored = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return
        except (OSError, ValueError) as e:
            log.warning("Settings are not readable, using defaults: %s", e)
            return
        if isinstance(stored, dict):
            self._values.update({k: v for k, v in stored.items() if _is_valid(k, v)})
        if self._values["src"] == self._values["tgt"]:
            self._values["src"] = "auto"

    def get(self) -> dict:
        with self._lock:
            return dict(self._values)

    def update(self, changes: dict) -> None:
        with self._lock:
            values = self._values | {k: v for k, v in changes.items() if _is_valid(k, v)}
            if values == self._values:
                return
            self._values = values
            try:
                self._path.parent.mkdir(parents=True, exist_ok=True)
                temporary = self._path.with_suffix(".tmp")
                temporary.write_text(json.dumps(values, ensure_ascii=False, indent=2), encoding="utf-8")
                temporary.replace(self._path)  # never leaves a half-written file
            except OSError as e:
                log.warning("Settings are not saved: %s", e)
