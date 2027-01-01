"""The translator window: python -m llm_translator.app

The interface (ui/) runs in a native WebKit window. It calls the public methods of
Api; the answers go back as calls of window.receive(event) in ui/app.js. The page is
passed to the window as one string, so pywebview starts no local web server.

Errors go to ~/Library/Logs/Tonekey.log, because an app started from the Dock has no
terminal. Texts and translations are never logged.
"""

from __future__ import annotations

import json
import logging
import logging.handlers
import os
import shutil
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path

from . import APP_NAME, lang, speech
from .ollama_client import (
    Cancel,
    Cancelled,
    OllamaClient,
    OllamaError,
    OllamaHTTPError,
    OllamaInterrupted,
    OllamaUnavailable,
)
from .prompts import LANGUAGES, model_size
from .settings import MIN_SIZE, Settings
from .translator import TextTranslator, Translator

log = logging.getLogger(__name__)

LOG_PATH = Path.home() / "Library" / "Logs" / f"{APP_NAME}.log"
SELF_TEST_TIMEOUT_S = 60
# (at least this much RAM in GB, model), from https://ollama.com/library/gemma4/tags.
# The small ones are the -qat versions: 4.3 and 6.1 GB, while e4b-mlx takes 9.5 GB,
# more than 12b-mlx (7.7 GB). Only 12b-mlx and 26b-mlx were benchmarked.
MODELS_BY_RAM = ((24, "gemma4:12b-mlx"), (16, "gemma4:e4b-it-qat"), (0, "gemma4:e2b-it-qat"))
MODEL_PREFIX = "gemma4:"  # the prompts were tested only on this family, so only it is offered
MAX_CHARS = 5000
UPDATE_INTERVAL_S = 0.05  # how often a growing translation is redrawn

_UI = Path(__file__).with_name("ui")
_VERSION_FILE = Path(__file__).with_name("version.txt")  # exists only in a built .app
_PROBLEMS = {
    "empty": "the model gave no answer, try again",
    "truncated": "it was cut off",
    "language": "a part seems to be in the wrong language",
    "lost": "missing or changed: {}",
    "number": "number {} missing or changed",
}


def describe_problems(problems: list[str]) -> str:
    """Failed checks in words for the user. "untranslated" is left out: "ok" is "ok" everywhere."""
    parts = []
    for problem in problems:
        kind, _, detail = problem.partition(": ")
        if kind in _PROBLEMS:
            parts.append(_PROBLEMS[kind].format(detail))
    return "; ".join(dict.fromkeys(parts))


def describe_error(error: Exception, model: str) -> str:
    if isinstance(error, OllamaUnavailable):
        return "Ollama is not responding."  # what to do is in the notice next to the model list
    if isinstance(error, OllamaInterrupted):
        return "Ollama interrupted the translation."
    if isinstance(error, OllamaHTTPError) and error.status == 404:
        return f"Model {model} is not installed in Ollama."
    return f"Translation failed: {error}"


def ram_gb() -> int:
    return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024**3)


def recommended_model(ram: int) -> str:
    return next(model for minimum, model in MODELS_BY_RAM if ram >= minimum)


def choose_model(installed: list[str], preferred: str, recommended: str) -> str:
    """The user's choice, else the recommended model, else the biggest one that is not
    bigger than recommended, else the smallest one."""
    for name in (preferred, recommended):
        if name in installed:
            return name

    def size(model: str) -> float:
        return model_size(model) or 4  # gemma4:latest is e4b

    fitting = [m for m in installed if size(m) <= size(recommended)]
    return max(fitting, key=size) if fitting else min(installed, key=size)


def ollama_installed() -> bool:
    # An app started from the Dock has a short PATH, hence the explicit folders.
    path = os.pathsep.join([os.environ.get("PATH", ""), "/opt/homebrew/bin", "/usr/local/bin"])
    apps = (Path("/Applications/Ollama.app"), Path.home() / "Applications" / "Ollama.app")
    return any(app.exists() for app in apps) or shutil.which("ollama", path=path) is not None


def choose_target(src: str, tgt: str, previous: str | None) -> str:
    """The target must differ from the source: typing Polish while translating to Polish
    turns the direction around."""
    if src != tgt:
        return tgt
    if previous in LANGUAGES and previous != src:
        return previous
    return "uk" if src != "uk" else "en"


class Api:
    """Methods called from JavaScript, each in its own thread. Attributes start with "_"
    so that pywebview does not expose them."""

    def __init__(self, settings: Settings, client_factory=OllamaClient, detect=lang.detect):
        self._settings = settings
        self._client_factory = client_factory
        self._detect = detect
        self._translators: dict[str, TextTranslator] = {}
        self._lock = threading.Lock()
        self._latest = 0
        self._cancel: Cancel | None = None
        self._window = None
        self._speech = speech.Speech(lambda event: self._send(event, "receiveSpeech"))

    def _translator(self, model: str) -> TextTranslator:
        with self._lock:
            if model not in self._translators:
                self._translators[model] = TextTranslator(Translator(self._client_factory(model)))
            return self._translators[model]

    def _send(self, event: dict, function: str = "receive") -> None:
        self._window.evaluate_js(f"window.{function}({json.dumps(event)})")

    def _close(self) -> None:
        self.cancel(self._latest)
        self._speech.close()

    def settings(self) -> dict:
        return self._settings.get()

    def save_settings(self, changes: dict) -> None:
        self._settings.update(changes)

    def models(self, preferred: str) -> dict:
        """The local gemma4 models from `ollama list`, which one to select, and what the user
        has to do first, if anything: `notice` and a `command` for the terminal."""
        ram = ram_gb()
        recommended = recommended_model(ram)
        fallback = preferred if preferred.startswith(MODEL_PREFIX) else recommended
        try:
            local = self._translator(recommended).client.list_models()
        except OllamaUnavailable:
            notice = (
                "Ollama is not running. Open the Ollama app."
                if ollama_installed()
                else "Ollama is not installed. Get it from ollama.com and open it."
            )
            return {"models": [fallback], "selected": fallback, "notice": notice, "command": ""}
        except OllamaError as e:
            log.warning("Model list failed: %s", type(e).__name__)
            return {"models": [fallback], "selected": fallback,
                    "notice": "Ollama does not respond correctly. Restart it.", "command": ""}
        installed = sorted(m for m in local if m.startswith(MODEL_PREFIX))
        if not installed:
            notice = f"No gemma4 model found. Recommended for {ram} GB of RAM:"
            return {"models": [], "selected": "", "notice": notice, "command": f"ollama pull {recommended}"}
        return {"models": installed, "selected": choose_model(installed, preferred, recommended),
                "notice": "", "command": ""}

    def load_model(self, model: str) -> str:
        """Load the model into memory in advance; returns an error text or ""."""
        try:
            self._translator(model).client.warm_up()
        except OllamaError as e:
            return describe_error(e, model)
        return ""

    def cancel(self, request_id: int) -> None:
        """Stop everything up to and including request_id."""
        with self._lock:
            self._latest = max(self._latest, request_id)
            if self._cancel:
                self._cancel.cancel()

    def translate(self, request: dict) -> None:
        """request: id, text, src ("auto" or a code), tgt, previous, style, gender, model."""
        request_id, model = request["id"], request["model"]
        translator = self._translator(model)
        cancel = Cancel()
        with self._lock:
            if request_id <= self._latest:
                return  # a newer request has already arrived
            self._latest = request_id
            if self._cancel:
                self._cancel.cancel()
            self._cancel = cancel

        def send(kind: str, **data) -> None:
            if not cancel.cancelled:
                self._send({"id": request_id, "kind": kind, **data})

        text = request["text"].strip()
        if len(text) > MAX_CHARS:
            send("error", message=f"The text is too long: {len(text)} characters, the limit is {MAX_CHARS}.")
            return
        previous = request.get("previous")
        src = request["src"] if request["src"] != "auto" else self._detect(text, previous) or previous or "en"
        if src == "ru":
            send("error", message="Russian is not supported. Available: Ukrainian, Polish, English and German.")
            return
        tgt = choose_target(src, request["tgt"], previous)
        send("started", src=src, tgt=tgt)

        last_update = 0.0

        def on_text(partial: str) -> None:
            nonlocal last_update
            now = time.monotonic()
            if now - last_update >= UPDATE_INTERVAL_S:
                last_update = now
                send("text", text=partial)

        try:
            result = translator.translate(
                text, src, tgt, request["style"], request.get("gender"), on_text=on_text, cancel=cancel
            )
        except Cancelled:
            return
        except OllamaError as e:
            # Only the kind of error: the message may quote what the server received.
            log.warning("Translation failed: %s %s", type(e).__name__, getattr(e, "status", ""))
            send("error", message=describe_error(e, model))
        except Exception as e:  # the window must not keep waiting
            log.error("Translation failed: %s\n%s", type(e).__name__, "".join(traceback.format_tb(e.__traceback__)))
            send("error", message=describe_error(e, model))
        else:
            send("done", text=result.text, warning=describe_problems(result.problems))

    def start_speech(self) -> None:
        self._speech.start()

    def stop_speech(self) -> None:
        """Ends listening or the download of the speech model."""
        self._speech.stop()

    def download_speech(self) -> None:
        self._speech.download()

    def copy(self, text: str) -> None:
        from AppKit import NSPasteboard, NSPasteboardTypeString

        pasteboard = NSPasteboard.generalPasteboard()
        pasteboard.clearContents()
        pasteboard.setString_forType_(text, NSPasteboardTypeString)


def page() -> str:
    """index.html with the styles and the script inlined."""
    html = (_UI / "index.html").read_text(encoding="utf-8")
    for tag, inline, name in (
        ('<link rel="stylesheet" href="style.css">', "<style>\n{}\n</style>", "style.css"),
        ('<script src="app.js"></script>', "<script>\n{}\n</script>", "app.js"),
    ):
        if tag not in html:
            raise RuntimeError(f"{tag} not found in index.html")
        html = html.replace(tag, inline.format((_UI / name).read_text(encoding="utf-8")))
    return html


def version() -> str:
    try:
        return _VERSION_FILE.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return "dev"


def window_title() -> str:
    """For example "Tonekey v0.2.0", or "Tonekey v0.2.0-pr7.1a2b3c4" for a snapshot."""
    return APP_NAME if version() == "dev" else f"{APP_NAME} v{version()}"


def set_up_logging(path: Path = LOG_PATH) -> None:
    logger = logging.getLogger(__package__)
    logger.setLevel(logging.INFO)
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.handlers.RotatingFileHandler(path, maxBytes=500_000, backupCount=1, encoding="utf-8"))
    except OSError:
        pass  # the app is usable without a log
    for handler in handlers:
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        logger.addHandler(handler)


def create_window(settings: Settings):
    import webview

    size = settings.get()
    api = Api(settings)
    window = webview.create_window(
        window_title(),
        html=page(),
        js_api=api,
        width=size["width"],
        height=size["height"],
        min_size=MIN_SIZE,
        text_select=True,
    )
    api._window = window
    window.events.closing += api._close
    return window


def self_test() -> int:
    """Check that a build has everything it needs: open the window for a moment, wait until
    the page has called Python and got the model list, detect a language, load the speech
    libraries. Needs no Ollama, speech model or microphone."""
    import webview
    from AppKit import NSPasteboard  # noqa: F401 (used by Api.copy)

    def give_up() -> None:
        print("self-test: timeout", flush=True)
        os._exit(1)

    watchdog = threading.Timer(SELF_TEST_TIMEOUT_S, give_up)
    watchdog.daemon = True
    watchdog.start()

    passed = []

    def check(window) -> None:
        try:
            window.events.loaded.wait()
            while not window.evaluate_js("document.body.dataset.ready === 'yes'"):
                time.sleep(0.1)
            passed.append("window")
            # No Polish or German letters on purpose: this must come from Apple's recognizer.
            examples = {"pl": "To jest bardzo dobry pomysl na jutro", "de": "Das ist eine sehr gute Idee"}
            if all(lang.detect(text) == code for code, text in examples.items()):
                passed.append("language")
            speech.check_libraries()
            passed.append("speech")
        except Exception:
            log.exception("Self-test failed")
        finally:
            window.destroy()

    with tempfile.TemporaryDirectory() as folder:
        webview.start(check, (create_window(Settings(Path(folder) / "settings.json")),))
    ok = passed == ["window", "language", "speech"]
    print(f"self-test: {'ok' if ok else 'failed'}, version {version()}, passed: {', '.join(passed) or 'nothing'}")
    return 0 if ok else 1


def main() -> None:
    set_up_logging()
    if "--self-test" in sys.argv[1:]:
        raise SystemExit(self_test())

    import webview

    log.info("%s %s started", APP_NAME, version())
    create_window(Settings())
    webview.start()


if __name__ == "__main__":
    main()
