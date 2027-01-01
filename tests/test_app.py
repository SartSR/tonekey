"""The Python side of the window, language detection and settings. No window needed."""

from __future__ import annotations

import http.client
import io
import json
import logging
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from llm_translator import app, lang
from llm_translator.settings import DEFAULTS, Settings
from tests.fake_ollama import FakeOllama

M12, M26 = "gemma4:12b-mlx", "gemma4:26b-mlx"
E2, E4 = "gemma4:e2b-it-qat", "gemma4:e4b-it-qat"


def recognize(text: str, candidates: tuple[str, ...]) -> tuple[str, float]:
    """Instead of Apple's recognizer: never sure."""
    return ("en" if "en" in candidates else "uk"), 0.7


def detect(text: str, previous: str | None = None) -> str | None:
    return lang.detect(text, previous, recognize)


class Window:
    def __init__(self):
        self.events = []

    def evaluate_js(self, script: str) -> None:
        self.events.append(json.loads(script.removeprefix("window.receive(").removesuffix(")")))


class TemporaryFolder(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)


class ApiTests(TemporaryFolder):
    def setUp(self):
        super().setUp()
        self.api = app.Api(Settings(self.folder / "settings.json"), detect=detect)
        self.api._window = Window()
        self.events = self.api._window.events
        for patch in (mock.patch.object(app, "UPDATE_INTERVAL_S", 0), mock.patch.object(app.log, "disabled", True)):
            patch.start()
            self.addCleanup(patch.stop)

    def request(self, request_id: int = 1, text: str = "Напиши завтра", **changes) -> dict:
        return {"id": request_id, "text": text, "src": "auto", "tgt": "pl", "previous": None,
                "style": "neutral", "gender": None, "model": M12} | changes

    def test_events_of_a_translation(self):
        with FakeOllama(["Napisz ", "jutro"]):
            self.api.translate(self.request())
        self.assertEqual(self.events[0], {"id": 1, "kind": "started", "src": "uk", "tgt": "pl"})
        self.assertEqual([e["text"] for e in self.events if e["kind"] == "text"], ["Napisz", "Napisz jutro"])
        self.assertEqual(self.events[-1], {"id": 1, "kind": "done", "text": "Napisz jutro", "warning": ""})

    def test_cancel_before_and_after_the_first_word(self):
        for delays in ({"delay_first": 1.0}, {"delay": 1.0}):
            with self.subTest(delays), FakeOllama(["a", "b", "c"]) as ollama:
                self.setUp()
                vars(ollama).update(delays)
                thread = threading.Thread(target=self.api.translate, args=(self.request(),))
                thread.start()
                time.sleep(0.2)
                before = len(self.events)
                self.api.cancel(1)
                thread.join(0.5)
                self.assertFalse(thread.is_alive())
                self.assertEqual(len(self.events), before)
                self.assertTrue(ollama.aborted.wait(3), "the server kept generating")

    def test_only_the_newest_request_answers(self):
        with FakeOllama(["a", "b"]) as ollama:
            ollama.delay = 0.2
            thread = threading.Thread(target=self.api.translate, args=(self.request(1),))
            thread.start()
            time.sleep(0.1)
            self.api.translate(self.request(2))
            thread.join()
            self.api.translate(self.request(1))
        self.assertEqual([e["id"] for e in self.events if e["kind"] == "done"], [2])

    def test_messages_for_the_user(self):
        for text, expected in (("Это не поддерживается", "Russian"), ("x" * 5001, "too long")):
            self.setUp()
            self.api.translate(self.request(text=text))
            self.assertIn(expected, self.events[-1]["message"])
        self.setUp()
        with FakeOllama() as ollama:
            ollama.down = True
            self.api.translate(self.request())
        self.assertIn("Ollama is not responding.", self.events[-1]["message"])
        self.setUp()
        with FakeOllama([""]):
            self.api.translate(self.request())
        self.assertIn("no answer", self.events[-1]["warning"])

    def test_direction_turns_around_when_languages_are_equal(self):
        self.assertEqual(app.choose_target("pl", "pl", "uk"), "uk")
        self.assertEqual(app.choose_target("pl", "pl", None), "uk")
        self.assertEqual(app.choose_target("uk", "uk", "uk"), "en")
        self.assertEqual(app.choose_target("uk", "pl", "en"), "pl")

    def test_only_local_gemma4_models_are_offered(self):
        installed = [{"name": n} for n in ("qwen3.5:9b", M26, M12, "gemma4:31b-cloud", "translategemma:12b")]
        installed.append({"name": "gemma4:7b", "remote_host": "https://ollama.com"})
        with mock.patch.object(app, "ram_gb", lambda: 32), FakeOllama(models=tuple(installed)):
            self.assertEqual(self.api.models(""), {"models": [M12, M26], "selected": M12, "notice": "", "command": ""})
            self.assertEqual(self.api.models(M26)["selected"], M26)
            self.assertEqual(self.api.models("qwen3.5:9b")["selected"], M12)

    def test_notice_when_there_is_no_model(self):
        for ram, model in ((8, E2), (16, E4), (18, E4), (24, M12), (32, M12), (64, M12)):
            with mock.patch.object(app, "ram_gb", lambda: ram), FakeOllama(models=({"name": "qwen3.5:9b"},)):
                answer = self.api.models(M26)
            self.assertEqual((answer["models"], answer["command"]), ([], f"ollama pull {model}"))
            self.assertIn(f"{ram} GB", answer["notice"])

    def test_notice_when_ollama_is_off(self):
        for installed, expected in ((True, "not running"), (False, "not installed")):
            with mock.patch.object(app, "ollama_installed", lambda: installed), FakeOllama() as ollama:
                ollama.down = True
                answer = self.api.models(M26)
            self.assertIn(expected, answer["notice"])
            self.assertEqual((answer["selected"], answer["command"]), (M26, ""))

    def test_notice_when_ollama_hangs(self):
        timeouts = []

        def hang(conn: http.client.HTTPConnection) -> None:
            timeouts.append(conn.timeout)
            raise TimeoutError

        with FakeOllama(), mock.patch.object(http.client.HTTPConnection, "getresponse", hang):
            answer = self.api.models(M26)
        self.assertEqual(timeouts, [5])
        self.assertIn("Restart", answer["notice"])
        self.assertEqual((answer["models"], answer["selected"]), ([M26], M26))

    def test_ollama_dies_in_the_middle_of_an_answer(self):
        with FakeOllama(["Napisz ", {"done": False}]):
            self.api.translate(self.request())
        self.assertEqual(self.events[-1]["message"], "Ollama interrupted the translation.")

    def test_model_choice_follows_the_ram(self):
        self.assertEqual(app.choose_model([M12, M26, E4], "", E2), E4)
        self.assertEqual(app.choose_model([M12, M26, "gemma4:e2b"], "", E4), "gemma4:e2b")
        self.assertEqual(app.choose_model([M12, "gemma4:latest"], "", E4), "gemma4:latest")
        self.assertEqual(app.choose_model([M26], "", M12), M26)
        self.assertEqual(app.choose_model([M12, E2], M12, E2), M12)
        self.assertGreater(app.ram_gb(), 0)


class Language(unittest.TestCase):
    def test_detect(self):
        for text, previous, expected in (
            ("Привіт", None, "uk"),
            ("Запуш свій branch і створи pull request у main", None, "uk"),
            ("Так", "en", "uk"),
            ("ты где", None, "ru"),
            ("Dzięki", "en", "pl"),
            ("Hello there", "pl", "en"),
            ("ok", "pl", "pl"),
            ("ok", "de", "de"),
            ("für", "en", "de"),
            ("Schöne Grüße", "en", "de"),
            ("ok", "uk", "en"),
            ("123", "pl", "pl"),
            ("https://a.b/ж", None, None),
        ):
            self.assertEqual(detect(text, previous), expected, text)

    def test_umlauts_are_only_a_hint(self):
        """A German name does not make an English text German."""
        for probability, expected in ((0.99, "en"), (0.7, "de")):
            self.assertEqual(lang.detect("Ask Mr Müller about it", None, lambda *_: ("en", probability)), expected)
        self.assertEqual(lang.detect("Das ist gut", "pl", lambda *_: ("de", 0.9)), "de")
        self.assertEqual(lang.detect("Team Problem", "de", lambda *_: ("en", 0.5)), "de")


class SettingsTests(TemporaryFolder):
    def test_round_trip_keeps_only_known_valid_values(self):
        path = self.folder / "deep" / "settings.json"
        settings = Settings(path)
        self.assertEqual(settings.get(), DEFAULTS)
        self.assertFalse(path.exists())
        chosen = {"tgt": "pl", "style": "casual", "gender": "f", "model": M26, "width": 1200, "height": 700}
        settings.update(chosen | {"text": "secret"})
        self.assertNotIn("secret", path.read_text(encoding="utf-8"))
        settings.update({"tgt": "fr", "style": [], "gender": {}, "width": 5, "height": True})
        self.assertEqual(Settings(path).get(), DEFAULTS | chosen)
        self.assertEqual([p.name for p in path.parent.iterdir()], ["settings.json"])

    def test_damaged_file_means_defaults(self):
        path = self.folder / "settings.json"
        with self.assertLogs("llm_translator", logging.WARNING):
            for content in ("", "{oops", "[1]", '{"tgt": ["x"], "src": "en"}'):
                path.write_text(content, encoding="utf-8")
                self.assertEqual(Settings(path).get(), DEFAULTS, content)


class Packaging(TemporaryFolder):
    def test_page_is_one_file(self):
        page = app.page()
        self.assertNotIn("<link", page)
        self.assertNotIn("<script src", page)
        self.assertIn("window.receive", page)

    def test_page_may_not_load_or_send_anything(self):
        self.assertIn("default-src 'none'", app.page())
        self.assertNotIn("connect-src", app.page())

    def test_the_title_shows_the_version_of_a_build(self):
        file = self.folder / "version.txt"
        with mock.patch.object(app, "_VERSION_FILE", file):
            self.assertEqual(app.window_title(), "Tonekey")
            file.write_text("0.2.0\n")
            self.assertEqual(app.window_title(), "Tonekey v0.2.0")
            file.write_text("0.2.0-pr7.1a2b3c4\n")
            self.assertEqual(app.window_title(), "Tonekey v0.2.0-pr7.1a2b3c4")

    def test_log_has_no_texts(self):
        path = self.folder / "logs" / "app.log"
        logger = logging.getLogger("llm_translator")
        old = logger.handlers[:]
        with mock.patch("sys.stderr", io.StringIO()):
            app.set_up_logging(path)
        api = app.Api(Settings(self.folder / "settings.json"), detect=detect)
        api._window = Window()
        try:
            request = {"text": "таємниця", "src": "uk", "tgt": "pl", "previous": None,
                       "style": "neutral", "gender": None, "model": M12}
            with FakeOllama([{"error": "bad input: таємниця"}]):
                api.translate(request | {"id": 1})
            with mock.patch.object(app.Translator, "translate", side_effect=KeyError("таємниця")):
                api.translate(request | {"id": 2})
        finally:
            for handler in [h for h in logger.handlers if h not in old]:
                logger.removeHandler(handler)
                handler.close()
        text = path.read_text(encoding="utf-8")
        self.assertIn("OllamaError", text)
        self.assertIn("KeyError", text)
        self.assertNotIn("таємниця", text)


if __name__ == "__main__":
    unittest.main()
