"""Cutting speech at pauses, listening, the model download. No microphone or model needed."""

from __future__ import annotations

import hashlib
import io
import sys
import threading
import time
import types
import unittest
from unittest import mock

from llm_translator import speech
from llm_translator.speech import Speech, Splitter
from tests.test_app import TemporaryFolder

NOISE, VOICE = 0.002, 0.08
FILES = {"config.json": b"{}", "model.safetensors": bytes(range(256)) * 20}
MODEL_FILES = tuple((name, len(data), hashlib.sha256(data).hexdigest()) for name, data in FILES.items())


def sound(*parts: tuple[float, float]) -> list[tuple[int, float]]:
    """(seconds, level) parts as numbered blocks."""
    levels = [level for seconds, level in parts for _ in range(round(seconds / speech.BLOCK_S))]
    return list(enumerate(levels))


def split(blocks: list[tuple[int, float]]) -> list[list[int]]:
    splitter = Splitter()
    pieces = [splitter.add(*block) for block in blocks] + [splitter.finish()]
    return [piece for piece in pieces if piece]


def seconds(piece: list) -> float:
    return len(piece) * speech.BLOCK_S


class SplitterTests(unittest.TestCase):
    def test_cuts_at_pauses_and_drops_silence(self):
        pieces = split(sound((5, NOISE), (2, VOICE), (1, NOISE), (3, VOICE), (30, NOISE)))
        self.assertEqual([round(seconds(p)) for p in pieces], [3, 4])

    def test_short_gaps_and_clicks_do_not_cut_or_start(self):
        pieces = split(sound((1, NOISE), (0.06, VOICE), (1, NOISE), (1, VOICE), (0.3, NOISE), (1, VOICE), (1, NOISE)))
        self.assertEqual(len(pieces), 1)
        self.assertLess(seconds(pieces[0]), 3.5)

    def test_long_speech_is_cut_at_its_quietest_moment_without_losing_anything(self):
        blocks = sound((1, NOISE), (20, VOICE), (0.24, 0.02), (20, VOICE), (1, NOISE))
        pieces = split(blocks)
        self.assertEqual(len(pieces), 2)
        self.assertAlmostEqual(seconds(pieces[0]), 20.4, delta=0.3)
        joined = pieces[0] + pieces[1]
        self.assertEqual(joined, list(range(joined[0], joined[-1] + 1)))

    def test_never_longer_than_the_limit(self):
        for piece in split(sound((1, NOISE), (100, VOICE))):
            self.assertLessEqual(seconds(piece), Splitter.MAX_S + 0.1)

    def test_long_pieces_need_a_shorter_pause(self):
        self.assertEqual(len(split(sound((3, VOICE), (0.5, NOISE), (3, VOICE)))), 1)
        self.assertEqual(len(split(sound((1, NOISE), (12, VOICE), (0.5, NOISE), (3, VOICE)))), 2)

    def test_adapts_to_a_noisy_room_and_a_quiet_voice(self):
        self.assertEqual(len(split(sound((2, 0.012), (2, VOICE), (1, 0.012), (2, VOICE), (1, 0.012)))), 2)
        self.assertEqual(len(split(sound((2, 0.0005), (2, 0.008), (1, 0.0005)))), 1)


class Source:
    """A microphone that plays `blocks` at once and then stays silent."""

    blocks: list = []
    error: Exception | None = None

    def __init__(self, on_block):
        self.on_block = on_block
        self.stopped = False

    def start(self):
        if self.error:
            raise self.error
        for block in self.blocks:
            self.on_block(*block)

    def stop(self):
        self.stopped = True


class SpeechCase(TemporaryFolder):
    def setUp(self):
        super().setUp()
        self.events = []
        self.idle = threading.Event()
        for patch in (mock.patch.object(speech, "MODEL_FILES", MODEL_FILES), mock.patch.object(speech.log, "disabled", True)):
            patch.start()
            self.addCleanup(patch.stop)
        for name, data in FILES.items():
            (self.folder / name).write_bytes(data)

    def receive(self, event):
        self.events.append(event)
        if event["state"] == "idle":
            self.idle.set()

    def speech(self, blocks=(), recognize=lambda piece: f"{seconds(piece):.0f} s", error=None, **options) -> Speech:
        source = type("Played", (Source,), {"blocks": list(blocks), "error": error})
        self.loads = []

        def load(folder):
            self.loads.append(threading.current_thread())
            return recognize

        return Speech(self.receive, self.folder, source, load, **options)

    def wait_for(self, condition):
        end = time.monotonic() + 3
        while not condition():
            self.assertLess(time.monotonic(), end, self.events)
            time.sleep(0.01)

    def texts(self):
        return [e["text"] for e in self.events if e["state"] == "text"]


class SpeechTests(SpeechCase):
    def test_pieces_arrive_while_listening_and_the_rest_after_stop(self):
        s = self.speech(sound((1, NOISE), (2, VOICE), (1, NOISE), (4, VOICE)))
        s.start()
        self.wait_for(lambda: len(self.texts()) == 1)
        self.assertFalse(self.idle.is_set())
        s.stop()
        self.assertTrue(self.idle.wait(3))
        self.assertEqual(self.texts(), ["3 s", "4 s"])
        self.assertEqual(self.events[0]["state"], "listening")

    def test_the_model_is_loaded_once_and_used_in_one_thread(self):
        used = []
        s = self.speech(sound((1, VOICE), (1, NOISE)), lambda piece: used.append(threading.current_thread()) or "ok")
        for count in (1, 2):
            self.idle.clear()
            s.start()
            self.wait_for(lambda: len(self.texts()) == count)
            s.stop()
            self.assertTrue(self.idle.wait(3))
        self.assertEqual(set(used), set(self.loads))
        self.assertEqual(len(self.loads), 1)

    def test_second_start_is_ignored_and_nothing_is_sent_after_close(self):
        s = self.speech(sound((1, VOICE)))
        s.start()
        s.start()
        self.wait_for(lambda: self.events)
        s.close()
        s._worker.join(0.5)
        self.assertEqual([e["state"] for e in self.events], ["listening"])

    def test_problems_are_explained(self):
        class PortAudioError(Exception):
            pass

        for error, expected in ((PortAudioError("x"), "No microphone"), (ImportError("x"), "Apple silicon"),
                                (ValueError("secret"), "failed")):
            self.idle.clear()
            self.speech(error=error).start()
            self.assertTrue(self.idle.wait(3))
            self.assertIn(expected, self.events[-1]["message"])

    def test_complete_silence_and_a_forgotten_microphone(self):
        with mock.patch.object(speech, "NO_SOUND_S", 0.1), mock.patch.object(speech, "NO_SPEECH_S", 0.5):
            self.speech().start()
            self.assertTrue(self.idle.wait(3))
        self.assertIn(speech.NO_SOUND, [e["message"] for e in self.events])
        self.assertIn("two minutes", self.events[-1]["message"])

    def test_without_the_model_it_is_offered(self):
        (self.folder / "model.safetensors").unlink()
        self.speech().start()
        self.assertEqual([e["state"] for e in self.events], ["missing"])


class LibraryTests(TemporaryFolder):
    def test_works_without_hugging_face(self):
        """The real parakeet_mlx imports huggingface_hub, which is not installed with the app."""
        package = self.folder / "parakeet_mlx"
        package.mkdir()
        (package / "__init__.py").write_text(
            "from types import SimpleNamespace as Name\n"
            "from huggingface_hub import hf_hub_download\n"
            "class Model:\n"
            "    preprocessor_config = None\n"
            "    def generate(self, mel): return [Name(text=f' {mel} ')]\n"
            "def from_pretrained(folder): return Model()\n"
        )
        (package / "audio.py").write_text("def get_logmel(sound, config): return sound\n")
        core = types.SimpleNamespace(array=lambda x: x, clear_cache=lambda: None)
        fakes = {"mlx": types.SimpleNamespace(core=core), "mlx.core": core,
                 "numpy": types.SimpleNamespace(concatenate=lambda blocks: sum(blocks, []))}
        with mock.patch.dict(sys.modules, fakes), mock.patch.object(sys, "path", [str(self.folder), *sys.path]):
            for name in ("huggingface_hub", "parakeet_mlx", "parakeet_mlx.audio"):
                sys.modules.pop(name, None)
            self.assertEqual(speech.load_recognizer(self.folder)([[1], [2]]), "[1, 2]")


class Response(io.BytesIO):
    status = 200


class DownloadTests(SpeechCase):
    def setUp(self):
        super().setUp()
        for name in FILES:
            (self.folder / name).unlink()
        self.asked = []
        patch = mock.patch.object(speech, "CHUNK_BYTES", 1000)
        patch.start()
        self.addCleanup(patch.stop)

    def open_url(self, url, start, cut=None, damage=False):
        name = url.rsplit("/", 1)[1]
        self.asked.append((name, start))
        data = FILES[name][start:cut]
        response = Response(b"?" * len(data) if damage else data)
        response.status = 206 if start else 200
        return response

    def test_progress_and_result(self):
        self.speech(open_url=self.open_url).download()
        for name, data in FILES.items():
            self.assertEqual((self.folder / name).read_bytes(), data)
        progress = [e["progress"] for e in self.events if e["state"] == "downloading"]
        self.assertEqual((progress[0], progress[-1], progress == sorted(progress)), (0, 1, True))
        self.assertIn("ready", self.events[-1]["message"])
        self.assertEqual(speech.missing_files(self.folder), [])

    def test_continues_after_an_interruption(self):
        self.speech(open_url=lambda url, start: self.open_url(url, start, cut=3000)).download()
        self.assertIn("interrupted", self.events[-1]["message"])
        self.speech(open_url=self.open_url).download()
        self.assertEqual(self.asked[-1], ("model.safetensors", 3000))
        self.assertEqual((self.folder / "model.safetensors").read_bytes(), FILES["model.safetensors"])

    def test_can_be_stopped(self):
        s = self.speech(open_url=self.open_url)
        receive = s._send_event
        s._send_event = lambda event: (receive(event), event.get("progress", 0) > 0.3 and s.stop())
        s.download()
        self.assertEqual(self.events[-1], {"state": "idle", "message": ""})
        self.assertTrue(speech.missing_files(self.folder))

    def test_a_damaged_file_is_not_kept(self):
        self.speech(open_url=lambda url, start: self.open_url(url, start, damage=True)).download()
        self.assertIn("damaged", self.events[-1]["message"])
        self.assertEqual(list(self.folder.iterdir()), [])

    def test_network_errors(self):
        self.speech(open_url=mock.Mock(side_effect=OSError("x"))).download()
        self.assertIn("connection", self.events[-1]["message"])


if __name__ == "__main__":
    unittest.main()
