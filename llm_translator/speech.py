"""Speech to text: microphone -> sentences between pauses -> Parakeet -> text.

Everything runs on this Mac. The sound stays in memory and is never saved or logged.
The only download is the speech model, once, and only when the user agrees.

The recording never stops while a piece is being recognized: the microphone has its own
thread and fills a queue. Another source of sound (a meeting app) needs only the two
methods of Microphone.

States sent to the window: missing, downloading (with progress), listening, text, idle.
"""

from __future__ import annotations

import hashlib
import logging
import queue
import shutil
import ssl
import sys
import threading
import time
import traceback
import types
import urllib.request
from collections.abc import Callable
from pathlib import Path

from . import APP_NAME

log = logging.getLogger(__name__)

MODEL_FOLDER = Path.home() / "Library" / "Application Support" / APP_NAME / "speech"
# An exact version: the files cannot change without a change here.
MODEL_URL = (
    "https://huggingface.co/mlx-community/parakeet-tdt-0.6b-v3/resolve/ed2b7e8c15f9aaa0b5772e2efb986255eaef7e15/"
)
MODEL_FILES = (  # name, bytes, sha256
    ("config.json", 244_093, "f320f1292511f34ec47f513755fe20fd01dbfc09a925d42730e66059a6e1ef4c"),
    ("model.safetensors", 2_508_288_736, "05e01c7f396c298cf7d23f61da7b504adeab698f0aaeafd9c82d198625464592"),
)
DOWNLOAD_TIMEOUT_S = 30
CHUNK_BYTES = 1 << 20

SAMPLE_RATE = 16_000  # what the model expects
BLOCK_S = 0.03
UNLOAD_AFTER_S = 600  # free the memory of an unused model
NO_SPEECH_S = 120  # do not leave a forgotten microphone on
NO_SOUND_S = 3

NO_SOUND = (
    f"No sound. Is the microphone on, and may {APP_NAME} use it? System Settings > Privacy & Security > Microphone."
)

NOT_INSTALLED = "Speech recognition is not installed. It needs a Mac with Apple silicon and macOS 15."


class Splitter:
    """Collects blocks of sound and gives them back in pieces that end at a pause.

    `level` is the loudness of a block from 0 to 1. What counts as silence follows the
    background noise of the room.
    """

    PAUSE_S = 0.7
    SHORT_PAUSE_S = 0.4  # enough once a piece is LONG_S: some people hardly pause
    LONG_S = 10
    MAX_S = 25  # without any pause the piece is cut at its quietest moment…
    SEARCH_S = 8  # …of the last seconds
    START_BLOCKS = 3  # a shorter sound is a click, not speech
    BEFORE_S = 0.3  # kept from before the speech: its first sound is often quiet
    MIN_LEVEL, MAX_LEVEL = 0.004, 0.04  # limits for the silence level

    def __init__(self, block_s: float = BLOCK_S):
        self.block_s = block_s
        self._noise = self.MAX_LEVEL
        self._blocks: list[tuple[object, float]] = []
        self._loud = 0  # loud blocks in a row, before the piece starts
        self._quiet = 0  # quiet blocks in a row, after that
        self._started = False

    def add(self, block: object, level: float) -> list | None:
        """Returns a finished piece, if this block completes one."""
        # Falls at once, rises slowly: even fast speech has short gaps that bring it back down.
        self._noise = max(min(level, self._noise * 1.005), 1e-4)
        loud = level > min(max(self._noise * 3, self.MIN_LEVEL), self.MAX_LEVEL)
        self._blocks.append((block, level))

        if not self._started:
            self._loud = self._loud + 1 if loud else 0
            if self._loud >= self.START_BLOCKS:
                self._started, self._quiet = True, 0
            else:
                del self._blocks[: -round(self.BEFORE_S / self.block_s)]
            return None

        self._quiet = 0 if loud else self._quiet + 1
        length = len(self._blocks) * self.block_s
        pause = self.PAUSE_S if length < self.LONG_S else self.SHORT_PAUSE_S
        if self._quiet * self.block_s >= pause:
            return self._cut(len(self._blocks), started=False)
        if length >= self.MAX_S:
            return self._cut(self._quietest(), started=True)
        return None

    def finish(self) -> list | None:
        """The piece that was still growing."""
        return self._cut(len(self._blocks), started=False) if self._started else None

    def _quietest(self) -> int:
        levels = [level for _, level in self._blocks]
        first = len(levels) - round(self.SEARCH_S / self.block_s)
        # Five blocks together: a gap between words, not inside one.
        return min(range(first, len(levels) - 5), key=lambda i: sum(levels[i : i + 5])) + 2

    def _cut(self, end: int, started: bool) -> list:
        piece = [block for block, _ in self._blocks[:end]]
        self._blocks = self._blocks[end:]
        self._started, self._loud, self._quiet = started, 0, 0
        return piece


class Microphone:
    """The default input of the Mac. Calls on_block(samples, level) from its own thread."""

    def __init__(self, on_block: Callable[[object, float], None]):
        import sounddevice

        def callback(data, _frames, _time, _status) -> None:
            samples = data[:, 0].copy()
            on_block(samples, float((samples * samples).mean() ** 0.5))

        self._stream = sounddevice.InputStream(
            samplerate=SAMPLE_RATE, blocksize=round(SAMPLE_RATE * BLOCK_S), channels=1, dtype="float32",
            callback=callback,
        )

    def start(self) -> None:
        self._stream.start()

    def stop(self) -> None:
        if not self._stream.closed:
            self._stream.stop()  # waits for the last block
            self._stream.close()


def _skip_hugging_face() -> None:
    """parakeet_mlx imports huggingface_hub to download models. Here the model is already on the
    disk, so an empty stand-in is enough: no network code, and 20 packages less in the app."""
    stand_in = types.ModuleType("huggingface_hub")
    stand_in.hf_hub_download = None
    sys.modules.setdefault("huggingface_hub", stand_in)


def load_recognizer(folder: Path) -> Callable[[list], str]:
    """The model as a function: blocks of sound -> text. Use it only in the thread that loaded it."""
    _skip_hugging_face()
    import mlx.core as mx
    import numpy as np
    from parakeet_mlx import from_pretrained
    from parakeet_mlx.audio import get_logmel

    model = from_pretrained(str(folder))

    def recognize(blocks: list) -> str:
        # The library's own transcribe() reads only files; these are its next two steps.
        sound = mx.array(np.concatenate(blocks))
        text = model.generate(get_logmel(sound, model.preprocessor_config))[0].text.strip()
        mx.clear_cache()  # pieces differ in length, so old buffers are rarely used again
        return text

    return recognize


def check_libraries() -> None:
    """For the self-test of a build: everything but the model and the microphone itself."""
    _skip_hugging_face()
    import mlx.core as mx
    import parakeet_mlx.audio  # noqa: F401
    import sounddevice  # noqa: F401
    import truststore

    truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    if mx.ones(4).sum().item() != 4:  # runs on the GPU, so it needs the GPU code of MLX
        raise RuntimeError("MLX does not work")


def missing_files(folder: Path) -> list[tuple[str, int, str]]:
    def size(name: str) -> int:
        try:
            return (folder / name).stat().st_size
        except OSError:
            return -1

    return [file for file in MODEL_FILES if size(file[0]) != file[1]]


class DownloadError(Exception):
    """With a message for the user."""


def _open(url: str, start: int):
    import truststore  # a built app has no certificates of its own: use those of macOS

    request = urllib.request.Request(url, headers={"Range": f"bytes={start}-"} if start else {})
    context = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    return urllib.request.urlopen(request, timeout=DOWNLOAD_TIMEOUT_S, context=context)


def download(folder: Path, on_progress: Callable[[float], None], stop: threading.Event, open_url=_open) -> bool:
    """Get the missing model files; False if stopped. An interrupted download continues later."""
    folder.mkdir(parents=True, exist_ok=True)
    files = missing_files(folder)
    parts = {name: folder / f"{name}.part" for name, _, _ in files}
    total = sum(size for _, size, _ in files)
    done = sum(part.stat().st_size for part in parts.values() if part.exists())
    if shutil.disk_usage(folder).free < total - done + 500_000_000:
        raise DownloadError(f"Not enough disk space: {total / 1e9:.1f} GB needed.")
    finished = 0
    for name, size, sha256 in files:
        part = parts[name]
        have = part.stat().st_size if part.exists() else 0
        if have > size:
            part.unlink()
            have = 0
        if have < size:
            with open_url(MODEL_URL + name, have) as response:
                if have and response.status != 206:  # the server sends the file from its beginning
                    have = 0
                with part.open("ab" if have else "wb") as out:
                    while have < size and (chunk := response.read(CHUNK_BYTES)):
                        out.write(chunk)
                        have += len(chunk)
                        on_progress((finished + have) / total)
                        if stop.is_set():
                            return False
        if have < size:
            raise DownloadError("The download was interrupted. Try again to continue it.")
        with part.open("rb") as data:
            if hashlib.file_digest(data, "sha256").hexdigest() != sha256:
                part.unlink()
                raise DownloadError("The downloaded speech model is damaged. Try again.")
        part.replace(folder / name)
        finished += size
    return True


class Speech:
    """What the microphone button does. One activity at a time: a download or listening."""

    def __init__(self, send: Callable[[dict], None], folder: Path = MODEL_FOLDER, source=Microphone,
                 load=load_recognizer, open_url=_open):
        self._send_event = send
        self._folder = folder
        self._source = source
        self._load = load
        self._open_url = open_url
        self._lock = threading.Lock()
        self._stop: threading.Event | None = None  # of the current activity
        self._closed = False
        self._sessions: queue.SimpleQueue[threading.Event] = queue.SimpleQueue()
        self._worker: threading.Thread | None = None

    def start(self) -> None:
        """Listen until stop(). Without the model: ask for it."""
        if missing := missing_files(self._folder):
            self._send("missing", gigabytes=round(sum(size for _, size, _ in missing) / 1e9, 1))
            return
        if stop := self._begin():
            if not self._worker:
                # Always the same thread: MLX models belong to the thread that loaded them.
                self._worker = threading.Thread(target=self._work, daemon=True)
                self._worker.start()
            self._sessions.put(stop)

    def download(self) -> None:
        if not (stop := self._begin()):
            return
        message, last = "", -1.0

        def on_progress(share: float) -> None:
            nonlocal last
            if share - last >= 0.005:
                last = share
                self._send("downloading", progress=share)

        self._send("downloading", progress=0)
        try:
            if download(self._folder, on_progress, stop, self._open_url):
                message = "The speech model is ready. Press the microphone and speak."
        except DownloadError as e:
            message = str(e)
        except ImportError as e:
            self._log_error(e)
            message = NOT_INSTALLED
        except OSError as e:  # includes all network errors
            log.warning("Speech model download failed: %s", type(e).__name__)
            message = "The download failed. Check the connection and try again to continue it."
        except Exception as e:
            self._log_error(e)
            message = "The download failed."
        self._end(message)

    def stop(self) -> None:
        """Finish: what was said before is still recognized."""
        with self._lock:
            if self._stop:
                self._stop.set()

    def close(self) -> None:
        self._closed = True
        self.stop()

    def _begin(self) -> threading.Event | None:
        with self._lock:
            if self._stop or self._closed:
                return None
            self._stop = threading.Event()
            return self._stop

    def _end(self, message: str) -> None:
        with self._lock:
            self._stop = None
        self._send("idle", message=message)

    def _send(self, state: str, **data) -> None:
        if not self._closed:
            self._send_event({"state": state, **data})

    def _log_error(self, error: Exception) -> None:
        # Not the message of the error: it could quote what was said.
        log.error("Speech failed: %s\n%s", type(error).__name__, "".join(traceback.format_tb(error.__traceback__)))

    def _work(self) -> None:
        recognize = None
        while True:
            try:
                stop = self._sessions.get(timeout=UNLOAD_AFTER_S if recognize else None)
            except queue.Empty:
                recognize = None
                continue
            message = ""
            try:
                blocks: queue.SimpleQueue = queue.SimpleQueue()
                source = self._source(lambda samples, level: blocks.put((samples, level)))
                try:
                    source.start()
                    self._send("listening", message="")
                    recognize = recognize or self._load(self._folder)  # the queue keeps what is said meanwhile
                    message = self._listen(blocks, recognize, source, stop)
                finally:
                    source.stop()
            except ImportError as e:
                self._log_error(e)
                message = NOT_INSTALLED
            except Exception as e:
                self._log_error(e)
                message = ("No microphone found." if type(e).__name__ == "PortAudioError"
                           else "Speech recognition failed. Try again.")
            self._end(message)

    def _listen(self, blocks: queue.SimpleQueue, recognize: Callable[[list], str], source, stop) -> str:
        """Until stopped. Returns a message for the user or ""."""
        splitter = Splitter()
        now = time.monotonic()
        last_speech = last_sound = now
        warned = False

        def say(piece: list | None) -> None:
            nonlocal last_speech
            if piece and not self._closed and (text := recognize(piece)):
                last_speech = time.monotonic()
                self._send("text", text=text)

        while not stop.is_set():
            try:
                samples, level = blocks.get(timeout=0.1)
            except queue.Empty:
                level = 0.0
            else:
                say(splitter.add(samples, level))
            now = time.monotonic()
            if level > 0:
                last_sound = now
            # Without permission macOS gives complete silence, not an error.
            if (silent := now - last_sound > NO_SOUND_S) != warned:
                warned = silent
                self._send("listening", message=NO_SOUND if silent else "")
            if now - last_speech > NO_SPEECH_S:
                return "The microphone was turned off: no speech for two minutes."

        source.stop()
        while not blocks.empty():
            say(splitter.add(*blocks.get()))
        say(splitter.finish())
        return ""
