"""Minimal streaming Ollama client on the standard library (based on Proofkey's).

- temperature 0: the same text must give the same translation.
- think=False by default: hidden reasoning delays the first visible word. If a
  model rejects the field, we retry without it once and remember that.
- System proxies are ignored and cloud models refused: the text must not leave
  this computer.
- A request can be cancelled from another thread, also before the first word.
"""

from __future__ import annotations

import contextlib
import http.client
import json
import socket
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from urllib.parse import urlsplit

THINKING_TOKENS = 4096  # num_predict also counts hidden reasoning
LIST_TIMEOUT_S = 5  # the list needs no model, so a slower answer means that Ollama hangs
MAX_INVISIBLE_CHUNKS = 40  # gemma4:12b-mlx sometimes generates hundreds of tokens without any text


class OllamaError(RuntimeError):
    pass


class OllamaUnavailable(OllamaError):
    pass


class OllamaInterrupted(OllamaError):
    """The connection broke in the middle of an answer."""


class OllamaHTTPError(OllamaError):
    def __init__(self, status: int, body: str):
        super().__init__(f"Ollama HTTP {status}: {body[:300]}")
        self.status = status
        self.body = body


class Cancelled(Exception):
    pass


class Cancel:
    """Stops one request from another thread by shutting its socket down."""

    def __init__(self) -> None:
        self.cancelled = False
        self._sock: socket.socket | None = None
        self._lock = threading.Lock()

    def attach(self, sock: socket.socket) -> None:
        with self._lock:
            if self.cancelled:
                raise Cancelled
            self._sock = sock

    def cancel(self) -> None:
        with self._lock:
            self.cancelled = True
            if self._sock:
                with contextlib.suppress(OSError):  # already closed
                    self._sock.shutdown(socket.SHUT_RDWR)


@dataclass
class Answer:
    raw: str  # model output before checks.clean_output()
    done_reason: str
    thinking: str  # hidden reasoning, normally empty
    tokens: int  # generated tokens, including hidden ones
    first_s: float  # time to the first visible piece
    total_s: float


def _is_local_chat_model(info: dict) -> bool:
    name = info["name"].lower()
    family = ((info.get("details") or {}).get("family") or "").lower()
    remote = name.endswith("cloud") or info.get("remote_host") or info.get("remote_model")
    return not (remote or "embed" in name or "bert" in family)


class OllamaClient:
    def __init__(
        self,
        model: str,
        base_url: str = "http://127.0.0.1:11434",
        timeout: float = 120.0,
        keep_alive: str = "30m",
    ):
        if model.endswith(("cloud", "-cloud")):
            raise ValueError(f"{model} runs in the cloud; only local models are allowed")
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.keep_alive = keep_alive
        self._send_think = True

    def _connect(
        self, method: str, path: str, payload: dict | None, cancel: Cancel | None, timeout: float | None = None
    ) -> tuple:
        """Send a request; return (connection, response). http.client never uses a proxy."""
        url = urlsplit(self.base_url)
        timeout = timeout or self.timeout
        conn = http.client.HTTPConnection(url.hostname, url.port or 80, timeout=timeout)
        try:
            conn.connect()
            if cancel:
                cancel.attach(conn.sock)
            body = None if payload is None else json.dumps(payload).encode()
            conn.request(method, url.path + path, body, {"Content-Type": "application/json"})
            resp = conn.getresponse()
            if resp.status != 200:
                raise OllamaHTTPError(resp.status, resp.read().decode("utf-8", "replace"))
            return conn, resp
        except (OSError, http.client.HTTPException) as e:
            conn.close()
            if cancel and cancel.cancelled:
                raise Cancelled from None
            if isinstance(e, TimeoutError):
                raise OllamaError(f"Ollama did not answer in {timeout:.0f} s") from None
            raise OllamaUnavailable(f"Ollama is not reachable at {self.base_url}: {e}") from None
        except (OllamaError, Cancelled):
            conn.close()
            raise

    def list_models(self) -> list[str]:
        """Installed models that can translate: local ones, without embedding models."""
        conn, resp = self._connect("GET", "/api/tags", None, None, LIST_TIMEOUT_S)
        with contextlib.closing(conn):
            try:
                models = json.loads(resp.read()).get("models") or []
            except (OSError, ValueError, http.client.HTTPException) as e:
                raise OllamaError(f"Ollama sent no model list: {e}") from None
        return [m["name"] for m in models if _is_local_chat_model(m)]

    def warm_up(self) -> None:
        """Load the model into memory (an empty chat request only loads it)."""
        payload = {"model": self.model, "messages": [], "keep_alive": self.keep_alive, "stream": False}
        conn, resp = self._connect("POST", "/api/chat", payload, None)
        with contextlib.closing(conn):
            resp.read()

    def stream(
        self, messages: list[dict], num_predict: int, think: bool = False, cancel: Cancel | None = None
    ) -> Iterator[dict]:
        """Yield Ollama's response chunks; the last one has "done": true.

        Closing the generator closes the connection, which stops the generation.
        """
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "keep_alive": self.keep_alive,
            "options": {"temperature": 0, "num_predict": num_predict + (THINKING_TOKENS if think else 0)},
        }
        if think or self._send_think:
            payload["think"] = think
        try:
            conn, resp = self._connect("POST", "/api/chat", payload, cancel)
        except OllamaHTTPError as e:
            if think or "think" not in payload or e.status != 400 or "think" not in e.body.lower():
                raise
            self._send_think = False
            del payload["think"]
            conn, resp = self._connect("POST", "/api/chat", payload, cancel)
        with contextlib.closing(conn):
            try:
                for line in resp:
                    if not line.strip():
                        continue
                    data = json.loads(line)
                    if "error" in data:
                        raise OllamaError(f"Ollama: {data['error']}")
                    yield data
                    if data.get("done"):
                        return
            except (OSError, ValueError, http.client.HTTPException) as e:
                if not (cancel and cancel.cancelled):
                    raise OllamaInterrupted(f"Ollama stream failed: {e}") from None
        if cancel and cancel.cancelled:
            raise Cancelled
        raise OllamaInterrupted("Ollama closed the stream before the answer was complete")

    def complete(
        self,
        messages: list[dict],
        num_predict: int,
        think: bool = False,
        on_text: Callable[[str], None] | None = None,
        cancel: Cancel | None = None,
    ) -> Answer:
        """Collect the whole stream, with timings. on_text gets all the text so far."""
        start = time.perf_counter()
        first: float | None = None
        pieces: list[str] = []
        thinking: list[str] = []
        data: dict = {}
        invisible = 0
        for data in self.stream(messages, num_predict, think, cancel):
            message = data.get("message") or {}
            if message.get("content") and first is None:
                first = time.perf_counter() - start
            pieces.append(message.get("content") or "")
            thinking.append(message.get("thinking") or "")
            if message.get("content"):
                if on_text:
                    on_text("".join(pieces))
            elif first is None and not message.get("thinking"):
                invisible += 1
                if invisible >= MAX_INVISIBLE_CHUNKS:
                    break  # leaving the loop closes the connection and stops the model
        total = time.perf_counter() - start
        return Answer(
            raw="".join(pieces),
            done_reason=data.get("done_reason") or "stop",
            thinking="".join(thinking),
            tokens=data.get("eval_count") or 0,
            first_s=total if first is None else first,
            total_s=total,
        )
