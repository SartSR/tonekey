"""An Ollama server inside the test process, connected with socket pairs instead of ports."""

from __future__ import annotations

import http.client
import http.server
import json
import socket
import threading
import time
from unittest import mock


class FakeOllama:
    """Use as a context manager. `answers` are used one per request, the last one forever;
    an answer is a list of text pieces, or of ready response chunks (dicts)."""

    def __init__(self, *answers: list, models: tuple[dict, ...] = ()):
        self.answers = list(answers) or [["ok"]]
        self.models = models
        self.down = False
        self.rejects_think = False
        self.delay_first = 0.0
        self.delay = 0.0
        self.requests: list[dict] = []
        self.aborted = threading.Event()

    def __enter__(self) -> FakeOllama:
        fake = self

        def connect(conn: http.client.HTTPConnection) -> None:
            if fake.down:
                raise ConnectionRefusedError("refused")
            conn.sock, server_side = socket.socketpair()
            threading.Thread(target=fake._serve, args=(server_side,), daemon=True).start()

        self._patch = mock.patch.object(http.client.HTTPConnection, "connect", connect)
        self._patch.start()
        return self

    def __exit__(self, *_) -> None:
        self._patch.stop()

    def _serve(self, sock: socket.socket) -> None:
        fake = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_) -> None:
                pass

            def _reply(self, status: int, body: dict) -> None:
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self) -> None:
                self._reply(200, {"models": list(fake.models)})

            def do_POST(self) -> None:
                request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.requests.append(request)
                if fake.rejects_think and "think" in request:
                    self._reply(400, {"error": "model does not support think"})
                    return
                answer = fake.answers.pop(0) if len(fake.answers) > 1 else fake.answers[0]
                time.sleep(fake.delay_first)
                self.send_response(200)
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                chunks = [c if isinstance(c, dict) else {"message": {"content": c}} for c in answer]
                if not any("done" in c for c in chunks):
                    chunks.append({"message": {"content": ""}, "done": True, "done_reason": "stop"})
                for chunk in chunks:
                    if chunk.get("done") is not False:  # {"done": False} = the stream just ends
                        line = (json.dumps(chunk) + "\n").encode()
                        self.wfile.write(b"%x\r\n%s\r\n" % (len(line), line))
                        self.wfile.flush()
                        time.sleep(fake.delay)
                self.wfile.write(b"0\r\n\r\n")

        try:
            Handler(sock, ("test", 0), None)
        except OSError:
            self.aborted.set()
        finally:
            sock.close()
