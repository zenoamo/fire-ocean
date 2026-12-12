"""In-process, subprocess, and loopback TCP transports.

TCP connects only when it is enabled and the host is an allowlisted
loopback address. Names and message ids may be logged by callers;
payloads are not logged here.
"""

from __future__ import annotations

import os
import queue
import socket
import subprocess
import sys
import threading
from collections.abc import Callable

from ultra_manager.distributed.protocol import (
    DistributedProtocolError,
    assert_loopback,
    decode_message,
    encode_message,
)


class TransportClosed(RuntimeError):
    """The transport cannot deliver a message."""


class InProcessTransport:
    """Deliver one JSON message to a function in this process."""

    def __init__(self) -> None:
        self.sent = 0

    def request(self, raw: bytes, handler: Callable[[dict], dict]) -> dict:
        message = decode_message(raw)
        self.sent += 1
        reply = handler(message)
        if not isinstance(reply, dict):
            raise DistributedProtocolError("handler returned a non-object")
        return reply


class LocalProcessTransport:
    """One child process speaking newline-delimited JSON on stdio.

    The child is ``python -m ultra_manager.distributed.worker``. Messages
    are JSON text, not pickle.
    """

    def __init__(self, *, timeout_s: float = 5.0, argv: list[str] | None = None) -> None:
        if timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        self.timeout_s = float(timeout_s)
        self.argv = argv
        self._process: subprocess.Popen[str] | None = None
        self._lines: queue.Queue[str | None] = queue.Queue()
        self._reader: threading.Thread | None = None

    def start(self) -> None:
        if self._process is not None:
            raise TransportClosed("worker is already running")
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        self._process = subprocess.Popen(
            self.argv or [sys.executable, "-m", "ultra_manager.distributed.worker"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            env=env,
        )
        self._reader = threading.Thread(target=self._read_stdout, name="oku-worker-stdout", daemon=True)
        self._reader.start()

    def _read_stdout(self) -> None:
        process = self._process
        if process is None or process.stdout is None:
            self._lines.put(None)
            return
        for line in process.stdout:
            self._lines.put(line)
        self._lines.put(None)

    def request(self, raw: bytes) -> dict:
        decode_message(raw)
        process = self._process
        if process is None or process.stdin is None or process.poll() is not None:
            raise TransportClosed("worker is not running")
        process.stdin.write(raw.decode("utf-8") + "\n")
        process.stdin.flush()
        try:
            line = self._lines.get(timeout=self.timeout_s)
        except queue.Empty as exc:
            raise TransportClosed("worker timed out") from exc
        if line is None:
            raise TransportClosed("worker closed stdout")
        return decode_message(line.strip().encode("utf-8"))

    def stop(self) -> None:
        process = self._process
        if process is None:
            return
        if process.poll() is None and process.stdin is not None:
            try:
                stop = encode_message("stop", "manager", "worker", {})
                process.stdin.write(stop.decode("utf-8") + "\n")
                process.stdin.flush()
            except OSError:
                pass
            try:
                process.wait(timeout=self.timeout_s)
            except subprocess.TimeoutExpired:
                process.kill()
        self._process = None


class TCPTransport:
    """Length-prefixed JSON over an explicit loopback allowlist."""

    def __init__(
        self,
        *,
        enabled: bool,
        allowlist: tuple[str, ...],
        external_network: bool,
        timeout_s: float,
        max_bytes: int = 1_048_576,
    ) -> None:
        if external_network:
            raise DistributedProtocolError("external_network must be false")
        self.enabled = enabled
        self.allowlist = allowlist
        self.external_network = False
        self.timeout_s = timeout_s
        self.max_bytes = max_bytes

    def check_host(self, host: str) -> None:
        if not self.enabled:
            raise TransportClosed("TCP transport is disabled")
        assert_loopback(host, external_network=False, allowlist=self.allowlist)

    def serve_one(self, handler: Callable[[dict], dict]) -> tuple[str, int]:
        """Bind 127.0.0.1 and handle a single connection on a background thread."""
        self.check_host("127.0.0.1")
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        server.settimeout(self.timeout_s)
        host, port = server.getsockname()

        def _serve() -> None:
            try:
                conn, _addr = server.accept()
            except OSError:
                server.close()
                return
            with conn:
                conn.settimeout(self.timeout_s)
                try:
                    message = _read_frame(conn, self.max_bytes)
                    reply = handler(message)
                    _write_frame(conn, encode_message(
                        "result",
                        str(reply.get("node_id", "agent")),
                        str(message["sender"]),
                        reply,
                    ), self.max_bytes)
                except (DistributedProtocolError, OSError, ValueError):
                    return
            server.close()

        threading.Thread(target=_serve, name="oku-tcp-once", daemon=True).start()
        return host, int(port)

    def request(self, host: str, port: int, raw: bytes) -> dict:
        self.check_host(host)
        decode_message(raw)
        with socket.create_connection((host, port), timeout=self.timeout_s) as conn:
            conn.settimeout(self.timeout_s)
            _write_frame(conn, raw, self.max_bytes)
            return _read_frame(conn, self.max_bytes)


def _write_frame(conn: socket.socket, raw: bytes, max_bytes: int) -> None:
    if len(raw) > max_bytes:
        raise DistributedProtocolError("message exceeds the size limit")
    conn.sendall(len(raw).to_bytes(4, "big") + raw)


def _read_frame(conn: socket.socket, max_bytes: int) -> dict:
    header = _read_exact(conn, 4)
    size = int.from_bytes(header, "big")
    if size < 2 or size > max_bytes:
        raise DistributedProtocolError("frame size is outside the limit")
    return decode_message(_read_exact(conn, size))


def _read_exact(conn: socket.socket, size: int) -> bytes:
    chunks = []
    remaining = size
    while remaining:
        part = conn.recv(remaining)
        if not part:
            raise DistributedProtocolError("connection closed")
        chunks.append(part)
        remaining -= len(part)
    return b"".join(chunks)
