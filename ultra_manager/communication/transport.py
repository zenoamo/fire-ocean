"""Local in-process transport.

The default manager never opens a socket. A recipient that looks like
a URL or a tcp address is rejected here, before a handler runs.
"""

from __future__ import annotations

from ultra_manager.communication.protocol import Message, encode


class TransportError(RuntimeError):
    """The local transport cannot carry this message."""


class LocalTransport:
    def __init__(self) -> None:
        self.open_state = False
        self.sent = 0
        self.bytes = 0

    def open(self) -> None:
        self.open_state = True

    def close(self) -> None:
        self.open_state = False

    def reset_counters(self) -> None:
        self.sent = 0
        self.bytes = 0

    def transmit(self, message: Message) -> int:
        if not self.open_state:
            raise TransportError("transport is closed")
        recipient = message.recipient
        if "://" in recipient or recipient.startswith("tcp:"):
            raise TransportError("external recipients are disabled")
        raw = encode(message)
        size = len(raw.encode("utf-8"))
        self.sent += 1
        self.bytes += size
        return size
