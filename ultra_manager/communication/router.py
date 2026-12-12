"""Deliver a local message to one registered handler."""

from __future__ import annotations

from collections.abc import Callable

from ultra_manager.communication.protocol import Message
from ultra_manager.communication.transport import LocalTransport, TransportError


class RoutingError(LookupError):
    """No local handler is registered for the recipient."""


class DeliveryError(RuntimeError):
    """The handler ran and failed. The router stays open."""


Handler = Callable[[Message], dict]


class Router:
    def __init__(self, transport: LocalTransport) -> None:
        self.transport = transport
        self._handlers: dict[str, Handler] = {}

    def register(self, name: str, handler: Handler) -> None:
        if not name or "://" in name:
            raise RoutingError(f"refusing endpoint name {name!r}")
        self._handlers[name] = handler

    def unregister(self, name: str) -> None:
        self._handlers.pop(name, None)

    def endpoints(self) -> tuple[str, ...]:
        return tuple(sorted(self._handlers))

    def route(self, message: Message) -> dict:
        self.transport.transmit(message)
        handler = self._handlers.get(message.recipient)
        if handler is None:
            raise RoutingError(f"no route to {message.recipient}")
        try:
            result = handler(message)
        except DeliveryError:
            raise
        except TransportError:
            raise
        except Exception as exc:
            raise DeliveryError(f"{message.recipient} failed: {exc}") from exc
        if not isinstance(result, dict):
            raise DeliveryError(f"{message.recipient} returned a non-object")
        return result
