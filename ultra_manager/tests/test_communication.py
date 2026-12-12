"""Local messages: bad payloads, missing routes, closed transport."""

from __future__ import annotations

import pytest

from ultra_manager.communication.protocol import ProtocolError, decode, new_message
from ultra_manager.communication.router import DeliveryError, Router, RoutingError
from ultra_manager.communication.transport import LocalTransport, TransportError


def test_message_roundtrip_and_rejection():
    message = new_message("ping", "manager", "worker-a", {"n": 1})
    restored = decode(message.to_dict() and __import__("json").dumps(message.to_dict()))
    assert restored.message_id == message.message_id
    with pytest.raises(ProtocolError):
        decode("{")
    with pytest.raises(ProtocolError):
        new_message("ping", "manager", "worker-a", {"bad": object()})


def test_router_delivers_and_reports_failures():
    transport = LocalTransport()
    transport.open()
    router = Router(transport)
    seen = []
    router.register("worker-a", lambda message: seen.append(message.kind) or {"ok": True})
    router.route(new_message("assign", "manager", "worker-a", {}))
    assert seen == ["assign"]
    with pytest.raises(RoutingError):
        router.route(new_message("assign", "manager", "missing", {}))
    router.register("boom", lambda _message: (_ for _ in ()).throw(RuntimeError("handler broke")))
    with pytest.raises(DeliveryError, match="handler broke"):
        router.route(new_message("assign", "manager", "boom", {}))
    router.route(new_message("assign", "manager", "worker-a", {}))
    assert transport.sent == 4


def test_closed_and_external_transport():
    transport = LocalTransport()
    with pytest.raises(TransportError, match="closed"):
        transport.transmit(new_message("assign", "manager", "worker-a", {}))
    transport.open()
    with pytest.raises(TransportError, match="external"):
        transport.transmit(new_message("assign", "manager", "tcp:10.0.0.1", {}))
    with pytest.raises(TransportError, match="external"):
        transport.transmit(new_message("assign", "manager", "https://example.test/hook", {}))
