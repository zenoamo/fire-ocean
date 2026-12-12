"""JSON messages shared by the local router.

Payloads stay plain JSON. Binary kernel buffers are not placed in a
message; the runtime owns those arrays.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone


class ProtocolError(ValueError):
    """A message is missing fields or is not JSON-compatible."""


@dataclass(frozen=True)
class Message:
    message_id: str
    kind: str
    sender: str
    recipient: str
    payload: dict
    created_at: str

    def to_dict(self) -> dict:
        return asdict(self)


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def new_message(kind: str, sender: str, recipient: str, payload: dict | None = None) -> Message:
    body = {} if payload is None else payload
    message = Message(
        message_id=uuid.uuid4().hex,
        kind=kind,
        sender=sender,
        recipient=recipient,
        payload=body,
        created_at=utc_now(),
    )
    encode(message)
    return message


def encode(message: Message) -> str:
    try:
        return json.dumps(message.to_dict(), sort_keys=True, separators=(",", ":"))
    except (TypeError, ValueError) as exc:
        raise ProtocolError(f"message is not JSON-serializable: {exc}") from exc


def decode(raw: str) -> Message:
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ProtocolError(f"message JSON is invalid: {exc}") from exc
    if not isinstance(data, dict):
        raise ProtocolError("message must be an object")
    required = ("message_id", "kind", "sender", "recipient", "payload", "created_at")
    missing = [key for key in required if key not in data]
    if missing:
        raise ProtocolError(f"message is missing {', '.join(missing)}")
    if not isinstance(data["payload"], dict):
        raise ProtocolError("payload must be an object")
    for key in ("message_id", "kind", "sender", "recipient", "created_at"):
        if not isinstance(data[key], str) or not data[key].strip():
            raise ProtocolError(f"{key} must be a non-empty string")
    return Message(
        message_id=data["message_id"],
        kind=data["kind"],
        sender=data["sender"],
        recipient=data["recipient"],
        payload=data["payload"],
        created_at=data["created_at"],
    )
