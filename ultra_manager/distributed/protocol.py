"""Versioned JSON messages for node agents.

JSON only. There is no pickle step and no executable field.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone


PROTOCOL_VERSION = 1
MAX_MESSAGE_BYTES = 1_048_576

LOOPBACK_HOSTS = ("127.0.0.1", "::1")


class DistributedProtocolError(ValueError):
    """The message is the wrong version, too large, or not a JSON object."""


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def new_id() -> str:
    return uuid.uuid4().hex


def encode_message(kind: str, sender: str, recipient: str, payload: dict, *, message_id: str | None = None) -> bytes:
    if not isinstance(payload, dict):
        raise DistributedProtocolError("payload must be an object")
    document = {
        "version": PROTOCOL_VERSION,
        "kind": kind,
        "message_id": message_id or new_id(),
        "sender": sender,
        "recipient": recipient,
        "payload": payload,
    }
    check_message(document)
    raw = json.dumps(document, sort_keys=True, separators=(",", ":")).encode("utf-8")
    if len(raw) > MAX_MESSAGE_BYTES:
        raise DistributedProtocolError("message exceeds the size limit")
    return raw


def decode_message(raw: bytes) -> dict:
    if not isinstance(raw, (bytes, bytearray)):
        raise DistributedProtocolError("message bytes are required")
    if len(raw) > MAX_MESSAGE_BYTES:
        raise DistributedProtocolError("message exceeds the size limit")
    try:
        document = json.loads(raw.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise DistributedProtocolError(f"message is not JSON: {exc}") from exc
    check_message(document)
    return document


def check_message(document: dict) -> None:
    if not isinstance(document, dict):
        raise DistributedProtocolError("message must be an object")
    if document.get("version") != PROTOCOL_VERSION:
        raise DistributedProtocolError("unsupported message version")
    for key in ("kind", "message_id", "sender", "recipient"):
        value = document.get(key)
        if not isinstance(value, str) or not value.strip():
            raise DistributedProtocolError(f"{key} must be a non-empty string")
    payload = document.get("payload")
    if not isinstance(payload, dict):
        raise DistributedProtocolError("payload must be an object")
    _reject_non_json(payload)


def _reject_non_json(value: object) -> None:
    if value is None or isinstance(value, (str, int, float, bool)):
        if isinstance(value, float) and value != value:
            raise DistributedProtocolError("payload contains NaN")
        return
    if isinstance(value, list):
        for item in value:
            _reject_non_json(item)
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise DistributedProtocolError("payload keys must be strings")
            _reject_non_json(item)
        return
    raise DistributedProtocolError("payload contains a non-JSON value")


def assert_loopback(host: str, *, external_network: bool, allowlist: tuple[str, ...]) -> None:
    if host not in allowlist:
        raise DistributedProtocolError(f"{host} is not in the allowlist")
    if not external_network and host not in LOOPBACK_HOSTS:
        raise DistributedProtocolError("external network is disabled")
