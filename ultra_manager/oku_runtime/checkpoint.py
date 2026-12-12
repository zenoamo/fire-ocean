"""JSON checkpoints with a SHA-256 of the payload.

A mismatched or truncated file is refused. The payload is not repaired.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


class CheckpointError(ValueError):
    """The checkpoint cannot be trusted."""


def _canonical(payload: dict) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def save_checkpoint(path: Path, payload: dict) -> Path:
    if not isinstance(payload, dict):
        raise CheckpointError("checkpoint payload must be an object")
    body = _canonical(payload)
    document = {
        "version": 1,
        "payload": payload,
        "sha256": hashlib.sha256(body.encode("utf-8")).hexdigest(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    return path


def load_checkpoint(path: Path) -> dict:
    document = _read_document(path)
    return document["payload"]


TASK_CHECKPOINT_FIELDS = (
    "checkpoint_id",
    "task_id",
    "node_id",
    "configuration_hash",
    "kernel_backend",
    "execution_state",
    "input_hash",
    "result_hash",
    "timestamp",
    "format_version",
)


def save_task_checkpoint(path: Path, payload: dict) -> Path:
    _require_task_payload(payload)
    body = _canonical(payload)
    document = {
        "version": 2,
        "payload": payload,
        "sha256": hashlib.sha256(body.encode("utf-8")).hexdigest(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    return path


def load_task_checkpoint(path: Path) -> dict:
    document = _read_document(path)
    if document.get("version") != 2:
        raise CheckpointError("task checkpoint version must be 2")
    payload = document["payload"]
    _require_task_payload(payload)
    if payload["execution_state"] != "completed":
        raise CheckpointError("incomplete checkpoint cannot be resumed")
    return payload


def _read_document(path: Path) -> dict:
    try:
        raw = path.read_text(encoding="utf-8")
        document = json.loads(raw)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise CheckpointError(f"checkpoint is unreadable: {exc}") from exc
    if not isinstance(document, dict):
        raise CheckpointError("checkpoint must be an object")
    payload = document.get("payload")
    recorded = document.get("sha256")
    if not isinstance(payload, dict) or not isinstance(recorded, str):
        raise CheckpointError("checkpoint is missing payload or sha256")
    actual = hashlib.sha256(_canonical(payload).encode("utf-8")).hexdigest()
    if actual != recorded:
        raise CheckpointError("checkpoint sha256 does not match the payload")
    return document


def _require_task_payload(payload: dict) -> None:
    if not isinstance(payload, dict):
        raise CheckpointError("checkpoint payload must be an object")
    missing = [key for key in TASK_CHECKPOINT_FIELDS if key not in payload]
    if missing:
        raise CheckpointError("incomplete checkpoint cannot be resumed")
    if payload.get("format_version") != 2:
        raise CheckpointError("incomplete checkpoint cannot be resumed")
    for key in TASK_CHECKPOINT_FIELDS:
        value = payload[key]
        if not isinstance(value, str) or not value.strip():
            if key == "format_version":
                continue
            raise CheckpointError("incomplete checkpoint cannot be resumed")
    if not isinstance(payload["format_version"], int):
        raise CheckpointError("incomplete checkpoint cannot be resumed")
