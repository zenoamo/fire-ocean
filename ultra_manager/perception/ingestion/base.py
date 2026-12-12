"""Size checks shared by loaders."""

from __future__ import annotations

from ultra_manager.perception.records import EmptyInput, InputTooLarge


def require_text(text: str, *, max_chars: int, step: str = "ingestion") -> str:
    if text is None or not str(text).strip():
        raise EmptyInput(step, "input is empty")
    if len(text) > max_chars:
        raise InputTooLarge(step, f"input has {len(text)} characters; limit is {max_chars}")
    return text


def read_bounded(path, *, max_bytes: int) -> bytes:
    chunks = []
    total = 0
    with open(path, "rb") as handle:
        while True:
            block = handle.read(65536)
            if not block:
                break
            total += len(block)
            if total > max_bytes:
                raise InputTooLarge("ingestion", f"file exceeds {max_bytes} bytes")
            chunks.append(block)
    if total == 0:
        raise EmptyInput("ingestion", "file is empty")
    return b"".join(chunks)
