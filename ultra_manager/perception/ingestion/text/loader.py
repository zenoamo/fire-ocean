"""Read text without changing it. Large files stop at the configured cap."""

from __future__ import annotations

from pathlib import Path

from ultra_manager.perception.ingestion.base import read_bounded, require_text
from ultra_manager.perception.records import PerceptionError, SourceDocument, stable_id


def load_text(text: str, *, source_id: str, max_chars: int, timestamp: str | None = None) -> SourceDocument:
    body = require_text(text, max_chars=max_chars)
    return _document(body, source_id=source_id, raw_reference="inline", timestamp=timestamp)


def load_text_file(path: Path, *, max_chars: int, max_bytes: int, timestamp: str | None = None) -> SourceDocument:
    raw = read_bounded(path, max_bytes=max_bytes)
    try:
        text = raw.decode("utf-8")
    except UnicodeError as exc:
        raise PerceptionError("ingestion", "text file is not utf-8") from exc
    body = require_text(text, max_chars=max_chars)
    return _document(body, source_id=Path(path).name, raw_reference=str(path), timestamp=timestamp)


def _document(text: str, *, source_id: str, raw_reference: str, timestamp: str | None) -> SourceDocument:
    return SourceDocument(
        data_id=stable_id("doc", source_id, text[:200], len(text)),
        source_type="text",
        source_id=source_id,
        raw_reference=raw_reference,
        normalized_content=text,
        timestamp=timestamp,
        metadata={"original_preserved": True},
        original_text=text,
    )
