"""Video bytes are counted. No frame in this file is recognized."""

from __future__ import annotations

from pathlib import Path

from ultra_manager.perception.ingestion.base import read_bounded
from ultra_manager.perception.records import SourceDocument, stable_id


def load_video(path: Path, *, max_bytes: int) -> SourceDocument:
    raw = read_bounded(path, max_bytes=max_bytes)
    return SourceDocument(
        data_id=stable_id("vid", Path(path).name, len(raw)),
        source_type="video",
        source_id=Path(path).name,
        raw_reference=str(path),
        normalized_content="",
        timestamp=None,
        metadata={
            "byte_length": len(raw),
            "recognition_status": "unsupported",
            "frames": None,
            "recognized_objects": None,
            "transcript": None,
            "note": "video decoding and frame recognition are not connected",
        },
    )
