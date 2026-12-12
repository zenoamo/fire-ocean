"""Audio container metadata. This module does not transcribe speech."""

from __future__ import annotations

import wave
from pathlib import Path

from ultra_manager.perception.ingestion.base import read_bounded
from ultra_manager.perception.records import PerceptionError, SourceDocument, stable_id


def load_audio(path: Path, *, max_bytes: int) -> SourceDocument:
    raw = read_bounded(path, max_bytes=max_bytes)
    info = inspect_audio(path, raw)
    return SourceDocument(
        data_id=stable_id("audio", path.name, info.get("format"), len(raw)),
        source_type="audio",
        source_id=Path(path).name,
        raw_reference=str(path),
        normalized_content="",
        timestamp=None,
        metadata={
            **info,
            "byte_length": len(raw),
            "recognition_model": None,
            "recognition_status": "unsupported",
            "transcript": None,
            "note": "no transcript was produced",
        },
    )


def inspect_audio(path: Path, raw: bytes) -> dict:
    if raw.startswith(b"RIFF") and raw[8:12] == b"WAVE":
        with wave.open(str(path), "rb") as handle:
            return {
                "format": "wav",
                "channels": handle.getnchannels(),
                "sample_rate_hz": handle.getframerate(),
                "sample_width_bytes": handle.getsampwidth(),
                "frame_count": handle.getnframes(),
            }
    raise PerceptionError("ingestion", "only wav headers are read; no transcript was produced")
