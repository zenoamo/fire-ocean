"""Image bytes are identified. Nothing in this file recognizes depicted objects."""

from __future__ import annotations

import struct
from pathlib import Path

from ultra_manager.perception.ingestion.base import read_bounded
from ultra_manager.perception.records import PerceptionError, SourceDocument, stable_id


def load_image(path: Path, *, max_bytes: int) -> SourceDocument:
    raw = read_bounded(path, max_bytes=max_bytes)
    info = inspect_image(raw)
    return SourceDocument(
        data_id=stable_id("img", path.name, info["width"], info["height"], len(raw)),
        source_type="image_metadata",
        source_id=Path(path).name,
        raw_reference=str(path),
        normalized_content="",
        timestamp=None,
        metadata={
            **info,
            "byte_length": len(raw),
            "recognition_model": None,
            "recognition_status": "unsupported",
            "recognized_objects": None,
            "note": "file identity and header geometry only; the picture was not interpreted",
        },
    )


def inspect_image(raw: bytes) -> dict:
    if raw.startswith(b"\x89PNG\r\n\x1a\n") and len(raw) >= 24:
        width, height = struct.unpack(">II", raw[16:24])
        return {"format": "png", "width": width, "height": height}
    if raw.startswith(b"\xff\xd8\xff"):
        found = _jpeg_size(raw)
        if found is None:
            raise PerceptionError("ingestion", "jpeg header has no size")
        return {"format": "jpeg", "width": found[0], "height": found[1]}
    if raw.startswith(b"GIF87a") or raw.startswith(b"GIF89a"):
        width, height = struct.unpack("<HH", raw[6:10])
        return {"format": "gif", "width": width, "height": height}
    raise PerceptionError("ingestion", "unsupported or truncated image")


def _jpeg_size(raw: bytes) -> tuple[int, int] | None:
    index = 2
    while index + 8 < len(raw):
        if raw[index] != 0xFF:
            index += 1
            continue
        marker = raw[index + 1]
        index += 2
        if marker in {0xD8, 0xD9}:
            continue
        if index + 2 > len(raw):
            return None
        size = struct.unpack(">H", raw[index : index + 2])[0]
        if marker in {0xC0, 0xC1, 0xC2} and index + 7 <= len(raw):
            height, width = struct.unpack(">HH", raw[index + 3 : index + 7])
            return width, height
        index += size
    return None
