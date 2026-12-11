"""Stage 8: durable, append-only episodic memory.

This module stores observations separately from the relation graph.  A stored
episode is not automatically a verified fact: provenance and the original
text are retained so later stages can reassess it.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Iterable
from uuid import uuid4

_MAX_TEXT = 100_000
_MAX_SOURCE = 2_000
_MAX_TAGS = 64


class MemoryCorruptionError(ValueError):
    """Raised when an existing memory file cannot be read safely."""


@dataclass(frozen=True)
class Episode:
    episode_id: str
    observed_at: str
    source: str
    text: str
    tags: tuple[str, ...] = ()


class EpisodicMemory:
    """Small append-only JSONL store with explicit provenance.

    Writes are flushed and fsynced before returning.  Existing malformed
    records fail closed rather than being silently discarded.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, text: str, *, source: str, tags: Iterable[str] = ()) -> Episode:
        if not isinstance(text, str) or not text.strip() or len(text) > _MAX_TEXT:
            raise ValueError(f"text must contain 1..{_MAX_TEXT} characters")
        if not isinstance(source, str) or not source.strip() or len(source) > _MAX_SOURCE:
            raise ValueError(f"source must contain 1..{_MAX_SOURCE} characters")
        clean_tags = tuple(dict.fromkeys(str(tag).strip() for tag in tags if str(tag).strip()))
        if len(clean_tags) > _MAX_TAGS or any(len(tag) > 128 for tag in clean_tags):
            raise ValueError("tags exceed the configured limits")

        episode = Episode(
            episode_id=str(uuid4()),
            observed_at=datetime.now(timezone.utc).isoformat(),
            source=source,
            text=text,
            tags=clean_tags,
        )
        encoded = json.dumps(asdict(episode), ensure_ascii=False, separators=(",", ":"))
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(encoded + "\n")
            stream.flush()
            import os
            os.fsync(stream.fileno())
        return episode

    def episodes(self) -> list[Episode]:
        if not self.path.exists():
            return []
        result: list[Episode] = []
        with self.path.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    raw = json.loads(line)
                    result.append(Episode(
                        episode_id=str(raw["episode_id"]),
                        observed_at=str(raw["observed_at"]),
                        source=str(raw["source"]),
                        text=str(raw["text"]),
                        tags=tuple(str(tag) for tag in raw.get("tags", ())),
                    ))
                except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                    raise MemoryCorruptionError(
                        f"invalid memory record at line {line_number}"
                    ) from exc
        return result

    def search(self, query: str, *, limit: int = 20) -> list[Episode]:
        if limit < 1:
            raise ValueError("limit must be positive")
        needle = query.casefold().strip()
        if not needle:
            return []
        matches = [
            episode for episode in self.episodes()
            if needle in episode.text.casefold()
            or any(needle in tag.casefold() for tag in episode.tags)
        ]
        return matches[-limit:][::-1]
