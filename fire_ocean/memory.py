"""Transactional SQLite-backed episodic memory for Stage 8.

Observations are immutable records, not verified facts. SQLite provides atomic
commits, WAL recovery and safe concurrent readers/writers. Each operation uses
a short-lived connection so instances can be shared across threads/processes.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from typing import Iterable, Iterator
from uuid import uuid4

_SCHEMA_VERSION = 1
_MAX_TEXT = 100_000
_MAX_SOURCE = 2_000
_MAX_TAGS = 64


class MemoryCorruptionError(ValueError):
    """Raised when the on-disk memory database is invalid or unsupported."""


@dataclass(frozen=True)
class Episode:
    episode_id: str
    observed_at: str
    source: str
    text: str
    tags: tuple[str, ...] = ()


class EpisodicMemory:
    """Durable episodic store backed by SQLite.

    The database is created on first use. Existing files are never silently
    overwritten. Use a dedicated database path such as data/memory.sqlite3.
    """

    def __init__(self, path: str | Path, *, busy_timeout_ms: int = 5_000) -> None:
        self.path = Path(path)
        if busy_timeout_ms < 0:
            raise ValueError("busy_timeout_ms cannot be negative")
        self.busy_timeout_ms = busy_timeout_ms
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(
            self.path,
            timeout=self.busy_timeout_ms / 1000,
            isolation_level=None,
        )
        connection.row_factory = sqlite3.Row
        connection.execute(f"PRAGMA busy_timeout={self.busy_timeout_ms}")
        connection.execute("PRAGMA foreign_keys=ON")
        connection.execute("PRAGMA synchronous=FULL")
        return connection

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        connection = self._connect()
        try:
            yield connection
        finally:
            connection.close()

    def _initialize(self) -> None:
        try:
            with self._connection() as connection:
                connection.execute("PRAGMA journal_mode=WAL")
                connection.execute("BEGIN IMMEDIATE")
                connection.execute(
                    """CREATE TABLE IF NOT EXISTS metadata (
                        key TEXT PRIMARY KEY,
                        value TEXT NOT NULL
                    )"""
                )
                connection.execute(
                    """CREATE TABLE IF NOT EXISTS episodes (
                        episode_id TEXT PRIMARY KEY,
                        observed_at TEXT NOT NULL,
                        source TEXT NOT NULL,
                        text TEXT NOT NULL,
                        tags_json TEXT NOT NULL
                    )"""
                )
                connection.execute(
                    """CREATE TABLE IF NOT EXISTS discovery_candidates (
                        subject TEXT NOT NULL,
                        relation TEXT NOT NULL,
                        context TEXT NOT NULL,
                        uncertainty REAL NOT NULL CHECK (
                            uncertainty >= 0 AND uncertainty <= 1
                        ),
                        information_gain REAL NOT NULL CHECK (
                            information_gain >= 0 AND information_gain <= 1
                        ),
                        reason TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        PRIMARY KEY(subject, relation, context)
                    )"""
                )
                connection.execute(
                    "CREATE INDEX IF NOT EXISTS idx_episodes_observed_at "
                    "ON episodes(observed_at)"
                )
                row = connection.execute(
                    "SELECT value FROM metadata WHERE key='schema_version'"
                ).fetchone()
                if row is None:
                    connection.execute(
                        "INSERT INTO metadata(key, value) VALUES('schema_version', ?)",
                        (str(_SCHEMA_VERSION),),
                    )
                elif int(row["value"]) != _SCHEMA_VERSION:
                    raise MemoryCorruptionError(
                        f"unsupported memory schema version: {row['value']}"
                    )
                connection.commit()
        except (sqlite3.DatabaseError, OSError, ValueError) as exc:
            if isinstance(exc, MemoryCorruptionError):
                raise
            raise MemoryCorruptionError("could not initialize memory database") from exc

    @staticmethod
    def _validate_text(text: str, *, field: str, maximum: int) -> str:
        if not isinstance(text, str) or not text.strip() or len(text) > maximum:
            raise ValueError(f"{field} must contain 1..{maximum} characters")
        return text

    def append(self, text: str, *, source: str, tags: Iterable[str] = ()) -> Episode:
        self._validate_text(text, field="text", maximum=_MAX_TEXT)
        self._validate_text(source, field="source", maximum=_MAX_SOURCE)
        if isinstance(tags, (str, bytes)):
            raise TypeError("tags must be an iterable of strings, not a string")
        raw_tags = tuple(tags)
        if any(not isinstance(tag, str) for tag in raw_tags):
            raise TypeError("every tag must be a string")
        clean_tags = tuple(dict.fromkeys(tag.strip() for tag in raw_tags if tag.strip()))
        if len(clean_tags) > _MAX_TAGS or any(len(tag) > 128 for tag in clean_tags):
            raise ValueError("tags exceed the configured limits")

        episode = Episode(
            episode_id=str(uuid4()),
            observed_at=datetime.now(timezone.utc).isoformat(),
            source=source,
            text=text,
            tags=clean_tags,
        )
        try:
            with self._connect() as connection:
                connection.execute("BEGIN IMMEDIATE")
                connection.execute(
                    """INSERT INTO episodes
                       (episode_id, observed_at, source, text, tags_json)
                       VALUES (?, ?, ?, ?, ?)""",
                    (episode.episode_id, episode.observed_at, episode.source,
                     episode.text, json.dumps(episode.tags, ensure_ascii=False)),
                )
                connection.commit()
        except sqlite3.DatabaseError as exc:
            raise OSError("failed to commit episodic memory") from exc
        return episode

    def episodes(self, *, limit: int | None = None) -> list[Episode]:
        if limit is not None and (not isinstance(limit, int) or isinstance(limit, bool) or limit < 1):
            raise ValueError("limit must be a positive integer or None")
        sql = (
            "SELECT episode_id, observed_at, source, text, tags_json "
            "FROM episodes ORDER BY observed_at, episode_id"
        )
        params: tuple[object, ...] = ()
        if limit is not None:
            sql += " LIMIT ?"
            params = (limit,)
        try:
            with self._connect() as connection:
                rows = connection.execute(sql, params).fetchall()
            return [
                Episode(
                    episode_id=row["episode_id"],
                    observed_at=row["observed_at"],
                    source=row["source"],
                    text=row["text"],
                    tags=tuple(json.loads(row["tags_json"])),
                )
                for row in rows
            ]
        except (sqlite3.DatabaseError, TypeError, json.JSONDecodeError) as exc:
            raise MemoryCorruptionError("could not read episodic memory") from exc

    def search(self, query: str, *, limit: int = 20) -> list[Episode]:
        if not isinstance(query, str):
            raise TypeError("query must be a string")
        if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
            raise ValueError("limit must be a positive integer")
        needle = query.casefold().strip()
        if not needle:
            return []
        matches = [
            episode for episode in self.episodes()
            if needle in episode.text.casefold()
            or any(needle in tag.casefold() for tag in episode.tags)
        ]
        return matches[-limit:][::-1]

    def upsert_discovery(
        self, *, subject: str, relation: str, context: str,
        uncertainty: float, information_gain: float, reason: str,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                """INSERT INTO discovery_candidates
                   (subject, relation, context, uncertainty, information_gain,
                    reason, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(subject, relation, context) DO UPDATE SET
                     uncertainty=excluded.uncertainty,
                     information_gain=excluded.information_gain,
                     reason=excluded.reason,
                     updated_at=excluded.updated_at
                   WHERE excluded.uncertainty * excluded.information_gain >
                         discovery_candidates.uncertainty *
                         discovery_candidates.information_gain""",
                (subject, relation, context, uncertainty, information_gain, reason, now),
            )
            connection.commit()

    def discovery_items(self) -> list[dict[str, object]]:
        with self._connect() as connection:
            rows = connection.execute(
                """SELECT subject, relation, context, uncertainty,
                          information_gain, reason
                   FROM discovery_candidates"""
            ).fetchall()
        return [dict(row) for row in rows]

    def discard_discovery(self, *, subject: str, relation: str, context: str) -> None:
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                "DELETE FROM discovery_candidates WHERE subject=? AND relation=? AND context=?",
                (subject, relation, context),
            )
            connection.commit()

    def integrity_check(self) -> bool:
        """Run SQLite's structural integrity check."""
        try:
            with self._connect() as connection:
                rows = connection.execute("PRAGMA integrity_check").fetchall()
            return len(rows) == 1 and rows[0][0] == "ok"
        except sqlite3.DatabaseError as exc:
            raise MemoryCorruptionError("memory integrity check failed") from exc
