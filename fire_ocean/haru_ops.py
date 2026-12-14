"""HARU layer 12: operations (config, limits, integrity, backup).

New implementation, started 2026-12-14; see ``docs/haru.md``
for the honest status.  Version 0.1.0; ``haru-language-v1``
is unchanged.

Scope: resource-limit configuration and enforcement helpers,
an integrity check over a ``HaruMemory``, atomic backup /
verified restore, and structured event logging hooks.  This
layer imposes no global logging configuration: callers may
pass a ``logger`` callback receiving one structured event
dict per operation (``{"event": ..., ...}``; no timestamp is
added -- stamping time is the caller's logger's job, which
keeps this layer deterministic).  A logger that raises does
not break the operation it was observing: the event is
emitted after the state change, and logger exceptions are
swallowed so an admitted record never looks refused.

Backup format: a JSON envelope
``{"format": "haru-backup-v1", "version": "0.1.0",
"checkpoint": <haru-memory-v1 checkpoint>, "sha256": ...}``
where the hash covers the canonical JSON of the checkpoint.
The hash detects corruption/tampering of the file contents;
it is NOT a signature -- anyone can recompute it, and the
checkpoint itself carries no authenticity (see
``haru_memory``).  Restore therefore also runs the strict
``HaruMemory.restore`` validation and a full integrity
check, and refuses (``BackupError``) on any mismatch.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional, Union

from .haru_gate import PASS, validate_memory
from .haru_memory import HaruMemory
from .haru_provenance import record_dependency_roots

__all__ = [
    "HaruConfig",
    "HaruOpsError",
    "ResourceLimitExceeded",
    "BackupError",
    "EventLogger",
    "emit_event",
    "check_input_limits",
    "integrity_check",
    "backup",
    "restore_backup",
]

LAYER_ID = "haru-ops-v1"
BACKUP_FORMAT = "haru-backup-v1"
VERSION = "0.1.0"

EventLogger = Callable[[dict[str, Any]], None]


class HaruOpsError(Exception):
    """Base class for operations-layer errors."""


class ResourceLimitExceeded(HaruOpsError, ValueError):
    """A configured resource limit would be exceeded.

    Carries ``limit`` (the config field name), ``limit_value``
    and ``actual`` so facades can translate it into their own
    typed error without parsing the message.
    """

    def __init__(self, limit: str, limit_value: int,
                 actual: int) -> None:
        super().__init__(
            f"resource limit {limit}={limit_value} exceeded "
            f"by {actual}")
        self.limit = limit
        self.limit_value = limit_value
        self.actual = actual


class BackupError(HaruOpsError, ValueError):
    """Backup write/read/verification failure; nothing restored."""


@dataclass(frozen=True)
class HaruConfig:
    """Resource limits for a HARU system.

    Defaults (documented, deliberately modest for a local
    research system): ``max_input_chars=20000`` per ingested
    text, ``max_records=10000`` stored records,
    ``max_claims_per_text=200`` extracted claims per text.
    All must be positive ints; ``validate()`` runs on
    construction and raises ``ValueError`` otherwise.
    """

    max_input_chars: int = 20000
    max_records: int = 10000
    max_claims_per_text: int = 200

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> "HaruConfig":
        for name in ("max_input_chars", "max_records",
                     "max_claims_per_text"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(
                    f"{name} must be a positive int, not "
                    f"{type(value).__name__}")
            if value <= 0:
                raise ValueError(f"{name} must be positive: {value}")
        return self

    def to_dict(self) -> dict[str, int]:
        return {
            "max_input_chars": self.max_input_chars,
            "max_records": self.max_records,
            "max_claims_per_text": self.max_claims_per_text,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "HaruConfig":
        if not isinstance(data, dict):
            raise ValueError("config must be a dict")
        unknown = set(data) - {"max_input_chars", "max_records",
                               "max_claims_per_text"}
        if unknown:
            raise ValueError(
                f"unknown config keys: {sorted(unknown)}")
        return cls(**data)


def emit_event(logger: Optional[EventLogger],
               event: dict[str, Any]) -> None:
    """Deliver one structured event dict to ``logger``, if any.

    Logger exceptions are swallowed (see module docstring):
    observability must never change the outcome it observes.
    """
    if logger is None:
        return
    try:
        logger(dict(event))
    except Exception:
        pass


def check_input_limits(config: HaruConfig, *,
                       text_chars: Optional[int] = None,
                       current_records: Optional[int] = None,
                       claim_count: Optional[int] = None) -> None:
    """Raise ``ResourceLimitExceeded`` if any supplied size is over.

    Only the sizes actually supplied are checked, so callers
    can enforce cheap limits (chars, records) before paying
    for claim extraction, then check the claim count.  A
    refusal here must leave memory unchanged: check before
    admitting, never after.
    """
    if not isinstance(config, HaruConfig):
        raise ValueError("config must be a HaruConfig")
    if text_chars is not None \
            and text_chars > config.max_input_chars:
        raise ResourceLimitExceeded(
            "max_input_chars", config.max_input_chars, text_chars)
    if current_records is not None \
            and current_records >= config.max_records:
        raise ResourceLimitExceeded(
            "max_records", config.max_records, current_records + 1)
    if claim_count is not None \
            and claim_count > config.max_claims_per_text:
        raise ResourceLimitExceeded(
            "max_claims_per_text", config.max_claims_per_text,
            claim_count)


def integrity_check(memory: HaruMemory,
                    logger: Optional[EventLogger] = None
                    ) -> dict[str, Any]:
    """Verify a memory's internal consistency; return a report.

    Checks: the validation gate over the whole memory
    (``validate_memory``), exact checkpoint -> restore ->
    checkpoint round-trip equality, and dependency-root
    recomputation consistency (roots of the restored memory
    equal roots of the original, per record and in total,
    and agree with ``stats()``).  ``ok`` is True only when
    every check passes.  This verifies internal consistency
    and gate contracts, not truth or authenticity.

    Cost note (measured, docs/performance/
    HARDENING_BENCHMARK.md): ~98% of the time is inside
    ``validate_memory`` + ``HaruMemory.restore`` re-gating
    every record (gate/memory layers); the ops-layer work
    here is a few ms at 500 records.  The one redundancy
    removed in this layer: when the checkpoint round-trip
    is exact, the restored records' root inputs (sequence,
    record/evidence ids, provenance) are identical to the
    original's by construction, so recomputing their roots
    could only reproduce the original analysis; that
    recomputation is skipped in exactly that case and still
    performed (and compared) whenever the round-trip is not
    exact.  The ``stats()`` cross-check is kept.
    """
    if not isinstance(memory, HaruMemory):
        raise ValueError("memory must be a HaruMemory")
    errors: list[str] = []
    gate = validate_memory(memory)
    if gate.decision != PASS:
        errors.append(f"validate_memory gate: {gate.decision}")

    records = memory.records
    checkpoint = memory.checkpoint()
    round_trip_equal = False
    roots_consistent = False
    roots: list[str] = []
    try:
        restored = HaruMemory.restore(
            json.loads(json.dumps(checkpoint, ensure_ascii=False)))
        round_trip_equal = restored.checkpoint() == checkpoint
        if not round_trip_equal:
            errors.append("checkpoint round-trip is not exact")
        original = record_dependency_roots(records)
        roots = sorted(original.roots)
        if round_trip_equal:
            roots_match = True
        else:
            recomputed = record_dependency_roots(restored.records)
            roots_match = (
                original.roots == recomputed.roots
                and original.root_by_record
                == recomputed.root_by_record
                and original.unverified_record_ids
                == recomputed.unverified_record_ids)
        roots_consistent = (
            roots_match
            and memory.stats()["dependency_roots"] == len(roots))
        if not roots_consistent:
            errors.append("dependency-root recomputation differs")
    except Exception as exc:  # report, never raise, on bad state
        errors.append(f"checkpoint restore failed: {exc}")

    report = {
        "ok": not errors,
        "records": len(records),
        "gate_decision": gate.decision,
        "gate_counts": gate.counts,
        "checkpoint_round_trip_equal": round_trip_equal,
        "roots_consistent": roots_consistent,
        "dependency_roots": roots,
        "errors": errors,
    }
    emit_event(logger, {"event": "integrity_check",
                        "ok": report["ok"],
                        "records": report["records"]})
    return report


def _checkpoint_digest(checkpoint: dict[str, Any]) -> str:
    canonical = json.dumps(
        checkpoint, ensure_ascii=False, sort_keys=True,
        separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def backup(memory: HaruMemory,
           path: Union[str, Path],
           logger: Optional[EventLogger] = None) -> dict[str, Any]:
    """Write an integrity-checked backup atomically (tmp+rename).

    Refuses (``BackupError``, nothing written) when the
    memory fails its integrity check: a backup of corrupt
    state would only launder it.  The temporary file lives in
    the destination directory so ``os.replace`` is atomic on
    the same filesystem; it is removed on failure.
    """
    if not isinstance(memory, HaruMemory):
        raise ValueError("memory must be a HaruMemory")
    destination = Path(path)
    report = integrity_check(memory)
    if not report["ok"]:
        raise BackupError(
            "refusing to back up memory that fails integrity: "
            + "; ".join(report["errors"]))
    checkpoint = memory.checkpoint()
    envelope = {
        "format": BACKUP_FORMAT,
        "version": VERSION,
        "checkpoint": checkpoint,
        "sha256": _checkpoint_digest(checkpoint),
    }
    payload = json.dumps(envelope, ensure_ascii=False,
                         sort_keys=True, indent=2) + "\n"
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp_name: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8",
                dir=str(destination.parent),
                prefix=destination.name + ".tmp-",
                delete=False) as handle:
            tmp_name = handle.name
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, destination)
        tmp_name = None
    except OSError as exc:
        raise BackupError(f"backup write failed: {exc}") from exc
    finally:
        if tmp_name is not None:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
    result = {
        "path": str(destination),
        "records": len(memory.records),
        "sha256": envelope["sha256"],
        "bytes": len(payload.encode("utf-8")),
    }
    emit_event(logger, {"event": "backup", **result})
    return result


def restore_backup(path: Union[str, Path],
                   logger: Optional[EventLogger] = None
                   ) -> HaruMemory:
    """Restore a backup, verifying integrity before returning it.

    Refuses with ``BackupError`` on: unreadable/invalid JSON,
    wrong envelope format or keys, sha256 mismatch (corrupted
    or tampered contents), a checkpoint that fails strict
    ``HaruMemory.restore``, or a restored memory that fails
    ``integrity_check``.  Nothing is partially restored: the
    caller keeps whatever memory it already had.
    """
    source = Path(path)
    try:
        raw = source.read_text(encoding="utf-8")
    except OSError as exc:
        raise BackupError(f"backup unreadable: {exc}") from exc
    try:
        envelope = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise BackupError(f"backup is not valid JSON: {exc}") from exc
    if not isinstance(envelope, dict):
        raise BackupError("backup envelope must be a JSON object")
    unknown = set(envelope) - {"format", "version",
                               "checkpoint", "sha256"}
    if unknown:
        raise BackupError(
            f"unknown backup keys: {sorted(unknown)}")
    if envelope.get("format") != BACKUP_FORMAT:
        raise BackupError(
            f"unknown backup format: {envelope.get('format')!r}")
    checkpoint = envelope.get("checkpoint")
    if not isinstance(checkpoint, dict):
        raise BackupError("backup checkpoint must be an object")
    if envelope.get("sha256") != _checkpoint_digest(checkpoint):
        raise BackupError(
            "backup sha256 mismatch: contents are corrupted "
            "or were tampered with")
    try:
        memory = HaruMemory.restore(checkpoint)
    except ValueError as exc:
        raise BackupError(
            f"backup checkpoint fails restore: {exc}") from exc
    report = integrity_check(memory)
    if not report["ok"]:
        raise BackupError(
            "restored backup fails integrity: "
            + "; ".join(report["errors"]))
    emit_event(logger, {"event": "restore_backup",
                        "path": str(source),
                        "records": len(memory.records)})
    return memory
