"""HARU layer 11: interface / API facade.

New implementation, started 2026-12-14; see ``docs/haru.md``
for the honest status.  Version 0.1.0; ``haru-language-v1``
is unchanged.

``HaruSystem`` is the single entry point over the layers
below: gated memory (layer 4), hypothesis verification
(layer 3b, ``haru_reason.verify``), external ingestion
(layer 10), and operations (layer 12: config limits,
integrity, backup, event log).  It deliberately does NOT
import the knowledge / backward-reasoning layers: the
facade is built directly on ``HaruMemory`` + ``verify`` so
it stays decoupled from concurrent layer work.
``explain`` is therefore verify-based (verdict, inference
path, supporting/counter evidence, live contradictions),
not a backward-chaining explanation.

Contract:

- Every return value is JSON-serializable (plain dicts /
  lists / strings / numbers / bools / None).
- Resource limits from ``HaruConfig`` are enforced BEFORE
  admission; an oversize ingest raises ``InputTooLarge``
  and leaves memory unchanged.
- Gate refusal on ``ingest`` raises ``AdmissionRefused``
  carrying the gate decision and full report dict.
  External ingestion instead returns its outcome dict
  (``admitted`` / ``quarantined`` / ``refused``), because
  quarantine of untrusted data is an expected outcome, not
  an exception; memory is unchanged unless admitted.
- ``verify`` / ``explain`` run over the live view only
  (non-duplicate, non-superseded records) with provenance,
  so independence is counted by dependency roots exactly as
  in ``haru_reason``.  Acceptance still requires >=2
  verified roots and no counterevidence; nothing here
  upgrades held material or labels (e.g. external
  ``reliability=primary``) into trust.
- Optional ``logger`` callback receives structured event
  dicts (``ingest_admitted`` / ``ingest_refused`` /
  ``ingest_quarantined`` / ``checkpoint`` / ``restore`` /
  ``backup`` / ``restore_backup``).  No global logging
  configuration is imposed; logger exceptions are swallowed
  (see ``haru_ops.emit_event``).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional, Union

from .haru_external import (
    ExternalDocument,
    external_document_from_page,
    ingest_external as _ingest_external,
    prepared_external_text,
)
from .haru_gate import GateRefusal, validate_memory
from .haru_language import HARU_LANGUAGE_ID, analyze
from .haru_memory import HaruMemory
from .haru_ops import (
    EventLogger,
    HaruConfig,
    ResourceLimitExceeded,
    backup as _backup,
    check_input_limits,
    emit_event,
    integrity_check,
    restore_backup as _restore_backup,
)
from .haru_provenance import Observation
from .haru_reason import verify as _verify

__all__ = [
    "HaruSystem",
    "HaruError",
    "AdmissionRefused",
    "InputTooLarge",
    "InvalidInput",
    "VERSION",
    "LAYER_VERSIONS",
]

VERSION = "0.1.0"
LAYER_ID = "haru-api-v1"
LAYER_VERSIONS = {
    "language": HARU_LANGUAGE_ID,  # haru-language-v1
    "external": "haru-external-v1",
    "api": LAYER_ID,
    "ops": "haru-ops-v1",
    "memory_checkpoint": "haru-memory-v1",
}


class HaruError(Exception):
    """Base class for facade errors."""


class InvalidInput(HaruError, ValueError):
    """Caller input is malformed (type, emptiness, bad fields)."""


class InputTooLarge(HaruError, ValueError):
    """A configured resource limit would be exceeded.

    Carries ``limit`` / ``limit_value`` / ``actual``; memory
    is unchanged when this is raised.
    """

    def __init__(self, limit: str, limit_value: int,
                 actual: int) -> None:
        super().__init__(
            f"input exceeds {limit}={limit_value} (got {actual})")
        self.limit = limit
        self.limit_value = limit_value
        self.actual = actual

    def to_dict(self) -> dict[str, Any]:
        return {"error": "InputTooLarge", "limit": self.limit,
                "limit_value": self.limit_value,
                "actual": self.actual}


class AdmissionRefused(HaruError):
    """The validation gate refused an ingest; memory unchanged.

    ``decision`` is the gate decision (FAIL / HOLD /
    UNVERIFIED); ``report`` is the full gate report dict.
    """

    def __init__(self, report: Any) -> None:
        # Accept a GateReport or its dict form.
        self.report: dict[str, Any] = (
            report.to_dict() if hasattr(report, "to_dict")
            else dict(report))
        self.decision: str = self.report.get("decision", "FAIL")
        super().__init__(
            f"gate {self.decision}: admission refused")

    @property
    def gate_decision(self) -> str:
        return self.decision

    def to_dict(self) -> dict[str, Any]:
        return {"error": "AdmissionRefused",
                "decision": self.decision,
                "report": self.report}


class HaruSystem:
    """Facade over HARU memory + reasoning + external + ops."""

    def __init__(self,
                 config: Optional[Union[HaruConfig,
                                        dict[str, Any]]] = None,
                 memory: Optional[HaruMemory] = None,
                 logger: Optional[EventLogger] = None) -> None:
        if config is None:
            self._config = HaruConfig()
        elif isinstance(config, HaruConfig):
            self._config = config.validate()
        elif isinstance(config, dict):
            try:
                self._config = HaruConfig.from_dict(config)
            except ValueError as exc:
                raise InvalidInput(str(exc)) from exc
        else:
            raise InvalidInput(
                "config must be a HaruConfig, a dict, or None")
        if memory is not None and not isinstance(memory, HaruMemory):
            raise InvalidInput("memory must be a HaruMemory or None")
        self._memory = memory if memory is not None else HaruMemory()
        self._logger = logger
        # Session counters (this facade instance only; a
        # pre-filled memory starts at zero here).
        self._gate_stats = {"admitted": 0, "refused": 0,
                            "quarantined": 0}

    @property
    def memory(self) -> HaruMemory:
        """The underlying memory (for ops-layer integration)."""
        return self._memory

    @property
    def config(self) -> HaruConfig:
        return self._config

    # -- internals ----------------------------------------------------------

    def _emit(self, event: str, **fields: Any) -> None:
        emit_event(self._logger, {"event": event, **fields})

    def _check_limits(self, text: str, *,
                      count_claims: bool = True) -> None:
        """Enforce config limits before admission.

        Cheap limits (chars, records) are checked before the
        claim count so oversize input is refused without
        paying for extraction.  Raises ``InputTooLarge``;
        memory is untouched.
        """
        try:
            check_input_limits(
                self._config, text_chars=len(text),
                current_records=len(self._memory.records))
            if count_claims:
                check_input_limits(
                    self._config,
                    claim_count=len(analyze(text).claims))
        except ResourceLimitExceeded as exc:
            raise InputTooLarge(
                exc.limit, exc.limit_value, exc.actual) from exc

    @staticmethod
    def _require_text(text: Any, field_name: str = "text") -> str:
        if not isinstance(text, str) or not text.strip():
            raise InvalidInput(
                f"{field_name} must be a non-empty string")
        return text

    def _contradictions(self) -> list[dict[str, Any]]:
        return [c.to_dict() for c in self._memory.contradictions()]

    def _live_observations(self) -> list[Observation]:
        superseded = {r.supersedes for r in self._memory.records
                      if r.supersedes}
        return [Observation(text=r.source_text,
                            provenance=r.provenance)
                for r in self._memory.records
                if not r.is_duplicate
                and r.record_id not in superseded]

    # -- ingestion ----------------------------------------------------------

    def ingest(self, text: str,
               source_id: Optional[str] = None,
               derived_from: Any = (),
               origin_note: Optional[str] = None
               ) -> dict[str, Any]:
        """Gate-admit one observation text.

        Raises ``InvalidInput`` (malformed input),
        ``InputTooLarge`` (config limit), or
        ``AdmissionRefused`` (gate FAIL/HOLD/UNVERIFIED);
        in every refusal memory is unchanged.
        """
        self._require_text(text)
        self._check_limits(text)
        try:
            record = self._memory.add(
                text, source_id=source_id,
                derived_from=derived_from,
                origin_note=origin_note)
        except GateRefusal as refusal:
            self._gate_stats["refused"] += 1
            self._emit("ingest_refused",
                       gate_decision=refusal.report.decision,
                       source_id=source_id)
            raise AdmissionRefused(refusal.report) from refusal
        except ValueError as exc:
            raise InvalidInput(str(exc)) from exc
        self._gate_stats["admitted"] += 1
        self._emit("ingest_admitted", record_id=record.record_id,
                   evidence_id=record.evidence_id,
                   source_id=source_id,
                   duplicate=record.is_duplicate)
        return {
            "status": "admitted",
            "record_id": record.record_id,
            "evidence_id": record.evidence_id,
            "duplicate": record.is_duplicate,
            "record": record.to_dict(),
            "contradictions": self._contradictions(),
        }

    def ingest_external(self, doc: Any) -> dict[str, Any]:
        """Ingest an ExternalDocument (or Page-like dict).

        Returns the layer-10 outcome dict: ``admitted`` /
        ``quarantined`` (injection suspected; not in memory,
        never asserted support) / ``refused`` (gate).  Config
        limits still raise ``InputTooLarge`` before anything
        is stored, and malformed documents raise
        ``InvalidInput``.
        """
        if isinstance(doc, dict):
            try:
                doc = external_document_from_page(doc)
            except ValueError as exc:
                raise InvalidInput(str(exc)) from exc
        if not isinstance(doc, ExternalDocument):
            raise InvalidInput(
                "doc must be an ExternalDocument or a Page-like "
                "dict with url/text/fetched_at")
        self._check_limits(prepared_external_text(doc))
        result = _ingest_external(self._memory, doc)
        outcome = result.to_dict()
        if result.admitted:
            self._gate_stats["admitted"] += 1
            self._emit("ingest_admitted",
                       record_id=result.record_id,
                       evidence_id=result.evidence_id,
                       source_id=result.source_id,
                       external=True,
                       duplicate=result.duplicate)
        elif result.quarantined:
            self._gate_stats["quarantined"] += 1
            self._emit("ingest_quarantined",
                       source_id=result.source_id,
                       injection_reasons=list(
                           result.injection_reasons))
        else:
            self._gate_stats["refused"] += 1
            self._emit("ingest_refused",
                       gate_decision=result.gate_decision,
                       source_id=result.source_id, external=True)
        return outcome

    # -- reading / reasoning --------------------------------------------------

    def query(self, subject: str) -> dict[str, Any]:
        """Claims about ``subject`` with provenance and roots."""
        self._require_text(subject, "subject")
        return {"subject": subject,
                "results": self._memory.query(subject)}

    def verify(self, hypothesis: str) -> dict[str, Any]:
        """Verify a hypothesis against the live view."""
        self._require_text(hypothesis, "hypothesis")
        try:
            check_input_limits(self._config,
                               text_chars=len(hypothesis))
        except ResourceLimitExceeded as exc:
            raise InputTooLarge(
                exc.limit, exc.limit_value, exc.actual) from exc
        verdict = _verify(hypothesis, self._live_observations())
        return verdict.to_dict()

    def explain(self, conclusion: str) -> dict[str, Any]:
        """Verify-based explanation of a conclusion.

        No backward-chaining layer is imported (see module
        docstring): the explanation is the verdict's inference
        path plus supporting / counter / held evidence and the
        live contradictions, retained unresolved.
        """
        verdict = self.verify(conclusion)
        return {
            "conclusion": conclusion,
            "status": verdict["status"],
            "accepted": verdict["accepted"],
            "acceptance_reason": verdict["acceptance_reason"],
            "explanation": verdict["inference_path"],
            "supporting_evidence_ids":
                verdict["supporting_evidence_ids"],
            "counterevidence_ids": verdict["counterevidence_ids"],
            "held_evidence_ids": verdict["held_evidence_ids"],
            "independent_support_count":
                verdict["independent_support_count"],
            "support_roots": verdict["support_roots"],
            "contradictions": self._contradictions(),
            "causal_claim": False,
            "verdict": verdict,
        }

    def contradictions(self) -> list[dict[str, Any]]:
        """Live contradictions, held ambiguous, never resolved."""
        return self._contradictions()

    def status(self) -> dict[str, Any]:
        """Records, roots, gate stats, and layer versions."""
        stats = self._memory.stats()
        gate = validate_memory(self._memory)
        return {
            "version": VERSION,
            "language_id": HARU_LANGUAGE_ID,
            "layers": dict(LAYER_VERSIONS),
            "config": self._config.to_dict(),
            "records": stats["records"],
            "live_records": stats["live_records"],
            "duplicates": stats["duplicates"],
            "superseded": stats["superseded"],
            "sources": stats["sources"],
            "dependency_roots": stats["dependency_roots"],
            "verified_dependency_roots":
                stats["verified_dependency_roots"],
            "unverified_records": stats["unverified_records"],
            "contradictions": len(self._memory.contradictions()),
            "gate": {"decision": gate.decision,
                     "counts": gate.counts},
            "gate_stats": dict(self._gate_stats),
            "memory": stats,
        }

    def integrity_check(self) -> dict[str, Any]:
        """Layer-12 integrity report over the current memory."""
        return integrity_check(self._memory, logger=self._logger)

    # -- checkpoint / backup --------------------------------------------------

    def checkpoint(self) -> dict[str, Any]:
        """JSON-serializable memory checkpoint (haru-memory-v1)."""
        data = self._memory.checkpoint()
        self._emit("checkpoint", records=len(self._memory.records))
        return data

    def restore(self, data: Union[dict[str, Any], str]
                ) -> dict[str, Any]:
        """Replace memory from a checkpoint dict or JSON string.

        Atomic: the checkpoint is restored into a fresh
        memory first (strict validation + gate, via
        ``HaruMemory.restore``); on any failure
        ``InvalidInput`` is raised and the current memory is
        unchanged.
        """
        if isinstance(data, str):
            try:
                data = json.loads(data)
            except json.JSONDecodeError as exc:
                raise InvalidInput(
                    f"checkpoint is not valid JSON: {exc}") from exc
        if not isinstance(data, dict):
            raise InvalidInput(
                "checkpoint must be a dict or a JSON string")
        try:
            restored = HaruMemory.restore(data)
        except ValueError as exc:
            raise InvalidInput(str(exc)) from exc
        self._memory = restored
        self._emit("restore", records=len(restored.records))
        return {"status": "restored",
                "records": len(restored.records)}

    @classmethod
    def from_checkpoint(cls, data: Union[dict[str, Any], str],
                        config: Optional[Union[HaruConfig,
                                               dict[str, Any]]] = None,
                        logger: Optional[EventLogger] = None
                        ) -> "HaruSystem":
        """Build a new system from a checkpoint dict / JSON string."""
        system = cls(config=config, logger=logger)
        system.restore(data)
        return system

    def backup(self, path: Union[str, Path]) -> dict[str, Any]:
        """Atomic, integrity-checked backup (layer 12)."""
        result = _backup(self._memory, path, logger=self._logger)
        return result

    def restore_backup(self, path: Union[str, Path]
                       ) -> dict[str, Any]:
        """Replace memory from a verified backup file.

        The backup is fully verified before the swap, so a
        corrupted backup raises (``haru_ops.BackupError``)
        and leaves the current memory unchanged.
        """
        restored = _restore_backup(path, logger=self._logger)
        self._memory = restored
        return {"status": "restored",
                "records": len(restored.records)}
