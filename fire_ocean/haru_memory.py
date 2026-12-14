"""HARU memory layer (layer 4): append-only evidence store.

New implementation, started 2026-12-14; see ``docs/haru.md``
for the honest status.  Builds on layers 1-3; nothing here
is a restoration.

Rules:

- Append-only.  Records are never overwritten or deleted;
  corrections are new records linked by ``supersedes``, and
  the superseded record stays in history.
- Identity is split in two.  ``evidence_id`` says *what*
  the evidence is: it is derived from content (whole text /
  span), so identical text from sources X and Y correctly
  shares one evidence id.  ``record_id``
  (``<evidence_id>#<sequence>``) says *which stored record*
  it is: one source instance of that evidence.  Anything
  pointing at a specific stored record -- ``supersedes``,
  ``duplicate_of``, and ``derived_from`` -- uses
  ``record_id``.  A bare evidence id in ``derived_from`` is
  legacy shorthand: on admission it is normalized to the
  ``record_id`` when exactly one earlier record carries that
  evidence id; when several earlier records carry it, or
  none does (external/future parent), it is kept bare and
  counts as a single unverified placeholder root -- never
  expanded to all matching records, and later records never
  retroactively resolve it (see ``haru_provenance``).
- Adding identical text again from the same source (or
  with unspecified provenance) is detected as a duplicate:
  recorded, flagged, and never counted as independent
  evidence.  Identical text from a *different* declared
  source is a separate record; dependency-root analysis
  (``haru_provenance``) decides independence.  Re-adding
  text whose earlier record has been superseded is *not* a
  duplicate of the dead record: it is a new live record
  (and any contradiction with the correction is visible).
- Corrections form a single chain per record: correcting
  an already-superseded record is refused (correct the
  live head instead; the error names it), so branching
  corrections cannot occur; correcting a duplicate record
  is refused pointing at the original; a same-text
  correction that would be flagged duplicate (e.g. same
  source) is refused as a no-op, because superseding the
  original while the correction is duplicate-excluded
  would make the evidence vanish from the live view.
- No public path bypasses the validation gate: ``add`` and
  ``add_correction`` run analyze -> organize -> gate
  internally and raise ``GateRefusal`` (memory unchanged) on
  FAIL / HOLD / UNVERIFIED -- including claimless text
  (empty / whitespace / punctuation-only), which is HOLD
  with reason "no claims" and never enters as a
  verified-root record.  ``_append`` is private and only
  called after a gate PASS or by ``restore`` after the same
  gate check.  Provenance (source / derivation) is stored
  per record and preserved by checkpoint/restore.
- Incremental: ``add`` analyzes only the new text.  Prior
  texts are not reprocessed.  ``stats()["texts_processed"]``
  counts storage analyses: one per admitted/restored record
  (the analysis whose claims are stored, passed through
  from the gate instead of re-analyzing in ``_append``).
  It does not count the gate's own recomputation analyses,
  which are validation overhead, nor refused admissions.
- ``checkpoint`` / ``restore`` round-trip exactly through
  JSON: restoring and checkpointing again yields the same
  checkpoint dict (including type-normalized forms such as
  stripped ``source_id`` and record-id ``derived_from``).
  Restore is strict and atomic: unknown keys are rejected,
  required keys and types are checked (``sequence`` must be
  an int, not bool/float/str; provenance and ``derived_from``
  wrong types raise ``ValueError``), and referential
  integrity is validated before appending anything: record
  ids recompute from evidence id + sequence, duplicates are
  rejected, every ``supersedes`` / ``duplicate_of`` target
  must be an earlier record, corrections do not branch or
  target duplicates, and duplicate flags must reproduce.
  Old checkpoints without ``record_id`` (bare evidence-id
  references) still restore when the target is unambiguous;
  ambiguous old references are refused, never guessed.
  Ambiguous bare ``derived_from`` in an old checkpoint
  restores as an unverified placeholder root, not inflated
  roots.  A plain checkpoint has no authenticity or
  signature: ``restore`` verifies internal consistency and
  gate contracts, not who produced it, and ``source_id``
  declarations are self-declared (see
  ``haru_provenance``).  For authenticity use
  ``checkpoint_signed(key)`` / ``restore_signed(data, key)``
  (``haru_signed`` envelope, verified before restore;
  tampered envelopes are rejected atomically and unsigned
  legacy checkpoints only with explicit
  ``allow_legacy=True``, surfaced as a warning in the
  returned ``SignedRestoreResult``).
- Contradictions are computed over the current view
  (non-duplicate, non-superseded records); superseded
  records remain visible in ``history``.  ``stats()``
  all-record fields count every stored record; ``live_*``
  fields describe the current view.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Optional

from .haru_context import Contradiction, IntegratedClaim, \
    detect_contradictions
from .haru_gate import PASS, GateRefusal, GateReport, \
    gate_observation
from .haru_language import analyze
from .haru_provenance import (
    Provenance,
    expected_duplicate_of,
    record_dependency_roots,
)
from .haru_signed import (
    TAMPERED,
    SignedMemoryError,
    TamperedCheckpointError,
    classify_checkpoint,
    sign_checkpoint,
)
from .haru_structure import HaruStructure, effective_time_words, \
    organize
from .haru_types import Claim, HaruLanguageResult, evidence_id_for

__all__ = ["HaruMemory", "MemoryRecord", "GateRefusal",
           "SignedRestoreResult", "SignedMemoryError",
           "TamperedCheckpointError"]


@dataclass(frozen=True)
class MemoryRecord:
    """One appended observation; immutable once stored."""

    sequence: int
    evidence_id: str
    source_text: str
    claims: tuple[Claim, ...]
    time_words: tuple[tuple[str, ...], ...]  # per claim, effective
    supersedes: Optional[str] = None  # record_id of target
    duplicate_of: Optional[str] = None  # record_id of original
    provenance: Provenance = Provenance()

    @property
    def record_id(self) -> str:
        """Which stored record this is (source instance).

        Distinct from ``evidence_id`` (what the evidence is):
        identical text recorded by X and Y shares an
        evidence id but has two record ids.
        """
        return f"{self.evidence_id}#{self.sequence}"

    @property
    def is_duplicate(self) -> bool:
        return self.duplicate_of is not None

    def to_dict(self) -> dict[str, Any]:
        return {
            "sequence": self.sequence,
            "record_id": self.record_id,
            "evidence_id": self.evidence_id,
            "source_text": self.source_text,
            "claims": [c.to_dict() for c in self.claims],
            "supersedes": self.supersedes,
            "duplicate_of": self.duplicate_of,
            "provenance": self.provenance.to_dict(),
        }


@dataclass(frozen=True)
class SignedRestoreResult:
    """Outcome of ``HaruMemory.restore_signed``.

    Returned only on success (rejection raises, atomically,
    before any restore).  ``status`` is ``SIGNED_OK`` or
    ``UNSIGNED_LEGACY`` (the latter only under explicit
    ``allow_legacy=True``, with ``warning`` set -- surface
    it; the history's authenticity is unverified).
    ``warning`` is ``None`` for a verified signed envelope.
    """

    memory: "HaruMemory"
    status: str
    warning: Optional[str] = None
    reason: str = ""


class HaruMemory:
    """Append-only HARU evidence memory."""

    def __init__(self) -> None:
        self._records: list[MemoryRecord] = []
        self._texts_processed = 0
        # Indexes, maintained only in _append (the single
        # append path for add / correction / restore), so
        # admission never scans all prior records: duplicate
        # detection touches only records sharing the evidence
        # id, target resolution and provenance normalization
        # are dict lookups, and the gate receives the prior-id
        # sets directly instead of rebuilt lists.
        self._by_record_id: dict[str, MemoryRecord] = {}
        self._by_evidence: dict[str, list[MemoryRecord]] = {}
        self._evidence_ids: set[str] = set()
        self._record_ids: set[str] = set()
        self._superseded: set[str] = set()
        self._successor: dict[str, str] = {}
        self._by_subject: dict[
            str, list[tuple[MemoryRecord, Claim]]] = {}
        # Root analyses cached by record count: records are
        # immutable and append-only, so the count is a valid
        # version key; any append changes it.
        self._root_cache: Optional[tuple[int, Any]] = None
        self._live_root_cache: Optional[tuple[int, Any]] = None
        # Counters for stats(), maintained in _append so a
        # stats call does not rescan every record.
        self._duplicate_count = 0
        self._superseded_count = 0
        self._live_count = 0
        self._source_ids: set[str] = set()
        self._live_source_counts: dict[str, int] = {}

    # -- writing ------------------------------------------------------------

    def _append(self, text: str,
                supersedes: Optional[str],
                provenance: Provenance,
                result: Optional[HaruLanguageResult] = None
                ) -> MemoryRecord:
        """Private append; callers must gate first.

        Not a public admission path: ``add`` /
        ``add_correction`` / ``restore`` all run the
        validation gate before reaching here.  ``result`` is
        the gate's storage analysis of ``text`` when the
        caller already computed it, so admission analyzes
        the text once for storage (``texts_processed``).
        """
        if result is None or result.source_text != text:
            result = analyze(text)
        self._texts_processed += 1
        evidence_id = evidence_id_for(text, 0, len(text))
        duplicate_of = self._expected_duplicate(
            evidence_id, provenance)
        record = MemoryRecord(
            sequence=len(self._records),
            evidence_id=evidence_id,
            source_text=text,
            claims=result.claims,
            time_words=tuple(
                effective_time_words(result, claim)
                for claim in result.claims),
            supersedes=supersedes,
            duplicate_of=duplicate_of,
            provenance=provenance,
        )
        self._records.append(record)
        self._by_record_id[record.record_id] = record
        self._by_evidence.setdefault(evidence_id, []).append(record)
        self._evidence_ids.add(evidence_id)
        self._record_ids.add(record.record_id)
        if provenance.source_specified:
            self._source_ids.add(provenance.source_id)  # type: ignore[arg-type]
        if record.is_duplicate:
            self._duplicate_count += 1
        else:
            self._live_count += 1
            if provenance.source_specified:
                source = provenance.source_id
                self._live_source_counts[source] = \
                    self._live_source_counts.get(source, 0) + 1  # type: ignore[index]
        if supersedes is not None:
            target = self._by_record_id.get(supersedes)
            if supersedes not in self._superseded \
                    and target is not None:
                self._superseded_count += 1
                if not target.is_duplicate:
                    self._live_count -= 1
                    target_source = target.provenance.source_id
                    if target.provenance.source_specified:
                        remaining = self._live_source_counts[
                            target_source] - 1  # type: ignore[index]
                        if remaining:
                            self._live_source_counts[
                                target_source] = remaining  # type: ignore[index]
                        else:
                            del self._live_source_counts[
                                target_source]  # type: ignore[arg-type]
            self._superseded.add(supersedes)
            self._successor[supersedes] = record.record_id
        for claim in record.claims:
            if claim.subject is not None:
                self._by_subject.setdefault(
                    claim.subject, []).append((record, claim))
        return record

    def _expected_duplicate(
            self, evidence_id: str,
            provenance: Provenance) -> Optional[str]:
        """``expected_duplicate_of`` over the indexed subset.

        Only prior records sharing ``evidence_id`` can be the
        duplicate target, and only records superseding one of
        them affect liveness, so the shared recomputation in
        ``haru_provenance`` is run over exactly those records
        (original order preserved) instead of all prior
        records.  Same function, same result, no scan of
        unrelated history.
        """
        candidates = self._by_evidence.get(evidence_id, [])
        if not candidates:
            return None
        subset = list(candidates)
        for candidate in candidates:
            successor_id = self._successor.get(candidate.record_id)
            if successor_id is not None:
                successor = self._by_record_id[successor_id]
                if successor.evidence_id != evidence_id:
                    subset.append(successor)
        subset.sort(key=lambda r: r.sequence)
        return expected_duplicate_of(
            subset, evidence_id, provenance)

    @staticmethod
    def _resolve_provenance(
            provenance: Optional[Provenance],
            source_id: Optional[str],
            derived_from: Any,
            origin_note: Optional[str]) -> Provenance:
        if provenance is not None:
            if not isinstance(provenance, Provenance):
                raise ValueError(
                    "provenance must be a Provenance instance")
            if source_id is not None or origin_note is not None \
                    or derived_from not in ((), []):
                raise ValueError(
                    "pass either provenance= or "
                    "source_id/derived_from/origin_note, not both")
            return provenance
        # Provenance validates types: a bare-string
        # derived_from is rejected, never char-split.
        return Provenance(
            source_id=source_id,
            derived_from=derived_from,
            origin_note=origin_note)

    def _normalize_derived(
            self, provenance: Provenance) -> Provenance:
        """Resolve bare evidence-id derived_from shorthand.

        Exactly one earlier record carrying the evidence id
        normalizes to that record's ``record_id``.  Ambiguous
        (several earlier), external, or future parents stay
        bare and count as one unverified placeholder root;
        they are never expanded and never retroactively
        resolved by later records.
        """
        if not provenance.derived_from:
            return provenance
        normalized: list[str] = []
        changed = False
        for parent in provenance.derived_from:
            if parent.startswith("ev:") and "#" not in parent:
                matches = self._by_evidence.get(parent, [])
                if len(matches) == 1:
                    normalized.append(matches[0].record_id)
                    changed = True
                    continue
            normalized.append(parent)
        if not changed:
            return provenance
        return Provenance(
            source_id=provenance.source_id,
            derived_from=tuple(normalized),
            origin_note=provenance.origin_note)

    def _gated_append(
            self, text: str,
            supersedes: Optional[str],
            provenance: Provenance,
            result: Optional[HaruLanguageResult] = None,
            structure: Optional[HaruStructure] = None
            ) -> tuple[MemoryRecord, GateReport]:
        """Gate once, then append; refusal leaves memory unchanged.

        Supplied ``result``/``structure`` objects (adversarial
        path via ``admit_to_memory``) are validated by the
        same single gate run; the storage analysis is passed
        to ``_append`` instead of re-analyzing.
        """
        if not isinstance(text, str):
            raise ValueError("observation text must be a string")
        provenance = self._normalize_derived(provenance)
        if result is None:
            result = analyze(text)
        if structure is None:
            structure = organize(result)
        own_evidence_id = evidence_id_for(text, 0, len(text))
        report = gate_observation(
            text, result=result, structure=structure,
            provenance=provenance,
            prior_evidence_ids=self._evidence_ids,
            prior_record_ids=self._record_ids,
            own_record_id=f"{own_evidence_id}#{len(self._records)}")
        if report.decision != PASS:
            raise GateRefusal(report)
        record = self._append(text, supersedes=supersedes,
                              provenance=provenance,
                              result=result)
        return record, report

    def add(self, text: str,
            source_id: Optional[str] = None,
            derived_from: Any = (),
            origin_note: Optional[str] = None,
            provenance: Optional[Provenance] = None
            ) -> MemoryRecord:
        """Gate, then append an observation.

        Raises ``GateRefusal`` (carrying the ``GateReport``)
        on FAIL / HOLD / UNVERIFIED; memory is unchanged.
        There is no public ungated append.  Passing both
        ``provenance=`` and ``source_id``/``derived_from``/
        ``origin_note`` is a ``ValueError``.
        """
        record, _ = self._gated_append(
            text, supersedes=None,
            provenance=self._resolve_provenance(
                provenance, source_id, derived_from, origin_note))
        return record

    def _resolve_record_id(self, target: str) -> str:
        """Resolve a correction target to a record_id.

        A ``record_id`` (``<evidence_id>#<sequence>``) names
        exactly one record.  A bare ``evidence_id`` is accepted
        for backward compatibility only when exactly one
        record carries it; if several do (same text, different
        sources), the target is ambiguous and refused -- the
        caller must name the record, HARU never guesses.
        """
        if not isinstance(target, str):
            raise ValueError("correction target must be a string")
        if target in self._by_record_id:
            return target
        matches = self._by_evidence.get(target, [])
        if len(matches) == 1:
            return matches[0].record_id
        if len(matches) > 1:
            raise ValueError(
                f"ambiguous evidence_id {target}: "
                f"{len(matches)} records carry it "
                f"({', '.join(r.record_id for r in matches)}); "
                f"name the record_id to correct")
        raise KeyError(f"unknown record/evidence id: {target}")

    def _live_head(self, record_id: str) -> str:
        """Follow supersedes links forward to the live head."""
        seen = set()
        while record_id in self._successor \
                and record_id not in seen:
            seen.add(record_id)
            record_id = self._successor[record_id]
        return record_id

    def add_correction(self, target_id: str,
                       text: str,
                       source_id: Optional[str] = None,
                       derived_from: Any = (),
                       origin_note: Optional[str] = None,
                       provenance: Optional[Provenance] = None
                       ) -> MemoryRecord:
        """Gate, then append a correction superseding a record.

        ``target_id`` is a ``record_id``; a bare ``evidence_id``
        is accepted only when unambiguous (see
        ``_resolve_record_id``).  The old record is preserved
        in history; it is excluded from the current view
        (queries mark it, contradictions skip it).  Only the
        named record is superseded: an independent record of
        identical text from another source stays live.

        Refused with ``ValueError`` (memory unchanged):
        correcting an already-superseded record (correct the
        live head named in the error instead; this also
        refuses branching corrections), correcting a
        duplicate record (correct its original), and a
        same-text correction that would be flagged duplicate
        (no-op: the evidence would vanish from the live
        view).  Raises ``GateRefusal`` like ``add``.
        """
        record_id = self._resolve_record_id(target_id)
        target = self._by_record_id[record_id]
        if target.is_duplicate:
            raise ValueError(
                f"record {record_id} is a duplicate of "
                f"{target.duplicate_of}; correct the original "
                f"record instead")
        if record_id in self._superseded:
            raise ValueError(
                f"record {record_id} is already superseded; "
                f"correct the live head "
                f"{self._live_head(record_id)} instead "
                f"(branching corrections are refused)")
        resolved = self._resolve_provenance(
            provenance, source_id, derived_from, origin_note)
        if isinstance(text, str) and text == target.source_text:
            evidence_id = evidence_id_for(text, 0, len(text))
            if self._expected_duplicate(
                    evidence_id, resolved) is not None:
                raise ValueError(
                    "same-text correction would be a duplicate "
                    "no-op; refusing so the evidence does not "
                    "vanish from the live view")
        record, _ = self._gated_append(
            text, supersedes=record_id, provenance=resolved)
        return record

    # -- reading ------------------------------------------------------------

    @property
    def records(self) -> tuple[MemoryRecord, ...]:
        return tuple(self._records)

    def _superseded_ids(self) -> set[str]:
        return set(self._superseded)

    def _live_records(self) -> list[MemoryRecord]:
        superseded = self._superseded_ids()
        return [r for r in self._records
                if not r.is_duplicate
                and r.record_id not in superseded]

    def history(self) -> list[dict[str, Any]]:
        """Full history, including superseded and duplicate rows."""
        superseded = self._superseded_ids()
        rows = []
        for record in self._records:
            row = record.to_dict()
            row["superseded"] = record.record_id in superseded
            rows.append(row)
        return rows

    def _root_analysis(self):
        cached = self._root_cache
        if cached is not None and cached[0] == len(self._records):
            return cached[1]
        analysis = record_dependency_roots(self._records)
        self._root_cache = (len(self._records), analysis)
        return analysis

    def _live_root_analysis(self):
        cached = self._live_root_cache
        if cached is not None and cached[0] == len(self._records):
            return cached[1]
        analysis = record_dependency_roots(
            self._records,
            selected_record_ids=[
                r.record_id for r in self._live_records()])
        self._live_root_cache = (len(self._records), analysis)
        return analysis

    def query(self, subject: str) -> list[dict[str, Any]]:
        """Claims about ``subject`` with provenance, in order."""
        superseded = self._superseded
        analysis = self._root_analysis()
        out: list[dict[str, Any]] = []
        for record, claim in self._by_subject.get(subject, []):
            out.append({
                "sequence": record.sequence,
                "record_id": record.record_id,
                "evidence_id": record.evidence_id,
                "claim_evidence_id": claim.evidence_id,
                "source_text": record.source_text,
                "claim": claim.to_dict(),
                "superseded":
                    record.record_id in superseded,
                "duplicate": record.is_duplicate,
                "provenance": record.provenance.to_dict(),
                "dependency_roots": sorted(
                    analysis.root_by_record.get(
                        record.record_id, ())),
            })
        return out

    def contradictions(self) -> tuple[Contradiction, ...]:
        """Contradictions over the current (live) view."""
        integrated: list[IntegratedClaim] = []
        for record in self._live_records():
            for claim, times in zip(record.claims,
                                    record.time_words):
                integrated.append(IntegratedClaim(
                    claim=claim, source_text=record.source_text,
                    time_words=times))
        return detect_contradictions(tuple(integrated))

    def stats(self) -> dict[str, Any]:
        """Record/root counts.

        All-record fields (``records``, ``duplicates``,
        ``superseded``, ``sources``, ``dependency_roots``,
        ``verified_dependency_roots``, ``unverified_records``)
        count every stored record, history included.
        ``live_*`` fields describe the current view
        (non-duplicate, non-superseded records), with roots
        still resolved through full derivation history.
        ``texts_processed`` counts storage analyses (one per
        admitted/restored record; see module docstring).
        """
        analysis = self._root_analysis()
        live_analysis = self._live_root_analysis()
        return {
            "records": len(self._records),
            "duplicates": self._duplicate_count,
            "superseded": self._superseded_count,
            "texts_processed": self._texts_processed,
            "sources": len(self._source_ids),
            "dependency_roots": len(analysis.roots),
            "verified_dependency_roots":
                analysis.verified_independence_count,
            "unverified_records":
                len(analysis.unverified_record_ids),
            "live_records": self._live_count,
            "live_sources": len(self._live_source_counts),
            "live_dependency_roots": len(live_analysis.roots),
            "live_verified_dependency_roots":
                live_analysis.verified_independence_count,
            "live_unverified_records":
                len(live_analysis.unverified_record_ids),
        }

    # -- checkpoint ---------------------------------------------------------

    def checkpoint(self) -> dict[str, Any]:
        """JSON-serializable exact snapshot of the memory."""
        return {
            "format": "haru-memory-v1",
            "records": [
                {
                    "sequence": r.sequence,
                    "record_id": r.record_id,
                    "evidence_id": r.evidence_id,
                    "source_text": r.source_text,
                    "supersedes": r.supersedes,
                    "duplicate_of": r.duplicate_of,
                    "provenance": r.provenance.to_dict(),
                }
                for r in self._records
            ],
        }

    def checkpoint_signed(self, key: bytes) -> dict[str, Any]:
        """Signed envelope over ``checkpoint()`` (haru_signed).

        HMAC-SHA256 + hash chain; restore it with
        ``restore_signed(envelope, key)``.  The key is used
        only as the HMAC key and never appears in the
        envelope.  Plain ``checkpoint()`` remains unsigned.
        """
        return sign_checkpoint(self.checkpoint(), key)

    @staticmethod
    def _validate_checkpoint(rows: Any) -> list[dict[str, Any]]:
        """Strict validation, before any append.

        Returns normalized rows (supersedes / duplicate_of /
        unambiguous bare ``derived_from`` resolved to
        record_ids).  Raises ``ValueError`` on any violation;
        restore is atomic -- a crafted checkpoint changes
        nothing.

        Checks: unknown keys rejected (top level, record,
        provenance); required keys present (``sequence``,
        ``evidence_id``, ``source_text``; ``record_id`` /
        ``supersedes`` / ``duplicate_of`` / ``provenance``
        optional for old checkpoints); types strict
        (``sequence`` int, not bool/float/str; strings are
        strings; provenance/``derived_from`` wrong types are
        ``ValueError``, never leaked ``TypeError`` /
        ``AttributeError``); sequence is 0..n-1 in order;
        evidence_id recomputes from source text; record_id,
        when present, equals ``<evidence_id>#<sequence>``; no
        duplicate record_ids; supersedes / duplicate_of name
        an *earlier* record (nonexistent, future, and self
        references are rejected, which also excludes cycles
        -- verified explicitly anyway); corrections do not
        branch (target already superseded) or target a
        duplicate record; duplicate_of target carries the
        same evidence id.  Old-format rows (no record_id,
        bare evidence-id references) are accepted only when
        the reference resolves unambiguously among earlier
        records.  ``derived_from`` may name external parents
        (unverified placeholder in provenance); an
        unambiguous bare evidence id normalizes to its
        record_id, an ambiguous one stays bare and counts as
        an unverified placeholder, never inflated roots.
        """
        if not isinstance(rows, list):
            raise ValueError("checkpoint records must be a list")
        normalized: list[dict[str, Any]] = []
        seen_record_ids: set[str] = set()
        earlier_by_evidence: dict[str, list[str]] = {}
        superseded_targets: set[str] = set()
        duplicate_record_ids: set[str] = set()
        earlier_text_by_record_id: dict[str, str] = {}

        def resolve_ref(ref: Any, field: str,
                        index: int) -> Optional[str]:
            if ref is None:
                return None
            if not isinstance(ref, str) or not ref:
                raise ValueError(
                    f"checkpoint record {index}: {field} must be "
                    f"a record_id string or null")
            if "#" in ref:
                if ref not in seen_record_ids:
                    raise ValueError(
                        f"checkpoint record {index}: {field} "
                        f"target {ref} is not an earlier record "
                        f"(nonexistent, future, or self reference)")
                return ref
            # Old format: bare evidence id.
            matches = earlier_by_evidence.get(ref, [])
            if not matches:
                raise ValueError(
                    f"checkpoint record {index}: {field} target "
                    f"{ref} is not an earlier record "
                    f"(nonexistent, future, or self reference)")
            if len(matches) > 1:
                raise ValueError(
                    f"checkpoint record {index}: ambiguous "
                    f"old-format {field} reference {ref}: "
                    f"{len(matches)} earlier records carry it; "
                    f"refusing to guess")
            return matches[0]

        allowed_keys = {"sequence", "record_id", "evidence_id",
                        "source_text", "supersedes",
                        "duplicate_of", "provenance"}
        for index, row in enumerate(rows):
            if not isinstance(row, dict):
                raise ValueError(
                    f"checkpoint record {index}: not an object")
            unknown = set(row) - allowed_keys
            if unknown:
                raise ValueError(
                    f"checkpoint record {index}: unknown keys "
                    f"{sorted(unknown)}")
            for required in ("sequence", "evidence_id",
                             "source_text"):
                if required not in row:
                    raise ValueError(
                        f"checkpoint record {index}: missing "
                        f"required key {required!r}")
            text = row["source_text"]
            if not isinstance(text, str):
                raise ValueError(
                    f"checkpoint record {index}: source_text "
                    f"must be a string")
            sequence = row["sequence"]
            if isinstance(sequence, bool) \
                    or not isinstance(sequence, int):
                raise ValueError(
                    f"checkpoint record {index}: sequence must "
                    f"be an int, not {type(sequence).__name__}")
            if sequence != index:
                raise ValueError(
                    f"checkpoint record {index}: sequence "
                    f"{sequence!r} != {index}")
            if not isinstance(row["evidence_id"], str):
                raise ValueError(
                    f"checkpoint record {index}: evidence_id "
                    f"must be a string")
            evidence_id = evidence_id_for(text, 0, len(text))
            if row["evidence_id"] != evidence_id:
                raise ValueError(
                    f"checkpoint record {index}: evidence_id "
                    f"{row['evidence_id']!r} != recomputed "
                    f"{evidence_id}")
            record_id = f"{evidence_id}#{index}"
            if row.get("record_id") is not None:
                if not isinstance(row["record_id"], str):
                    raise ValueError(
                        f"checkpoint record {index}: record_id "
                        f"must be a string or null")
                if row["record_id"] != record_id:
                    raise ValueError(
                        f"checkpoint record {index}: record_id "
                        f"{row['record_id']!r} != recomputed "
                        f"{record_id}")
            if record_id in seen_record_ids:
                raise ValueError(
                    f"checkpoint record {index}: duplicate "
                    f"record_id {record_id}")
            supersedes = resolve_ref(
                row.get("supersedes"), "supersedes", index)
            duplicate_of = resolve_ref(
                row.get("duplicate_of"), "duplicate_of", index)
            if duplicate_of is not None and not duplicate_of \
                    .startswith(f"{evidence_id}#"):
                raise ValueError(
                    f"checkpoint record {index}: duplicate_of "
                    f"{duplicate_of} does not carry the same "
                    f"evidence id")
            if supersedes is not None:
                if supersedes in superseded_targets:
                    raise ValueError(
                        f"checkpoint record {index}: supersedes "
                        f"target {supersedes} is already "
                        f"superseded (branching correction)")
                if supersedes in duplicate_record_ids:
                    raise ValueError(
                        f"checkpoint record {index}: supersedes "
                        f"target {supersedes} is a duplicate "
                        f"record")
                if duplicate_of is not None and text == \
                        earlier_text_by_record_id.get(supersedes):
                    raise ValueError(
                        f"checkpoint record {index}: same-text "
                        f"duplicate correction supersedes its "
                        f"original; the evidence would vanish "
                        f"from the live view")
                superseded_targets.add(supersedes)
            if duplicate_of is not None:
                duplicate_record_ids.add(record_id)
            try:
                provenance = Provenance.from_dict(
                    row.get("provenance"))
            except ValueError as exc:
                raise ValueError(
                    f"checkpoint record {index}: {exc}") from exc
            # Normalize unambiguous bare derived_from to the
            # earlier record's record_id; ambiguous/external/
            # future parents stay bare (unverified placeholder).
            derived: list[str] = []
            for parent in provenance.derived_from:
                if parent.startswith("ev:") and "#" not in parent:
                    matches = earlier_by_evidence.get(parent, [])
                    if len(matches) == 1:
                        derived.append(matches[0])
                        continue
                derived.append(parent)
            if tuple(derived) != provenance.derived_from:
                provenance = Provenance(
                    source_id=provenance.source_id,
                    derived_from=tuple(derived),
                    origin_note=provenance.origin_note)
            normalized.append({
                "sequence": index,
                "record_id": record_id,
                "evidence_id": evidence_id,
                "source_text": text,
                "supersedes": supersedes,
                "duplicate_of": duplicate_of,
                "provenance": provenance,
            })
            seen_record_ids.add(record_id)
            earlier_text_by_record_id[record_id] = text
            earlier_by_evidence.setdefault(
                evidence_id, []).append(record_id)

        # Explicit cycle check (earlier-only references already
        # exclude cycles; verify rather than assume).
        edges = {r["record_id"]: r["supersedes"]
                 for r in normalized if r["supersedes"]}
        for start_id in edges:
            seen: set[str] = set()
            node: Optional[str] = start_id
            while node in edges:
                if node in seen:
                    raise ValueError(
                        f"checkpoint supersedes cycle at {node}")
                seen.add(node)
                node = edges[node]
        return normalized

    @classmethod
    def restore(cls, checkpoint: dict[str, Any]) -> "HaruMemory":
        """Rebuild from a checkpoint; claims re-derived exactly.

        Layer-1 analysis is deterministic, so re-analyzing the
        stored source texts reproduces the stored claims and
        evidence ids bit-for-bit.  Strict validation (see
        ``_validate_checkpoint``) runs for the whole
        checkpoint before anything is appended (atomic: a
        crafted checkpoint restores nothing), and every
        record is gate-checked before appending: held,
        claimless, or tampered material is rejected, not
        smuggled in through restore.  Provenance and
        dependency edges are restored exactly (missing
        provenance in old checkpoints means unspecified; old
        checkpoints without ``record_id`` are upgraded on the
        next ``checkpoint()``).  UNSIGNED path, kept for
        compatibility: no authenticity/signature is verified,
        so a checkpoint is only as trustworthy as its
        producer.  Use ``restore_signed`` for signed
        envelopes (and for legacy checkpoints only under
        explicit ``allow_legacy=True``).
        """
        if not isinstance(checkpoint, dict):
            raise ValueError("checkpoint must be an object")
        if {"checkpoint", "chain", "signature", "alg"} \
                & set(checkpoint):
            raise ValueError(
                "signed checkpoint envelope passed to restore(); "
                "use HaruMemory.restore_signed(data, key) so "
                "authenticity is verified before restore")
        unknown = set(checkpoint) - {"format", "records"}
        if unknown:
            raise ValueError(
                f"unknown checkpoint keys: {sorted(unknown)}")
        if checkpoint.get("format") != "haru-memory-v1":
            raise ValueError("unknown checkpoint format")
        if "records" not in checkpoint:
            raise ValueError("checkpoint missing required key "
                             "'records'")
        rows = cls._validate_checkpoint(checkpoint["records"])
        memory = cls()
        for row in rows:
            provenance = row["provenance"]
            result = analyze(row["source_text"])
            report = gate_observation(
                row["source_text"], result=result,
                structure=organize(result),
                provenance=provenance,
                prior_evidence_ids=memory._evidence_ids,
                prior_record_ids=memory._record_ids,
                own_record_id=row["record_id"])
            if report.decision != PASS:
                raise ValueError(
                    "checkpoint record fails validation gate: "
                    f"{report.decision}")
            record = memory._append(
                row["source_text"],
                supersedes=row["supersedes"],
                provenance=provenance,
                result=result)
            if record.record_id != row["record_id"] or \
                    record.duplicate_of != row["duplicate_of"]:
                raise ValueError("checkpoint does not reproduce")
        return memory

    @classmethod
    def restore_signed(
            cls, data: Any, key: Optional[bytes] = None,
            allow_legacy: bool = False) -> SignedRestoreResult:
        """Restore a signed envelope, verifying authenticity first.

        ``data`` is classified by
        ``haru_signed.classify_checkpoint`` before anything
        is restored (atomic: rejection raises and no memory
        is built or mutated):

        - Signed envelope verifying under ``key`` ->
          restored, ``status="SIGNED_OK"``, no warning.
        - Tampered / wrong-key / signed-but-no-key envelope
          -> ``TamperedCheckpointError``; ``allow_legacy``
          never rescues a signed-looking envelope.
        - Plain unsigned legacy checkpoint -> refused with
          ``SignedMemoryError`` unless ``allow_legacy=True``
          is passed explicitly; then restored with
          ``status="UNSIGNED_LEGACY"`` and a ``warning`` in
          the result that the caller must surface.

        The inner checkpoint then goes through the full
        strict ``restore`` validation and gate checks;
        signing never replaces them.  An invalid ``key``
        argument raises ``ValueError`` (caller bug).
        """
        if not isinstance(allow_legacy, bool):
            raise ValueError(
                "allow_legacy must be a bool, not "
                f"{type(allow_legacy).__name__}")
        result = classify_checkpoint(
            data, key=key, allow_legacy=allow_legacy)
        if not result.accepted or result.checkpoint is None:
            if result.status == TAMPERED:
                raise TamperedCheckpointError(result.reason)
            raise SignedMemoryError(result.reason)
        memory = cls.restore(result.checkpoint)
        return SignedRestoreResult(
            memory=memory, status=result.status,
            warning=result.warning, reason=result.reason)

    def checkpoint_json(self) -> str:
        return json.dumps(self.checkpoint(), ensure_ascii=False,
                          sort_keys=True)
