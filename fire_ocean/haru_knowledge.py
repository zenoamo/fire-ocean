"""HARU layer 7: knowledge integration over gated memory.

New implementation, started 2026-12-14; see ``docs/haru.md``
for the honest status.  Builds on layers 1-4; nothing here
is a restoration.

``KnowledgeBase`` is a *view and admission* layer over
``HaruMemory``.  It adds no new storage and no new truth
rule:

- Admission always goes through ``HaruMemory.add`` /
  ``add_correction``, i.e. through the validation gate.
  There is no bypass and no private-append path here.
- ``ingest`` never raises ``GateRefusal``: a refusal is a
  structured ``IngestResult`` (``admitted=False``, gate
  decision, refusal reasons), and memory is unchanged.
  Invalid provenance / text types are likewise reported as
  ``gate_decision="INVALID"`` results instead of raising, so
  ``ingest_many`` can report every item.  This is a
  deliberate API decision: batch ingestion is partial-failure
  by design -- one refused item never rolls back the items
  admitted before or after it, and the results list shows
  each item's outcome in input order.
- Held-claim decision (resolving the audit ambiguity):
  reported / conditional / uncertain claims are admissible
  *as HELD records* when the gate passes them (the gate
  still refuses held material it cannot contract-check,
  e.g. ambiguous hearsay -- that refusal is preserved, not
  worked around).  A stored held claim is visible in
  ``held_claims()`` and ``quarantine()``, but it is *never*
  support: ``support_eligible`` is ``False`` for it,
  ``independence_report`` counts it on neither side, and
  backward reasoning over ``observations()`` inherits
  ``haru_reason.verify``'s rule that held evidence is never
  upgraded to direct observation.  Admissible-to-store and
  admissible-as-support are different things; only the
  first is granted.
- Views describe the *live* view (non-duplicate,
  non-superseded records) unless their name says otherwise:
  ``live_claims``, ``held_claims``, ``contradictions`` and
  ``quarantine`` are live-only; ``stale`` is the history
  view.  ``source_summary`` counts all records and breaks
  out live / duplicate / superseded per source.
- Staleness is sequence-based only.  Records carry no
  wall-clock time in HARU, so none is invented here:
  ``stale(cutoff_sequence)`` means superseded, or stored
  before the cutoff sequence.  ``sequence_age`` is the
  distance in records from the newest stored record.
- Independence is counted by verified dependency roots
  (``haru_provenance``), never by record or text count:
  same-source records and derived republications collapse
  to one root, and unspecified provenance counts zero
  verified roots (unverified, never assumed independent).
  ``source_id`` remains self-declared; this layer computes
  what follows if the declarations are honest.

Every result is a JSON-serializable dict, or a dataclass
with ``to_dict()`` producing one.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Optional, Union

from .haru_gate import PASS, GateRefusal
from .haru_memory import HaruMemory, MemoryRecord
from .haru_provenance import Observation, record_dependency_roots
from .haru_structure import claim_object_key, predicate_core

__all__ = [
    "KnowledgeBase",
    "IngestItem",
    "IngestResult",
    "HELD_KINDS",
    "DIRECT_KINDS",
]

#: Claim kinds stored as HELD: visible, quarantined, never support.
HELD_KINDS = ("reported", "conditional", "uncertain")
#: Claim kinds that can count as direct evidence (either polarity).
DIRECT_KINDS = ("asserted", "negated")

_UNVERIFIED_PREFIXES = ("unverified:", "derived:", "cycle:")


@dataclass(frozen=True)
class IngestItem:
    """One ``ingest_many`` item (a plain ``str`` or a dict
    with these keys is also accepted)."""

    text: str
    source_id: Optional[str] = None
    derived_from: tuple[str, ...] = ()
    origin_note: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "source_id": self.source_id,
            "derived_from": list(self.derived_from),
            "origin_note": self.origin_note,
        }


@dataclass(frozen=True)
class IngestResult:
    """Structured outcome of one gated admission attempt.

    ``gate_decision`` is ``"PASS"`` when admitted, the gate's
    decision (``FAIL`` / ``HOLD`` / ``UNVERIFIED``) on a gate
    refusal, or ``"INVALID"`` when the item itself was
    malformed (bad text / provenance types, unknown keys,
    unknown correction target).  A duplicate record is still
    ``admitted=True`` with ``duplicate=True``: it is stored
    and flagged, and never counts as independent evidence.
    """

    admitted: bool
    text: Any
    gate_decision: str
    record_id: Optional[str] = None
    evidence_id: Optional[str] = None
    sequence: Optional[int] = None
    duplicate: bool = False
    source_id: Optional[str] = None
    claim_kinds: tuple[str, ...] = ()
    held_claim_count: int = 0
    refusal_reasons: tuple[str, ...] = ()
    supersedes: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "admitted": self.admitted,
            "text": self.text if isinstance(self.text, str)
            else repr(self.text),
            "gate_decision": self.gate_decision,
            "record_id": self.record_id,
            "evidence_id": self.evidence_id,
            "sequence": self.sequence,
            "duplicate": self.duplicate,
            "source_id": self.source_id,
            "claim_kinds": list(self.claim_kinds),
            "held_claim_count": self.held_claim_count,
            "refusal_reasons": list(self.refusal_reasons),
            "supersedes": self.supersedes,
        }


def _is_verified_root(root: str) -> bool:
    return not root.startswith(_UNVERIFIED_PREFIXES)


class KnowledgeBase:
    """Layer-7 knowledge integration over one ``HaruMemory``."""

    def __init__(self, memory: Optional[HaruMemory] = None) -> None:
        if memory is not None and not isinstance(memory, HaruMemory):
            raise ValueError("memory must be a HaruMemory or None")
        self._memory = memory if memory is not None else HaruMemory()

    @property
    def memory(self) -> HaruMemory:
        """The wrapped memory.  Its public writes are gated,
        so exposing it opens no admission bypass."""
        return self._memory

    # -- admission ---------------------------------------------------------

    def ingest(self, text: str,
               source_id: Optional[str] = None,
               derived_from: Any = (),
               origin_note: Optional[str] = None) -> IngestResult:
        """Gate, then store one observation; never bypass.

        Returns an ``IngestResult`` instead of raising
        ``GateRefusal`` (see module docstring).  On refusal
        the memory is unchanged.
        """
        try:
            record = self._memory.add(
                text, source_id=source_id,
                derived_from=derived_from,
                origin_note=origin_note)
        except GateRefusal as refusal:
            return self._refused(text, source_id, refusal)
        except ValueError as error:
            return self._invalid(text, source_id, error)
        return self._admitted(record)

    def correct(self, target_id: str, text: str,
                source_id: Optional[str] = None,
                derived_from: Any = (),
                origin_note: Optional[str] = None) -> IngestResult:
        """Gate, then store a correction superseding a record.

        Same structured-result contract as ``ingest``; an
        unknown / ambiguous / already-superseded target is an
        ``"INVALID"`` result, memory unchanged.  The
        superseded record stays in history (see ``stale``).
        """
        try:
            record = self._memory.add_correction(
                target_id, text, source_id=source_id,
                derived_from=derived_from,
                origin_note=origin_note)
        except GateRefusal as refusal:
            return self._refused(text, source_id, refusal)
        except (ValueError, KeyError) as error:
            return self._invalid(text, source_id, error)
        return self._admitted(record)

    def ingest_many(
            self,
            items: Iterable[Union[str, dict[str, Any], IngestItem]],
    ) -> list[IngestResult]:
        """Ingest each item independently, in order.

        Partial-failure semantics: every item is attempted,
        admitted items stay admitted, refused items change
        nothing, and the returned list has exactly one
        ``IngestResult`` per input item, in input order.
        There is no rollback and no early abort -- a malformed
        item is an ``"INVALID"`` result, not an exception
        that hides the remaining items' outcomes.  Items may
        be plain strings (unspecified provenance), dicts with
        ``text`` / ``source_id`` / ``derived_from`` /
        ``origin_note`` keys, or ``IngestItem`` objects.
        Later items may derive from records admitted earlier
        in the same batch (their ``record_id`` is in the
        earlier result).
        """
        results: list[IngestResult] = []
        for item in items:
            results.append(self._ingest_item(item))
        return results

    def _ingest_item(self, item: Any) -> IngestResult:
        if isinstance(item, str):
            return self.ingest(item)
        if isinstance(item, IngestItem):
            return self.ingest(
                item.text, source_id=item.source_id,
                derived_from=item.derived_from,
                origin_note=item.origin_note)
        if isinstance(item, dict):
            unknown = set(item) - {"text", "source_id",
                                   "derived_from", "origin_note"}
            if unknown:
                return self._invalid(
                    item.get("text"), item.get("source_id"),
                    ValueError(
                        f"unknown ingest keys: {sorted(unknown)}"))
            if "text" not in item:
                return self._invalid(
                    None, item.get("source_id"),
                    ValueError("ingest item dict needs a 'text' key"))
            return self.ingest(
                item["text"], source_id=item.get("source_id"),
                derived_from=item.get("derived_from", ()),
                origin_note=item.get("origin_note"))
        return self._invalid(
            item, None,
            ValueError(
                "ingest item must be a string, dict, or "
                f"IngestItem, not {type(item).__name__}"))

    @staticmethod
    def _admitted(record: MemoryRecord) -> IngestResult:
        kinds = tuple(c.kind for c in record.claims)
        return IngestResult(
            admitted=True,
            text=record.source_text,
            gate_decision=PASS,
            record_id=record.record_id,
            evidence_id=record.evidence_id,
            sequence=record.sequence,
            duplicate=record.is_duplicate,
            source_id=record.provenance.source_id,
            claim_kinds=kinds,
            held_claim_count=sum(
                1 for k in kinds if k in HELD_KINDS),
            supersedes=record.supersedes,
        )

    @staticmethod
    def _refused(text: Any, source_id: Any,
                 refusal: GateRefusal) -> IngestResult:
        report = refusal.report
        reasons = tuple(
            f"{check.name}: {check.reason}"
            for check in report.checks
            if check.status in ("FAIL", "HOLD", "UNVERIFIED"))
        return IngestResult(
            admitted=False, text=text,
            gate_decision=report.decision,
            source_id=source_id if isinstance(source_id, str)
            else None,
            refusal_reasons=reasons or (str(refusal),))

    @staticmethod
    def _invalid(text: Any, source_id: Any,
                 error: Exception) -> IngestResult:
        return IngestResult(
            admitted=False, text=text, gate_decision="INVALID",
            source_id=source_id if isinstance(source_id, str)
            else None,
            refusal_reasons=(str(error),))

    # -- record plumbing ----------------------------------------------------

    def _superseded_ids(self) -> set[str]:
        return {r.supersedes for r in self._memory.records
                if r.supersedes}

    def _live_records(self) -> list[MemoryRecord]:
        superseded = self._superseded_ids()
        return [r for r in self._memory.records
                if not r.is_duplicate
                and r.record_id not in superseded]

    def _roots_by_record(self) -> dict[str, frozenset[str]]:
        if not self._memory.records:
            return {}
        return record_dependency_roots(
            self._memory.records).root_by_record

    def _unverified_record_ids(self) -> set[str]:
        if not self._memory.records:
            return set()
        return set(record_dependency_roots(
            self._memory.records).unverified_record_ids)

    def _claim_view(self, record: MemoryRecord, claim_index: int,
                    roots: dict[str, frozenset[str]],
                    superseded: set[str]) -> dict[str, Any]:
        claim = record.claims[claim_index]
        record_roots = sorted(roots.get(record.record_id, ()))
        live = (not record.is_duplicate
                and record.record_id not in superseded)
        held = claim.kind in HELD_KINDS
        return {
            "record_id": record.record_id,
            "evidence_id": record.evidence_id,
            "claim_evidence_id": claim.evidence_id,
            "sequence": record.sequence,
            "source_text": record.source_text,
            "source_id": record.provenance.source_id,
            "derived_from": list(record.provenance.derived_from),
            "duplicate": record.is_duplicate,
            "superseded": record.record_id in superseded,
            "live": live,
            "held": held,
            # Held claims are stored, never support (module
            # docstring).  Direct claims on live records are
            # support-eligible; whether their roots are
            # verified is a separate axis, reported alongside.
            "support_eligible": live and claim.kind in DIRECT_KINDS,
            "dependency_roots": record_roots,
            "verified_dependency_roots": [
                r for r in record_roots if _is_verified_root(r)],
            "effective_time_words":
                list(record.time_words[claim_index]),
            "claim": claim.to_dict(),
        }

    def _record_view(self, record: MemoryRecord,
                     roots: dict[str, frozenset[str]],
                     superseded: set[str],
                     reasons: Iterable[str] = ()) -> dict[str, Any]:
        record_roots = sorted(roots.get(record.record_id, ()))
        newest = max(
            (r.sequence for r in self._memory.records), default=0)
        return {
            "record_id": record.record_id,
            "evidence_id": record.evidence_id,
            "sequence": record.sequence,
            "sequence_age": newest - record.sequence,
            "source_text": record.source_text,
            "source_id": record.provenance.source_id,
            "derived_from": list(record.provenance.derived_from),
            "origin_note": record.provenance.origin_note,
            "duplicate": record.is_duplicate,
            "duplicate_of": record.duplicate_of,
            "superseded": record.record_id in superseded,
            "supersedes": record.supersedes,
            "live": (not record.is_duplicate
                     and record.record_id not in superseded),
            "claim_kinds": [c.kind for c in record.claims],
            "held_claim_count": sum(
                1 for c in record.claims if c.kind in HELD_KINDS),
            "dependency_roots": record_roots,
            "verified_dependency_roots": [
                r for r in record_roots if _is_verified_root(r)],
            "reasons": list(reasons),
        }

    # -- views ---------------------------------------------------------------

    def live_claims(self) -> list[dict[str, Any]]:
        """All claims on live records, in storage order.

        Held claims are included and flagged (``held=True``,
        ``support_eligible=False``); filtering them out is
        the caller's explicit choice, never a silent drop.
        """
        roots = self._roots_by_record()
        superseded = self._superseded_ids()
        return [
            self._claim_view(record, i, roots, superseded)
            for record in self._live_records()
            for i in range(len(record.claims))
        ]

    def held_claims(self) -> list[dict[str, Any]]:
        """Live reported/conditional/uncertain claims.

        These are HELD records: stored and visible, never
        support, never counterevidence, never counted in
        independence (see module docstring).
        """
        return [view for view in self.live_claims() if view["held"]]

    def contradictions(self) -> list[dict[str, Any]]:
        """Live contradictions, held ambiguous, never resolved.

        Each entry is the memory layer's contradiction dict
        enriched with the live record ids carrying each side,
        so a reader can trace claim evidence back to records
        and their provenance.
        """
        live = self._live_records()
        by_claim_evidence: dict[str, list[str]] = {}
        for record in live:
            for claim in record.claims:
                ids = by_claim_evidence.setdefault(
                    claim.evidence_id, [])
                if record.record_id not in ids:
                    ids.append(record.record_id)
        out: list[dict[str, Any]] = []
        for contradiction in self._memory.contradictions():
            entry = contradiction.to_dict()
            entry["positive_record_ids"] = sorted({
                rid
                for ev in contradiction.positive_evidence_ids
                for rid in by_claim_evidence.get(ev, [])})
            entry["negative_record_ids"] = sorted({
                rid
                for ev in contradiction.negative_evidence_ids
                for rid in by_claim_evidence.get(ev, [])})
            out.append(entry)
        return out

    def quarantine(self) -> list[dict[str, Any]]:
        """Live records that must not be treated as settled.

        A live record is quarantined when any of these hold,
        each named in ``reasons``: its provenance root is
        unverified (unspecified source, or derivation from an
        unresolved/external parent); it carries held or
        unknown claims; or it carries a direct claim about a
        subject under a live contradiction.  Quarantine is a
        view, not a deletion: records stay stored and live,
        and held claims inside them remain never-support.
        Superseded / duplicate records are not quarantined;
        they are history (see ``stale``).
        """
        roots = self._roots_by_record()
        superseded = self._superseded_ids()
        unverified = self._unverified_record_ids()
        contradicted_subjects = {
            c.subject for c in self._memory.contradictions()
            if c.subject is not None}
        out: list[dict[str, Any]] = []
        for record in self._live_records():
            reasons: list[str] = []
            if record.record_id in unverified:
                if not record.provenance.source_specified:
                    reasons.append("unspecified_source")
                else:
                    reasons.append("unverified_dependency_root")
            if any(c.kind in HELD_KINDS for c in record.claims):
                reasons.append("held_claims")
            if any(c.kind == "unknown" for c in record.claims):
                reasons.append("unknown_claims")
            if any(c.kind in DIRECT_KINDS
                   and c.subject in contradicted_subjects
                   for c in record.claims):
                reasons.append("contradicted_subject")
            if reasons:
                out.append(self._record_view(
                    record, roots, superseded, reasons))
        return out

    def stale(self, cutoff_sequence: Optional[int] = None
              ) -> list[dict[str, Any]]:
        """History view: superseded and/or old records.

        A record is stale when it has been superseded by a
        correction (``reasons`` contains ``"superseded"``,
        ``superseded_by`` names the correcting record), or --
        when ``cutoff_sequence`` is given -- when it was
        stored before that sequence (``"older_than_cutoff"``).
        Sequence numbers are the only clock: no wall-clock
        age is invented.  Duplicate records appear only when
        they also meet one of those criteria; duplication
        alone is flagged in their view, not called stale.
        """
        if cutoff_sequence is not None and (
                isinstance(cutoff_sequence, bool)
                or not isinstance(cutoff_sequence, int)
                or cutoff_sequence < 0):
            raise ValueError(
                "cutoff_sequence must be None or a "
                "non-negative int")
        roots = self._roots_by_record()
        superseded = self._superseded_ids()
        superseded_by = {
            r.supersedes: r.record_id
            for r in self._memory.records if r.supersedes}
        out: list[dict[str, Any]] = []
        for record in self._memory.records:
            reasons: list[str] = []
            if record.record_id in superseded:
                reasons.append("superseded")
            if cutoff_sequence is not None \
                    and record.sequence < cutoff_sequence:
                reasons.append("older_than_cutoff")
            if not reasons:
                continue
            entry = self._record_view(
                record, roots, superseded, reasons)
            entry["superseded_by"] = superseded_by.get(
                record.record_id)
            out.append(entry)
        return out

    def source_summary(self) -> list[dict[str, Any]]:
        """Per-source record counts and dependency roots.

        One entry per declared ``source_id``, plus one with
        ``source_id=None`` for unspecified provenance when any
        such record exists (sorted last).  ``roots`` are the
        dependency roots of that source's records resolved
        through full derivation history, so a republication
        source shows the origin's root, not its own name --
        derivation does not manufacture independence.
        """
        records = self._memory.records
        superseded = self._superseded_ids()
        live_ids = {r.record_id for r in self._live_records()}
        by_source: dict[Optional[str], list[MemoryRecord]] = {}
        for record in records:
            by_source.setdefault(
                record.provenance.source_id, []).append(record)
        out: list[dict[str, Any]] = []
        for source_id in sorted(by_source,
                                key=lambda s: (s is None, s or "")):
            rows = by_source[source_id]
            analysis = record_dependency_roots(
                records,
                selected_record_ids=[r.record_id for r in rows])
            out.append({
                "source_id": source_id,
                "records": len(rows),
                "live_records": sum(
                    1 for r in rows if r.record_id in live_ids),
                "duplicates": sum(
                    1 for r in rows if r.is_duplicate),
                "superseded": sum(
                    1 for r in rows
                    if r.record_id in superseded),
                "direct_claims": sum(
                    1 for r in rows for c in r.claims
                    if c.kind in DIRECT_KINDS),
                "held_claims": sum(
                    1 for r in rows for c in r.claims
                    if c.kind in HELD_KINDS),
                "roots": sorted(analysis.roots),
                "verified_roots": sorted(analysis.verified_roots),
                "unverified_record_ids":
                    list(analysis.unverified_record_ids),
            })
        return out

    def independence_report(self, subject: str) -> dict[str, Any]:
        """Verified-root support vs counter for one subject.

        Live direct claims about ``subject`` are grouped by
        (content, object, effective time words) -- different
        contents are different propositions and are never
        merged into one count.  Within a group, positive
        claims are the support side and negative claims the
        counter side; each side reports its record ids, its
        verified dependency roots (the independence count),
        and its unverified record ids (counted as zero
        verified roots, never assumed independent).  Held
        claims about the subject are listed separately and
        counted on neither side.  ``contradicted`` mirrors
        the memory layer's live contradiction detection for
        the group; nothing here resolves it.
        """
        if not isinstance(subject, str) or not subject:
            raise ValueError("subject must be a non-empty string")
        records = self._memory.records
        contradicted_keys = {
            (c.subject, c.content, c.object)
            for c in self._memory.contradictions()}
        groups: dict[tuple, dict[str, Any]] = {}
        held: list[dict[str, Any]] = []
        roots = self._roots_by_record()
        superseded = self._superseded_ids()
        for record in self._live_records():
            for i, claim in enumerate(record.claims):
                if claim.subject != subject:
                    continue
                if claim.kind in HELD_KINDS or \
                        claim.kind == "unknown":
                    held.append(self._claim_view(
                        record, i, roots, superseded))
                    continue
                if claim.kind not in DIRECT_KINDS:
                    continue
                key = (predicate_core(claim),
                       claim_object_key(claim),
                       record.time_words[i])
                group = groups.setdefault(key, {
                    "content": key[0],
                    "object": key[1],
                    "time_words": list(key[2]),
                    "support_record_ids": [],
                    "counter_record_ids": [],
                })
                side = ("support_record_ids" if claim.polarity > 0
                        else "counter_record_ids")
                if record.record_id not in group[side]:
                    group[side].append(record.record_id)
        group_list: list[dict[str, Any]] = []
        for key in sorted(groups, key=lambda k: (
                str(k[0]), str(k[1]), k[2])):
            group = groups[key]
            for side in ("support", "counter"):
                ids = group[f"{side}_record_ids"]
                if ids:
                    analysis = record_dependency_roots(
                        records, selected_record_ids=ids)
                    group[f"{side}_verified_roots"] = sorted(
                        analysis.verified_roots)
                    group[f"{side}_unverified_record_ids"] = list(
                        analysis.unverified_record_ids)
                else:
                    group[f"{side}_verified_roots"] = []
                    group[f"{side}_unverified_record_ids"] = []
                group[f"{side}_verified_root_count"] = len(
                    group[f"{side}_verified_roots"])
            group["contradicted"] = (
                (subject, key[0], key[1]) in contradicted_keys)
            group_list.append(group)
        return {
            "subject": subject,
            "groups": group_list,
            "held_claims": held,
            "note": (
                "independence is verified dependency roots, "
                "not record count; same-source and derived "
                "records count once, unspecified provenance "
                "counts zero, held claims count on neither "
                "side"),
        }

    # -- bridges -------------------------------------------------------------

    def observations(self) -> list[Observation]:
        """Live records as observations for reasoning layers.

        Superseded and duplicate records are excluded, so a
        correction genuinely removes the old text from what
        backward reasoning can cite; held records are
        included and remain held there (never support).
        """
        return [
            Observation(text=r.source_text, provenance=r.provenance)
            for r in self._live_records()
        ]

    def stats(self) -> dict[str, Any]:
        """Memory stats plus layer-7 view sizes."""
        stats = self._memory.stats()
        stats["held_live_claims"] = len(self.held_claims())
        stats["quarantined_live_records"] = len(self.quarantine())
        stats["contradictions"] = len(self.contradictions())
        return stats

    def checkpoint(self) -> dict[str, Any]:
        """Exact memory checkpoint (see ``haru_memory``)."""
        return self._memory.checkpoint()

    @classmethod
    def restore(cls, checkpoint: dict[str, Any]) -> "KnowledgeBase":
        """Restore from a memory checkpoint, gate-checked by
        ``HaruMemory.restore``; no ungated state enters."""
        return cls(HaruMemory.restore(checkpoint))
