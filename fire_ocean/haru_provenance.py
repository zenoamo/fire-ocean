"""HARU provenance: evidence dependency / source independence.

New implementation, started 2026-12-14; see ``docs/haru.md``.

The model, in the user's image::

    Source X -> Evidence A (record 1)
             -> Evidence B (record 2)   two descriptions, but
                                        NOT independent sources
    Source Y -> Evidence C              independent observation

Independence is therefore counted by *dependency roots*, not
by distinct texts or distinct evidence ids:

- Records sharing a ``source_id`` are dependent.
- A record with ``derived_from`` (republication, summary,
  quote, ...) inherits the roots of the records it derives
  from; its own ``source_id`` does not add a root.  Derivation
  is transitive.
- A record with no derivation and a specified ``source_id``
  has root ``source:<source_id>``.
- A record with unspecified source has *unverified*
  independence.  It is never assumed independent: its root is
  a placeholder ``unverified:<record_id>`` and it is reported
  in ``unverified_record_ids`` so callers (reasoning, gate)
  can refuse to count it toward acceptance.
- ``derived_from`` is record-id based: ``<evidence_id>#<seq>``
  names one stored record / observation instance.  A bare
  evidence id (``ev:...`` without ``#``) is legacy shorthand
  resolved *only* when exactly one earlier record carries
  that evidence id.  If several earlier records carry it
  (ambiguous), or none does (external / future parent), it
  becomes a single unverified placeholder root
  (``derived:<evidence_id>``): it never expands to every
  matching record, and later records never retroactively
  resolve it.  Siblings deriving from the same unresolved
  parent still collapse to that one placeholder root, but
  the root is unverified: the parent's own provenance is
  unknown.
- Node identity is per observation instance: several nodes
  may share one record/evidence id (identical text from X,
  a republication by Y, and an independent record by Z).
  Each node is its own instance in the graph; selecting the
  shared id selects all its instances.  An unspecified
  same-text instance therefore keeps its own unverified
  placeholder instead of merging into a specified source's
  node, and a republication derived from the earlier
  instance inherits only that instance's roots.
- Derivation cycles collapse to a single unverified root
  (``cycle:<min record id>``) instead of recursing forever.
  Roots are computed over the SCC condensation of the
  dependency graph, so the result is invariant under node
  ordering, and deep chains are handled iteratively.

``source_id`` is self-declared.  This module computes what
follows *if* the declarations are honest; it cannot verify
that a declared source really is independent (mimicry
boundary, documented in ``docs/haru.md``).  Likewise a
checkpoint carries no authenticity or signature (see
``haru_memory``); provenance declarations inside one are
only as trustworthy as whoever produced the checkpoint.

The strengthening layer at the end of this module
(``SourceRegistry`` / ``analyze_independence``, documented
in ``docs/provenance-strengthening.md``) narrows that
boundary without crossing it: content fingerprinting and
caller-supplied timing can *downgrade* a claimed
independence (near-duplicate text under two source ids is
merged to one flagged root and counts as zero verified
roots), but nothing here ever *upgrades* independence --
registration, dissimilar text, and timestamps are never
treated as proof that two sources are truly independent.

Deterministic and JSON-serializable throughout.  No wall
clock is read anywhere in this module; every timestamp is
supplied by the caller.
"""

from __future__ import annotations

import math
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional, Union

_UNVERIFIED_PREFIXES = ("unverified:", "derived:", "cycle:")


def _validate_derived_from(value: Any) -> tuple[str, ...]:
    """Normalize ``derived_from`` to a tuple of non-empty strs.

    A bare string is rejected (never char-split into one-letter
    parents); a list is copied so later external mutation of
    the caller's list cannot affect stored provenance.
    """
    if isinstance(value, str) or not isinstance(value, (tuple, list)):
        raise ValueError(
            "derived_from must be a tuple/list of record-id "
            f"strings, not {type(value).__name__}")
    out: list[str] = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(
                "derived_from entries must be non-empty strings")
        out.append(item.strip())
    return tuple(out)


@dataclass(frozen=True)
class Provenance:
    """Where one observation record came from.

    ``source_id``: who/what produced the record (``None`` =
    unspecified; independence then unverified, never assumed).
    Surrounding whitespace is stripped; an empty/whitespace or
    non-string source id is rejected, never stored as a
    masquerading specified source.
    ``derived_from``: record ids (``<evidence_id>#<sequence>``)
    this record derives from (republication / summary / quote
    of earlier records).  A bare evidence id is legacy
    shorthand resolved only when unambiguous among earlier
    records (see module docstring); anything else unresolved
    is an unverified placeholder root, never expanded.
    ``origin_note``: free-text note, never parsed.
    """

    source_id: Optional[str] = None
    derived_from: tuple[str, ...] = ()
    origin_note: Optional[str] = None

    def __post_init__(self) -> None:
        if self.source_id is not None:
            if not isinstance(self.source_id, str) \
                    or not self.source_id.strip():
                raise ValueError(
                    "source_id must be None or a non-empty string")
            object.__setattr__(
                self, "source_id", self.source_id.strip())
        object.__setattr__(
            self, "derived_from",
            _validate_derived_from(self.derived_from))
        if self.origin_note is not None \
                and not isinstance(self.origin_note, str):
            raise ValueError("origin_note must be None or a string")

    @property
    def source_specified(self) -> bool:
        return bool(self.source_id)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "derived_from": list(self.derived_from),
            "origin_note": self.origin_note,
        }

    @classmethod
    def from_dict(cls, data: Optional[dict[str, Any]]) -> "Provenance":
        """Strict inverse of ``to_dict``.

        ``None`` / missing keys mean unspecified (old
        checkpoints).  A non-dict provenance, unknown keys, or
        wrong-typed values raise ``ValueError`` -- never a
        leaked ``AttributeError``/``TypeError``, and a bare
        string ``derived_from`` is rejected, not char-split.
        """
        if data is None:
            return cls()
        if not isinstance(data, dict):
            raise ValueError(
                "provenance must be an object or null, not "
                f"{type(data).__name__}")
        unknown = set(data) - {"source_id", "derived_from",
                               "origin_note"}
        if unknown:
            raise ValueError(
                f"unknown provenance keys: {sorted(unknown)}")
        derived = data.get("derived_from", ())
        if derived is None:
            raise ValueError("derived_from must be a list of "
                             "strings, not null")
        return cls(
            source_id=data.get("source_id"),
            derived_from=derived,
            origin_note=data.get("origin_note"),
        )


@dataclass(frozen=True)
class Observation:
    """An observation text with its provenance.

    Plain ``str`` observations are accepted everywhere an
    ``Observation`` is; they mean unspecified provenance.
    """

    text: str
    provenance: Provenance = field(default_factory=Provenance)

    def __post_init__(self) -> None:
        if not isinstance(self.text, str):
            raise ValueError("observation text must be a string")
        if not isinstance(self.provenance, Provenance):
            raise ValueError(
                "observation provenance must be a Provenance")


ObservationLike = Union[str, Observation]


def as_observation(item: ObservationLike) -> Observation:
    if isinstance(item, Observation):
        return item
    if isinstance(item, str):
        return Observation(text=item)
    raise ValueError(
        "observation must be a string or Observation, not "
        f"{type(item).__name__}")


@dataclass(frozen=True)
class ProvenanceNode:
    """One record instance in the dependency graph.

    Several nodes may share a ``record_id`` (identical text
    recorded by several sources shares a whole-text evidence
    id); each node is a distinct instance.  ``derived_from``
    entries name record ids, or bare evidence ids under the
    unambiguous-earlier-record rule (module docstring).
    """

    record_id: str
    provenance: Provenance = field(default_factory=Provenance)

    def __post_init__(self) -> None:
        if not isinstance(self.record_id, str) \
                or not self.record_id:
            raise ValueError("record_id must be a non-empty string")
        if not isinstance(self.provenance, Provenance):
            raise ValueError(
                "node provenance must be a Provenance")


@dataclass(frozen=True)
class RootAnalysis:
    """Dependency roots for a selected set of records."""

    roots: frozenset[str]
    root_by_record: dict[str, frozenset[str]]
    unverified_record_ids: tuple[str, ...] = ()

    @property
    def independence_count(self) -> int:
        """Distinct roots, unverified placeholders included.

        Callers deciding acceptance must also require
        ``unverified_record_ids`` to be empty; see
        ``verified_independence_count``.
        """
        return len(self.roots)

    @property
    def verified_roots(self) -> frozenset[str]:
        return frozenset(
            r for r in self.roots
            if not r.startswith(_UNVERIFIED_PREFIXES))

    @property
    def verified_independence_count(self) -> int:
        return len(self.verified_roots)

    def to_dict(self) -> dict[str, Any]:
        return {
            "roots": sorted(self.roots),
            "root_by_record": {
                k: sorted(v)
                for k, v in sorted(self.root_by_record.items())
            },
            "unverified_record_ids":
                list(self.unverified_record_ids),
            "independence_count": self.independence_count,
            "verified_independence_count":
                self.verified_independence_count,
        }


def _is_bare_evidence_id(value: str) -> bool:
    return value.startswith("ev:") and "#" not in value


def _split_record_id(value: str) -> Optional[tuple[str, int]]:
    """``ev:...#<int>`` -> (evidence_id, sequence), else None."""
    base, sep, seq = value.rpartition("#")
    if not sep or not _is_bare_evidence_id(base) \
            or not seq.isdigit():
        return None
    return base, int(seq)


def dependency_roots(
        nodes: Iterable[ProvenanceNode],
        selected: Optional[Iterable[str]] = None) -> RootAnalysis:
    """Compute dependency roots for ``selected`` records.

    ``nodes`` is the full known graph in record order (order
    matters only for resolving bare evidence-id ``derived_from``
    shorthand against *earlier* instances, and for naming
    duplicate instances); ``selected`` defaults to every node
    record id.  Selecting an id shared by several instances
    selects all of them.  The computation is SCC condensation
    plus iterative DAG propagation: order-invariant for
    record-id references and cycles, and safe on deep chains.
    """
    nodes = list(nodes)
    for node in nodes:
        if not isinstance(node, ProvenanceNode):
            raise ValueError(
                "nodes must be ProvenanceNode instances")
    n = len(nodes)
    by_record_id: dict[str, list[int]] = {}
    for index, node in enumerate(nodes):
        by_record_id.setdefault(node.record_id, []).append(index)

    # Resolve each derived_from entry to parent instances or
    # an unverified placeholder root.
    parents: list[list[int]] = [[] for _ in range(n)]
    placeholder_roots: list[set[str]] = [set() for _ in range(n)]
    terminal_roots: list[set[str]] = [set() for _ in range(n)]

    def evidence_instances(evidence_id: str) -> list[int]:
        """Instances carrying an evidence id, in node order."""
        out = []
        for index, node in enumerate(nodes):
            if node.record_id == evidence_id:
                out.append(index)
            else:
                split = _split_record_id(node.record_id)
                if split is not None and split[0] == evidence_id:
                    out.append(index)
        return out

    for index, node in enumerate(nodes):
        prov = node.provenance
        if not prov.derived_from:
            if prov.source_specified:
                terminal_roots[index].add(
                    f"source:{prov.source_id}")
            else:
                # Duplicate instances keep distinct placeholders:
                # an unspecified same-text record never merges
                # into a specified source's node.
                if len(by_record_id[node.record_id]) > 1:
                    terminal_roots[index].add(
                        f"unverified:{node.record_id}#{index}")
                else:
                    terminal_roots[index].add(
                        f"unverified:{node.record_id}")
            continue
        for parent in prov.derived_from:
            if _is_bare_evidence_id(parent):
                # Legacy shorthand: exactly one *earlier*
                # instance resolves; ambiguous / external /
                # future parents are one unverified placeholder,
                # never expanded, never retroactively resolved.
                earlier = [j for j in evidence_instances(parent)
                           if j < index]
                if len(earlier) == 1:
                    parents[index].append(earlier[0])
                else:
                    placeholder_roots[index].add(
                        f"derived:{parent}")
                continue
            split = _split_record_id(parent)
            if split is not None:
                base, sequence = split
                exact = by_record_id.get(parent, [])
                if exact:
                    # Stored-record reference.  A reference to a
                    # record that is not earlier (future / self)
                    # is an unverified placeholder, not a root
                    # gained retroactively.
                    own = _split_record_id(node.record_id)
                    own_sequence = own[1] if own else index
                    earlier = [j for j in exact
                               if j != index
                               and sequence < own_sequence]
                    if earlier:
                        parents[index].extend(earlier)
                    elif index in exact:
                        parents[index].append(index)  # self-loop
                    else:
                        placeholder_roots[index].add(
                            f"derived:{parent}")
                    continue
                # Observation-instance reference ev:...#<index>
                # against nodes keyed by bare evidence id.
                instances = [j for j in evidence_instances(base)
                             if nodes[j].record_id == base]
                if sequence < len(instances) \
                        and instances[sequence] < index:
                    parents[index].append(instances[sequence])
                elif sequence < len(instances) \
                        and instances[sequence] == index:
                    parents[index].append(index)  # self-loop
                else:
                    placeholder_roots[index].add(
                        f"derived:{parent}")
                continue
            # Generic record-id reference (graph edge; node
            # order does not matter).  Duplicate instances of
            # the parent all count, except the node itself.
            targets = by_record_id.get(parent, [])
            if not targets:
                placeholder_roots[index].add(f"derived:{parent}")
            elif targets == [index]:
                parents[index].append(index)  # self-loop
            else:
                parents[index].extend(
                    j for j in targets if j != index)
        # Deduplicate edges, keep deterministic order.
        parents[index] = list(dict.fromkeys(parents[index]))

    # --- SCC condensation (iterative Tarjan) ---
    index_counter = 0
    indices: list[Optional[int]] = [None] * n
    lowlink = [0] * n
    on_stack = [False] * n
    stack: list[int] = []
    component_of = [-1] * n
    components: list[list[int]] = []

    for root in range(n):
        if indices[root] is not None:
            continue
        work: list[tuple[int, int]] = [(root, 0)]
        while work:
            node_index, child_pos = work[-1]
            if child_pos == 0:
                indices[node_index] = index_counter
                lowlink[node_index] = index_counter
                index_counter += 1
                stack.append(node_index)
                on_stack[node_index] = True
            recursed = False
            children = parents[node_index]
            while child_pos < len(children):
                child = children[child_pos]
                child_pos += 1
                if indices[child] is None:
                    work[-1] = (node_index, child_pos)
                    work.append((child, 0))
                    recursed = True
                    break
                if on_stack[child]:
                    lowlink[node_index] = min(
                        lowlink[node_index], indices[child])
            if recursed:
                continue
            work.pop()
            if work:
                caller = work[-1][0]
                lowlink[caller] = min(
                    lowlink[caller], lowlink[node_index])
            if lowlink[node_index] == indices[node_index]:
                component: list[int] = []
                while True:
                    member = stack.pop()
                    on_stack[member] = False
                    component_of[member] = len(components)
                    component.append(member)
                    if member == node_index:
                        break
                components.append(component)

    # --- Roots per component: iterative postorder over the DAG ---
    comp_parents: list[set[int]] = [
        set() for _ in components]
    comp_own_roots: list[set[str]] = []
    for comp_index, members in enumerate(components):
        own: set[str] = set()
        cyclic = len(members) > 1 or any(
            member in parents[member] for member in members)
        if cyclic:
            own.add("cycle:" + min(
                nodes[m].record_id for m in members))
        for member in members:
            own |= terminal_roots[member]
            own |= placeholder_roots[member]
            for parent in parents[member]:
                parent_comp = component_of[parent]
                if parent_comp != comp_index:
                    comp_parents[comp_index].add(parent_comp)
        comp_own_roots.append(own)

    comp_roots: list[Optional[frozenset[str]]] = \
        [None] * len(components)
    for start in range(len(components)):
        if comp_roots[start] is not None:
            continue
        work = [(start, False)]
        while work:
            comp_index, expanded = work.pop()
            if comp_roots[comp_index] is not None:
                continue
            if not expanded:
                work.append((comp_index, True))
                for parent_comp in comp_parents[comp_index]:
                    if comp_roots[parent_comp] is None:
                        work.append((parent_comp, False))
                continue
            roots = set(comp_own_roots[comp_index])
            for parent_comp in comp_parents[comp_index]:
                roots |= comp_roots[parent_comp] or frozenset()
            comp_roots[comp_index] = frozenset(roots)

    instance_roots = [
        comp_roots[component_of[i]] or frozenset()
        for i in range(n)]

    # --- Selection ---
    if selected is None:
        selected_ids = list(by_record_id)
    else:
        selected_ids = list(dict.fromkeys(selected))
    root_by_record: dict[str, frozenset[str]] = {}
    for selected_id in selected_ids:
        if not isinstance(selected_id, str):
            raise ValueError("selected ids must be strings")
        instances = by_record_id.get(selected_id, [])
        if not instances:
            split = _split_record_id(selected_id)
            if split is not None:
                base, sequence = split
                base_instances = [
                    j for j in evidence_instances(base)
                    if nodes[j].record_id == base]
                if sequence < len(base_instances):
                    instances = [base_instances[sequence]]
        if not instances:
            # External selected id: known dependency, unknown
            # origin -- one unverified placeholder root.
            root_by_record[selected_id] = frozenset(
                {f"derived:{selected_id}"})
            continue
        roots: set[str] = set()
        for instance in instances:
            roots |= instance_roots[instance]
        root_by_record[selected_id] = frozenset(roots)

    all_roots: set[str] = set()
    for roots in root_by_record.values():
        all_roots |= roots
    unverified = tuple(sorted(
        rid for rid, roots in root_by_record.items()
        if any(r.startswith(_UNVERIFIED_PREFIXES) for r in roots)))
    return RootAnalysis(
        roots=frozenset(all_roots),
        root_by_record=root_by_record,
        unverified_record_ids=unverified,
    )


def independent_roots(
        nodes: Iterable[ProvenanceNode],
        selected: Optional[Iterable[str]] = None) -> frozenset[str]:
    """Just the root set; see ``dependency_roots``."""
    return dependency_roots(nodes, selected).roots


def record_dependency_roots(
        records: Iterable[Any],
        selected_record_ids: Optional[Iterable[str]] = None
        ) -> RootAnalysis:
    """Roots per stored record, keyed by ``record_id``.

    Records are duck-typed: ``evidence_id``, ``provenance``,
    optional ``sequence`` / ``record_id``.  Nodes are ordered
    by sequence so bare evidence-id ``derived_from`` shorthand
    resolves only against earlier records (exactly one match
    resolves; ambiguous/external/future is an unverified
    placeholder, never expanded to all matching records).
    ``selected_record_ids`` restricts which records' roots are
    reported (e.g. the live view) while derivation still
    resolves through the full history.
    """
    records = list(records)
    ordered = sorted(
        records,
        key=lambda r: getattr(r, "sequence", 0))
    nodes = []
    for index, record in enumerate(ordered):
        sequence = getattr(record, "sequence", index)
        record_id = getattr(
            record, "record_id",
            f"{record.evidence_id}#{sequence}")
        nodes.append(ProvenanceNode(
            record_id=record_id, provenance=record.provenance))
    return dependency_roots(nodes, selected_record_ids)


def expected_duplicate_of(
        prior_records: Iterable[Any],
        evidence_id: str,
        provenance: Provenance) -> Optional[str]:
    """Record id a new record would duplicate, or ``None``.

    Identical text from the same source (or with unspecified
    provenance on either side) duplicates the earliest such
    live record; identical text from a different declared
    source is a separate record.  A record already superseded
    by an earlier record is not live, so re-adding its text
    is a new live record, not a duplicate of a dead one.
    Shared by memory append and gate recomputation so the two
    cannot drift.
    """
    prior = list(prior_records)
    superseded = {r.supersedes for r in prior
                  if getattr(r, "supersedes", None)}
    for record in prior:
        if record.evidence_id != evidence_id \
                or getattr(record, "duplicate_of", None) is not None:
            continue
        record_id = getattr(
            record, "record_id",
            f"{record.evidence_id}#{record.sequence}")
        if record_id in superseded:
            continue
        same_source = (
            record.provenance.source_id == provenance.source_id)
        if same_source or not (
                record.provenance.source_specified
                and provenance.source_specified):
            return record_id
    return None


# ---------------------------------------------------------------------------
# Provenance strengthening: source registry + independence analysis.
#
# Downgrade-only.  See docs/provenance-strengthening.md for the
# decision record, threshold rationale, and limits.  In short:
# a suspicious pair of roots is merged into ONE effective root
# carrying a suspicion flag, and that merged root contributes
# ZERO to ``verified_root_count`` (only unsuspicious distinct
# roots count as verified).  Nothing in this section can make
# an unverified or dependent claim count as independent.
# ---------------------------------------------------------------------------

#: Caller-supplied timestamp: epoch-style number or an
#: ISO-8601-style string.  Values are only ever compared with
#: values of the same category (number vs number, string vs
#: string, lexicographically); mixing categories raises
#: ``ValueError`` instead of guessing an ordering.  No wall
#: clock is consulted, so analysis is deterministic.
Timestamp = Union[int, float, str]

#: Default character-shingle Jaccard threshold for a
#: near-duplicate suspicion.  See the docs for the rationale:
#: copy-with-small-edits stays well above 0.8, independent
#: wording of the same event falls well below it.
DEFAULT_SIMILARITY_THRESHOLD = 0.8

#: Default character shingle size for content fingerprinting.
DEFAULT_SHINGLE_SIZE = 3

_SOURCE_REGISTRY_FORMAT = "haru-source-registry-v1"


def _validate_timestamp(value: Any, field_name: str) -> Timestamp:
    if isinstance(value, bool) \
            or not isinstance(value, (int, float, str)):
        raise ValueError(
            f"{field_name} must be a number or string timestamp "
            f"supplied by the caller, not {type(value).__name__}")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{field_name} must be finite")
    if isinstance(value, str):
        if not value.strip():
            raise ValueError(f"{field_name} must not be empty")
        return value.strip()
    return value


def _timestamp_category(value: Timestamp) -> str:
    return "string" if isinstance(value, str) else "number"


def _compare_timestamps(a: Timestamp, b: Timestamp,
                        context: str) -> int:
    """-1 / 0 / 1 for a vs b; mixed categories raise."""
    if _timestamp_category(a) != _timestamp_category(b):
        raise ValueError(
            f"{context}: cannot compare a "
            f"{_timestamp_category(a)} timestamp with a "
            f"{_timestamp_category(b)} timestamp; supply "
            "timestamps in one consistent form")
    if a < b:  # type: ignore[operator]
        return -1
    if a > b:  # type: ignore[operator]
        return 1
    return 0


def _validate_optional_label(value: Any,
                             field_name: str) -> Optional[str]:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(
            f"{field_name} must be None or a string, not "
            f"{type(value).__name__}")
    stripped = value.strip()
    return stripped or None


@dataclass(frozen=True)
class SourceIdentity:
    """One registered source identity, as declared.

    Registration records a claim (``source_id`` plus optional
    declared name / organization, first seen at a
    caller-supplied time); it does not authenticate it.  A
    registered source is never thereby *verified*
    independent -- the registry only lets analysis notice
    aliasing (two ids declaring the same name/org),
    unregistered ids, and records predating ``first_seen``.
    """

    source_id: str
    first_seen: Timestamp
    declared_name: Optional[str] = None
    declared_org: Optional[str] = None

    def __post_init__(self) -> None:
        if not isinstance(self.source_id, str) \
                or not self.source_id.strip():
            raise ValueError(
                "source_id must be a non-empty string")
        object.__setattr__(
            self, "source_id", self.source_id.strip())
        object.__setattr__(
            self, "first_seen",
            _validate_timestamp(self.first_seen, "first_seen"))
        object.__setattr__(
            self, "declared_name",
            _validate_optional_label(
                self.declared_name, "declared_name"))
        object.__setattr__(
            self, "declared_org",
            _validate_optional_label(
                self.declared_org, "declared_org"))

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "first_seen": self.first_seen,
            "declared_name": self.declared_name,
            "declared_org": self.declared_org,
        }

    @classmethod
    def from_dict(cls, data: Any) -> "SourceIdentity":
        if not isinstance(data, dict):
            raise ValueError(
                "source identity must be an object, not "
                f"{type(data).__name__}")
        unknown = set(data) - {"source_id", "first_seen",
                               "declared_name", "declared_org"}
        if unknown:
            raise ValueError(
                f"unknown source identity keys: {sorted(unknown)}")
        if "source_id" not in data or "first_seen" not in data:
            raise ValueError(
                "source identity requires source_id and "
                "first_seen")
        return cls(
            source_id=data["source_id"],
            first_seen=data["first_seen"],
            declared_name=data.get("declared_name"),
            declared_org=data.get("declared_org"),
        )


class SourceRegistry:
    """Declared source identities, checkpoint-serializable.

    ``to_dict`` / ``from_dict`` round-trip through JSON
    (``{"format": "haru-source-registry-v1", "sources":
    [...]}``, sorted by ``source_id``), so a registry can be
    stored beside a memory checkpoint.  Like a checkpoint,
    the dict carries no signature: whoever produced it could
    have invented the identities, and analysis treats them
    as declarations, never as authentication.
    """

    def __init__(
            self,
            identities: Iterable[SourceIdentity] = ()) -> None:
        self._by_id: dict[str, SourceIdentity] = {}
        for identity in identities:
            self.add(identity)

    def __len__(self) -> int:
        return len(self._by_id)

    def __contains__(self, source_id: Any) -> bool:
        return isinstance(source_id, str) \
            and source_id.strip() in self._by_id

    def get(self, source_id: str) -> Optional[SourceIdentity]:
        if not isinstance(source_id, str):
            return None
        return self._by_id.get(source_id.strip())

    @property
    def identities(self) -> tuple[SourceIdentity, ...]:
        return tuple(
            self._by_id[key] for key in sorted(self._by_id))

    def register(self, source_id: str, first_seen: Timestamp,
                 declared_name: Optional[str] = None,
                 declared_org: Optional[str] = None
                 ) -> SourceIdentity:
        """Register (or re-declare) one source identity."""
        return self.add(SourceIdentity(
            source_id=source_id, first_seen=first_seen,
            declared_name=declared_name,
            declared_org=declared_org))

    def add(self, identity: SourceIdentity) -> SourceIdentity:
        """Add an identity; returns the stored identity.

        Re-registering the same ``source_id`` is idempotent
        for the same declaration: ``first_seen`` keeps the
        earliest supplied value (it never moves later), and a
        previously missing name/org may be filled in.  A
        conflicting declared name/org for an existing id
        raises ``ValueError`` -- one id claiming two
        identities is exactly the ambiguity the registry
        exists to surface, never silently overwritten.
        """
        if not isinstance(identity, SourceIdentity):
            raise ValueError(
                "registry entries must be SourceIdentity "
                f"instances, not {type(identity).__name__}")
        existing = self._by_id.get(identity.source_id)
        if existing is None:
            self._by_id[identity.source_id] = identity
            return identity
        for field_name in ("declared_name", "declared_org"):
            old = getattr(existing, field_name)
            new = getattr(identity, field_name)
            if old is not None and new is not None \
                    and old.casefold() != new.casefold():
                raise ValueError(
                    f"source {identity.source_id!r} already "
                    f"registered with {field_name} {old!r}; "
                    f"conflicting re-declaration {new!r}")
        earlier = existing.first_seen
        if _compare_timestamps(
                identity.first_seen, existing.first_seen,
                f"first_seen for source "
                f"{identity.source_id!r}") < 0:
            earlier = identity.first_seen
        merged = SourceIdentity(
            source_id=existing.source_id,
            first_seen=earlier,
            declared_name=existing.declared_name
            or identity.declared_name,
            declared_org=existing.declared_org
            or identity.declared_org,
        )
        self._by_id[identity.source_id] = merged
        return merged

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": _SOURCE_REGISTRY_FORMAT,
            "sources": [identity.to_dict()
                        for identity in self.identities],
        }

    # Checkpoint-flavoured aliases: the dict form is meant to
    # be stored alongside a memory checkpoint.
    def to_checkpoint(self) -> dict[str, Any]:
        return self.to_dict()

    @classmethod
    def from_dict(cls, data: Any) -> "SourceRegistry":
        """Strict inverse of ``to_dict``.

        Unknown keys, a wrong format tag, non-list sources,
        or a duplicated ``source_id`` in the dict raise
        ``ValueError`` rather than being repaired silently.
        ``None`` means an empty registry (old checkpoints
        without one).
        """
        if data is None:
            return cls()
        if not isinstance(data, dict):
            raise ValueError(
                "source registry must be an object or null, "
                f"not {type(data).__name__}")
        unknown = set(data) - {"format", "sources"}
        if unknown:
            raise ValueError(
                f"unknown source registry keys: "
                f"{sorted(unknown)}")
        if data.get("format", _SOURCE_REGISTRY_FORMAT) \
                != _SOURCE_REGISTRY_FORMAT:
            raise ValueError(
                f"unsupported source registry format: "
                f"{data.get('format')!r}")
        sources = data.get("sources", [])
        if not isinstance(sources, list):
            raise ValueError("registry sources must be a list")
        registry = cls()
        seen: set[str] = set()
        for entry in sources:
            identity = SourceIdentity.from_dict(entry)
            if identity.source_id in seen:
                raise ValueError(
                    "duplicate source_id in registry dict: "
                    f"{identity.source_id!r}")
            seen.add(identity.source_id)
            registry.add(identity)
        return registry

    @classmethod
    def from_checkpoint(cls, data: Any) -> "SourceRegistry":
        return cls.from_dict(data)

    def __eq__(self, other: Any) -> bool:
        return isinstance(other, SourceRegistry) \
            and self._by_id == other._by_id

    def __repr__(self) -> str:
        return f"SourceRegistry({list(self.identities)!r})"


# -- Content fingerprinting -------------------------------------------

def _validate_shingle_size(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) \
            or value < 1:
        raise ValueError(
            "shingle_size must be a positive int, not "
            f"{value!r}")
    return value


def normalize_for_fingerprint(text: str) -> str:
    """Normalization applied before shingling.

    NFKC + casefold, keeping only alphanumeric characters:
    whitespace, punctuation, and symbols are dropped, so a
    copy that only reflows spacing or punctuation still
    fingerprints identically.  This is a suspicion heuristic
    only; it is never used to rewrite stored text.
    """
    if not isinstance(text, str):
        raise ValueError("text must be a string")
    folded = unicodedata.normalize("NFKC", text).casefold()
    return "".join(ch for ch in folded if ch.isalnum())


def content_fingerprint(
        text: str,
        shingle_size: int = DEFAULT_SHINGLE_SIZE
        ) -> frozenset[str]:
    """Character-shingle set of ``text`` after normalization.

    Texts shorter than one shingle fingerprint as their
    whole normalized form (so identical short texts still
    match exactly); empty / punctuation-only texts have an
    empty fingerprint and can never raise a suspicion --
    there is no content to copy.
    """
    size = _validate_shingle_size(shingle_size)
    normalized = normalize_for_fingerprint(text)
    if not normalized:
        return frozenset()
    if len(normalized) <= size:
        return frozenset({normalized})
    return frozenset(
        normalized[i:i + size]
        for i in range(len(normalized) - size + 1))


def shingle_jaccard(
        text_a: str, text_b: str,
        shingle_size: int = DEFAULT_SHINGLE_SIZE) -> float:
    """Jaccard similarity of two texts' shingle sets.

    1.0 for identical normalized content, 0.0 when either
    side has no fingerprintable content or the shingle sets
    are disjoint.  Similarity is evidence for a suspicion
    flag, never proof of derivation (see docs).
    """
    a = content_fingerprint(text_a, shingle_size)
    b = content_fingerprint(text_b, shingle_size)
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


# -- Independence analysis --------------------------------------------

@dataclass(frozen=True)
class IndependenceRecord:
    """One record instance fed to ``analyze_independence``.

    ``text`` may be ``None`` (no content available to
    fingerprint; the record then takes part in root counting
    only).  ``observed_at`` is a caller-supplied timestamp
    used solely for republication timing; ``None`` means
    timing unknown, never "now".
    """

    record_id: str
    text: Optional[str] = None
    provenance: Provenance = field(default_factory=Provenance)
    observed_at: Optional[Timestamp] = None

    def __post_init__(self) -> None:
        if not isinstance(self.record_id, str) \
                or not self.record_id.strip():
            raise ValueError(
                "record_id must be a non-empty string")
        if self.text is not None \
                and not isinstance(self.text, str):
            raise ValueError("record text must be None or a string")
        if not isinstance(self.provenance, Provenance):
            raise ValueError(
                "record provenance must be a Provenance")
        if self.observed_at is not None:
            object.__setattr__(
                self, "observed_at",
                _validate_timestamp(
                    self.observed_at, "observed_at"))

    @property
    def source_id(self) -> Optional[str]:
        return self.provenance.source_id


@dataclass(frozen=True)
class IndependenceFlag:
    """One downgrade / suspicion raised by the analysis.

    ``kind`` is one of ``possible_republication`` (near-
    duplicate content, later timestamp), ``near_duplicate_
    suspicion`` (near-duplicate, timing unknown or
    simultaneous), ``shared_declared_identity`` (two source
    ids declaring the same name/org in the registry),
    ``unregistered_source`` (root source absent from a
    supplied registry), or ``record_before_source_first_
    seen``.  ``similarity`` is the shingle Jaccard score for
    content flags, else ``None``.
    """

    kind: str
    record_ids: tuple[str, ...]
    source_ids: tuple[str, ...] = ()
    similarity: Optional[float] = None
    earlier_record_id: Optional[str] = None
    later_record_id: Optional[str] = None
    timing_relation: str = "not_applicable"
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "record_ids": list(self.record_ids),
            "source_ids": list(self.source_ids),
            "similarity": self.similarity,
            "earlier_record_id": self.earlier_record_id,
            "later_record_id": self.later_record_id,
            "timing_relation": self.timing_relation,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class RecordIndependence:
    """Per-record outcome: declared roots vs effective roots.

    ``declared_roots`` is what ``dependency_roots`` computes
    from the declarations alone; ``roots`` is after
    suspicious roots have been merged into flagged
    ``suspicious:...`` clusters.  ``unverified`` means at
    least one of the record's roots does not count as
    verified (unspecified / placeholder origin, suspicion
    merge, or registry taint).
    """

    record_id: str
    source_id: Optional[str]
    declared_roots: frozenset[str]
    roots: frozenset[str]
    flag_kinds: tuple[str, ...] = ()
    suspicious: bool = False
    unverified: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_id": self.record_id,
            "source_id": self.source_id,
            "declared_roots": sorted(self.declared_roots),
            "roots": sorted(self.roots),
            "flag_kinds": list(self.flag_kinds),
            "suspicious": self.suspicious,
            "unverified": self.unverified,
        }


@dataclass(frozen=True)
class IndependenceReport:
    """Result of ``analyze_independence``.

    Counting, precisely:

    - ``effective_roots`` / ``effective_root_count``: roots
      after merging suspicious pairs.  A suspicious pair
      counts as exactly ONE effective root (labelled
      ``suspicious:<root>+<root>``), never two.
    - ``verified_roots`` / ``verified_root_count``: only
      unsuspicious, untainted, specified distinct roots.
      A suspicious merged root contributes ZERO here -- its
      independence is flagged UNVERIFIED, so acceptance
      logic requiring verified roots must not count it.
    - ``declared_roots``: the pre-strengthening root set,
      for comparison; it is always a superset in count.
    """

    record_reports: tuple[RecordIndependence, ...]
    root_by_record: dict[str, frozenset[str]]
    declared_root_by_record: dict[str, frozenset[str]]
    effective_roots: frozenset[str]
    verified_roots: frozenset[str]
    declared_roots: frozenset[str]
    flags: tuple[IndependenceFlag, ...] = ()
    suspicious_record_ids: tuple[str, ...] = ()
    unverified_record_ids: tuple[str, ...] = ()
    similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD
    shingle_size: int = DEFAULT_SHINGLE_SIZE

    @property
    def verified_root_count(self) -> int:
        return len(self.verified_roots)

    @property
    def effective_root_count(self) -> int:
        return len(self.effective_roots)

    @property
    def independence_count(self) -> int:
        """Effective (post-merge) root count.

        Acceptance decisions should use
        ``verified_root_count``; this count still includes
        flagged suspicious clusters (as one root each) and
        unverified placeholders.
        """
        return self.effective_root_count

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_reports": [r.to_dict()
                               for r in self.record_reports],
            "root_by_record": {
                k: sorted(v)
                for k, v in sorted(self.root_by_record.items())
            },
            "declared_root_by_record": {
                k: sorted(v) for k, v in sorted(
                    self.declared_root_by_record.items())
            },
            "effective_roots": sorted(self.effective_roots),
            "verified_roots": sorted(self.verified_roots),
            "declared_roots": sorted(self.declared_roots),
            "flags": [f.to_dict() for f in self.flags],
            "suspicious_record_ids":
                list(self.suspicious_record_ids),
            "unverified_record_ids":
                list(self.unverified_record_ids),
            "verified_root_count": self.verified_root_count,
            "effective_root_count": self.effective_root_count,
            "similarity_threshold": self.similarity_threshold,
            "shingle_size": self.shingle_size,
        }


def _coerce_independence_record(
        item: Any, index: int) -> IndependenceRecord:
    """Adapt the record shapes callers already have.

    Accepted: ``IndependenceRecord``; ``Observation`` / plain
    ``str`` (synthetic ``observation:<index>`` id, so
    ``derived_from`` evidence-id shorthand cannot resolve --
    use stored records for derivation); ``ProvenanceNode``
    (no text); stored-record duck types with ``record_id`` /
    ``evidence_id`` + ``sequence``, ``source_text`` / ``text``
    and ``provenance`` (e.g. ``HaruMemory`` records, whose
    ``observed_at`` / ``timestamp`` / ``recorded_at``
    attribute is used when present); and checkpoint-style
    dicts with the same keys (``provenance`` as a dict, or
    ``source_id`` / ``derived_from`` shorthand).
    """
    if isinstance(item, IndependenceRecord):
        return item
    if isinstance(item, Observation):
        return IndependenceRecord(
            record_id=f"observation:{index}",
            text=item.text, provenance=item.provenance)
    if isinstance(item, str):
        return IndependenceRecord(
            record_id=f"observation:{index}", text=item)
    if isinstance(item, ProvenanceNode):
        return IndependenceRecord(
            record_id=item.record_id, text=None,
            provenance=item.provenance)
    if isinstance(item, dict):
        record_id = item.get("record_id")
        if record_id is None and item.get("evidence_id") \
                is not None:
            record_id = (f"{item['evidence_id']}"
                         f"#{item.get('sequence', index)}")
        if record_id is None:
            record_id = f"record:{index}"
        if "provenance" in item:
            raw = item["provenance"]
            provenance = raw if isinstance(raw, Provenance) \
                else Provenance.from_dict(raw)
        elif "source_id" in item or "derived_from" in item:
            provenance = Provenance(
                source_id=item.get("source_id"),
                derived_from=item.get("derived_from", ()),
                origin_note=item.get("origin_note"))
        else:
            provenance = Provenance()
        observed = None
        for key in ("observed_at", "timestamp", "recorded_at"):
            if item.get(key) is not None:
                observed = item[key]
                break
        return IndependenceRecord(
            record_id=record_id,
            text=item.get("source_text", item.get("text")),
            provenance=provenance, observed_at=observed)
    # Duck-typed stored record.
    record_id = getattr(item, "record_id", None)
    if record_id is None and getattr(item, "evidence_id", None) \
            is not None:
        record_id = (f"{item.evidence_id}"
                     f"#{getattr(item, 'sequence', index)}")
    if record_id is None:
        record_id = f"record:{index}"
    provenance = getattr(item, "provenance", None)
    if provenance is None:
        if getattr(item, "source_id", None) is not None:
            provenance = Provenance(
                source_id=item.source_id,
                derived_from=getattr(item, "derived_from", ()))
        else:
            provenance = Provenance()
    text = getattr(item, "source_text", None)
    if text is None:
        text = getattr(item, "text", None)
    observed = None
    for attr in ("observed_at", "timestamp", "recorded_at"):
        if getattr(item, attr, None) is not None:
            observed = getattr(item, attr)
            break
    try:
        return IndependenceRecord(
            record_id=record_id, text=text,
            provenance=provenance, observed_at=observed)
    except ValueError as exc:
        raise ValueError(f"record {index}: {exc}") from exc


class _UnionFind:
    """Deterministic union-find over root strings."""

    def __init__(self, items: Iterable[str]) -> None:
        self._parent = {item: item for item in items}

    def find(self, item: str) -> str:
        parent = self._parent
        root = item
        while parent[root] != root:
            root = parent[root]
        while parent[item] != root:
            parent[item], item = root, parent[item]
        return root

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            # Lexicographically smaller label wins, so cluster
            # identity does not depend on pair visit order.
            keep, drop = (ra, rb) if ra < rb else (rb, ra)
            self._parent[drop] = keep

    def clusters(self) -> dict[str, tuple[str, ...]]:
        groups: dict[str, list[str]] = {}
        for item in self._parent:
            groups.setdefault(self.find(item), []).append(item)
        return {key: tuple(sorted(members))
                for key, members in groups.items()}


def analyze_independence(
        records: Iterable[Any],
        *,
        registry: Optional[SourceRegistry] = None,
        similarity_threshold: float =
        DEFAULT_SIMILARITY_THRESHOLD,
        shingle_size: int = DEFAULT_SHINGLE_SIZE,
        min_fingerprint_chars: int = 20,
        selected_record_ids: Optional[Iterable[str]] = None,
        ) -> IndependenceReport:
    """Downgrade-only independence analysis over ``records``.

    Base roots come from ``dependency_roots`` over the full
    record list (input order is record order, as there).
    Then, among the selected records (default: all):

    - Two records with *different specified* ``source_id``s
      whose normalized texts have character-shingle Jaccard
      similarity >= ``similarity_threshold`` (inclusive)
      raise a dependency suspicion, unless their declared
      root sets are already identical (honestly declared
      derivation already explains the similarity and is not
      punished).  Same-source pairs and unspecified-source
      records never raise a content suspicion: the former
      already share a root, the latter already count as
      unverified and must not taint a specified source.
      With caller timestamps on both sides, the later record
      is flagged ``possible_republication``; equal or missing
      timestamps give ``near_duplicate_suspicion`` with
      timing ``simultaneous`` / ``unknown``.
    - If a ``registry`` is supplied: two source ids
      declaring the same name or org raise
      ``shared_declared_identity``; a root whose source is
      absent from the registry is tainted
      (``unregistered_source``); a record timestamped before
      its source's ``first_seen`` taints its own root
      (``record_before_source_first_seen``).  Registration
      itself never verifies anything.
    - Suspicious roots are merged (transitively) into one
      effective ``suspicious:...`` root per cluster and
      contribute zero to ``verified_root_count``.

    ``min_fingerprint_chars`` (default 20) is the minimum
    normalized length before content suspicion applies:
    very short common phrases (e.g. a five-character
    observation two people can independently write
    identically) are too weak as copying evidence, while
    near-duplicate longer texts remain suspicious.
    Callers may pass 0 for the stricter reading.

    This function is a report, not a gate: existing
    acceptance paths keep using ``dependency_roots`` until a
    caller wires ``verified_root_count`` into its decision.
    Pairwise comparison is O(n^2) in the worst case
    (candidate pairs are pruned to records sharing at least
    one shingle); see docs for limits, including paraphrase
    evasion -- dissimilar text is never proof of
    independence.
    """
    if registry is not None \
            and not isinstance(registry, SourceRegistry):
        raise ValueError(
            "registry must be a SourceRegistry or None, not "
            f"{type(registry).__name__}")
    if isinstance(similarity_threshold, bool) \
            or not isinstance(similarity_threshold, (int, float)) \
            or not math.isfinite(similarity_threshold) \
            or not 0 < similarity_threshold <= 1:
        raise ValueError(
            "similarity_threshold must be a number in (0, 1], "
            f"not {similarity_threshold!r}")
    threshold = float(similarity_threshold)
    size = _validate_shingle_size(shingle_size)
    if isinstance(min_fingerprint_chars, bool) \
            or not isinstance(min_fingerprint_chars, int) \
            or min_fingerprint_chars < 0:
        raise ValueError(
            "min_fingerprint_chars must be a non-negative int, "
            f"not {min_fingerprint_chars!r}")

    coerced = [_coerce_independence_record(item, index)
               for index, item in enumerate(records)]
    nodes = [ProvenanceNode(record_id=r.record_id,
                            provenance=r.provenance)
             for r in coerced]
    base = dependency_roots(nodes)

    if selected_record_ids is None:
        selected_indices = list(range(len(coerced)))
        unknown_selected: list[str] = []
    else:
        wanted = list(dict.fromkeys(selected_record_ids))
        for wanted_id in wanted:
            if not isinstance(wanted_id, str):
                raise ValueError(
                    "selected_record_ids must be strings")
        wanted_set = set(wanted)
        selected_indices = [
            i for i, r in enumerate(coerced)
            if r.record_id in wanted_set]
        present = {coerced[i].record_id
                   for i in selected_indices}
        unknown_selected = [w for w in wanted
                            if w not in present]

    # Per-instance declared roots.  dependency_roots keys by
    # record_id and merges duplicate-id instances; a record
    # without derivation has exactly its terminal root, which
    # keeps duplicate-id instances (identical text under X
    # and Y) distinct here.  Derived records use the merged
    # entry, exact whenever record ids are unique (the
    # stored-record contract).
    id_counts: dict[str, int] = {}
    for record in coerced:
        id_counts[record.record_id] = \
            id_counts.get(record.record_id, 0) + 1
    declared_by_index: list[frozenset[str]] = []
    for index, record in enumerate(coerced):
        prov = record.provenance
        if not prov.derived_from:
            if prov.source_specified:
                declared_by_index.append(
                    frozenset({f"source:{prov.source_id}"}))
            elif id_counts[record.record_id] > 1:
                declared_by_index.append(frozenset(
                    {f"unverified:{record.record_id}#{index}"}))
            else:
                declared_by_index.append(frozenset(
                    {f"unverified:{record.record_id}"}))
        else:
            declared_by_index.append(
                base.root_by_record[record.record_id])

    declared_roots: set[str] = set()
    for index in selected_indices:
        declared_roots |= declared_by_index[index]
    for wanted_id in unknown_selected:
        declared_roots.add(f"derived:{wanted_id}")

    union = _UnionFind(declared_roots)
    tainted: set[str] = set()
    # (flag, record indices it attaches to, is_suspicion)
    collected: list[tuple[IndependenceFlag, tuple[int, ...],
                          bool]] = []

    def merge_roots(roots_a: frozenset[str],
                    roots_b: frozenset[str]) -> None:
        members = sorted(roots_a | roots_b)
        for other in members[1:]:
            union.union(members[0], other)

    # -- Content fingerprint suspicions --
    fingerprints: dict[int, frozenset[str]] = {}
    for index in selected_indices:
        record = coerced[index]
        if record.source_id is None or record.text is None:
            continue
        if len(normalize_for_fingerprint(record.text)) \
                < max(min_fingerprint_chars, 1):
            continue
        fingerprint = content_fingerprint(record.text, size)
        if fingerprint:
            fingerprints[index] = fingerprint
    # Candidate pairs share at least one shingle (any pair at
    # or above a positive threshold must).
    shingle_owners: dict[str, list[int]] = {}
    for index in sorted(fingerprints):
        for shingle in fingerprints[index]:
            shingle_owners.setdefault(shingle, []).append(index)
    candidate_pairs: set[tuple[int, int]] = set()
    for owners in shingle_owners.values():
        for pos, left in enumerate(owners):
            for right in owners[pos + 1:]:
                candidate_pairs.add((left, right))
    for left, right in sorted(candidate_pairs):
        rec_a, rec_b = coerced[left], coerced[right]
        if rec_a.source_id == rec_b.source_id:
            continue  # same source: already one root, unchanged
        roots_a = declared_by_index[left]
        roots_b = declared_by_index[right]
        if roots_a == roots_b:
            continue  # declared derivation already explains it
        fp_a, fp_b = fingerprints[left], fingerprints[right]
        similarity = len(fp_a & fp_b) / len(fp_a | fp_b)
        if similarity < threshold:
            continue
        merge_roots(roots_a, roots_b)
        earlier_id: Optional[str] = None
        later_id: Optional[str] = None
        if rec_a.observed_at is not None \
                and rec_b.observed_at is not None:
            order = _compare_timestamps(
                rec_a.observed_at, rec_b.observed_at,
                f"observed_at of {rec_a.record_id!r} and "
                f"{rec_b.record_id!r}")
            if order == 0:
                kind = "near_duplicate_suspicion"
                timing = "simultaneous"
                ordered = (rec_a, rec_b)
            else:
                kind = "possible_republication"
                timing = "later"
                ordered = (rec_a, rec_b) if order < 0 \
                    else (rec_b, rec_a)
                earlier_id = ordered[0].record_id
                later_id = ordered[1].record_id
        else:
            kind = "near_duplicate_suspicion"
            timing = "unknown"
            ordered = (rec_a, rec_b)
        identical = similarity == 1.0
        collected.append((IndependenceFlag(
            kind=kind,
            record_ids=(ordered[0].record_id,
                        ordered[1].record_id),
            source_ids=(ordered[0].source_id or "",
                        ordered[1].source_id or ""),
            similarity=similarity,
            earlier_record_id=earlier_id,
            later_record_id=later_id,
            timing_relation=timing,
            detail=(
                ("identical normalized content" if identical
                 else "near-duplicate content")
                + " under different source ids; roots merged "
                "and flagged unverified (similarity is "
                "suspicion, not proof of derivation)"),
        ), (left, right), True))

    # -- Registry-based downgrades --
    if registry is not None:
        present_sources = {
            coerced[i].source_id for i in selected_indices
            if coerced[i].source_id is not None}
        # Shared declared name/org across two ids: aliasing
        # suspicion, merged only when both ids actually claim
        # a root among the selected records.
        for field_name in ("declared_name", "declared_org"):
            groups: dict[str, list[str]] = {}
            for source_id in sorted(present_sources):
                identity = registry.get(source_id or "")
                label = getattr(identity, field_name, None) \
                    if identity is not None else None
                if label:
                    groups.setdefault(
                        label.casefold(), []).append(
                            source_id or "")
            for label in sorted(groups):
                members = groups[label]
                for pos, source_a in enumerate(members):
                    for source_b in members[pos + 1:]:
                        root_a = f"source:{source_a}"
                        root_b = f"source:{source_b}"
                        if root_a not in declared_roots \
                                or root_b not in declared_roots:
                            continue
                        union.union(root_a, root_b)
                        indices = tuple(
                            i for i in selected_indices
                            if coerced[i].source_id
                            in (source_a, source_b))
                        collected.append((IndependenceFlag(
                            kind="shared_declared_identity",
                            record_ids=tuple(
                                coerced[i].record_id
                                for i in indices),
                            source_ids=(source_a, source_b),
                            detail=(
                                f"source ids declare the same "
                                f"{field_name} in the registry; "
                                "roots merged and flagged "
                                "unverified"),
                        ), indices, True))
        # Unregistered root sources.
        for root in sorted(declared_roots):
            if not root.startswith("source:"):
                continue
            source_id = root[len("source:"):]
            if source_id in registry:
                continue
            tainted.add(root)
            indices = tuple(
                i for i in selected_indices
                if root in declared_by_index[i])
            collected.append((IndependenceFlag(
                kind="unregistered_source",
                record_ids=tuple(coerced[i].record_id
                                 for i in indices),
                source_ids=(source_id,),
                detail=(
                    "root source is absent from the supplied "
                    "registry; root flagged unverified"),
            ), indices, False))
        # Records predating their source's first_seen.
        for index in selected_indices:
            record = coerced[index]
            if record.source_id is None \
                    or record.observed_at is None:
                continue
            identity = registry.get(record.source_id)
            if identity is None:
                continue
            own_root = f"source:{record.source_id}"
            if own_root not in declared_by_index[index]:
                continue
            if _compare_timestamps(
                    record.observed_at, identity.first_seen,
                    f"observed_at of {record.record_id!r} vs "
                    f"first_seen of {record.source_id!r}") < 0:
                tainted.add(own_root)
                collected.append((IndependenceFlag(
                    kind="record_before_source_first_seen",
                    record_ids=(record.record_id,),
                    source_ids=(record.source_id,),
                    detail=(
                        "record timestamp predates the "
                        "source's registered first_seen; root "
                        "flagged unverified"),
                ), (index,), False))

    # -- Clusters, labels, verified set --
    clusters = union.clusters()
    label_by_root: dict[str, str] = {}
    verified_roots: set[str] = set()
    effective_roots: set[str] = set()
    for members in clusters.values():
        if len(members) > 1:
            label = "suspicious:" + "+".join(members)
        else:
            label = members[0]
        effective_roots.add(label)
        for member in members:
            label_by_root[member] = label
        if len(members) == 1 \
                and members[0] not in tainted \
                and not members[0].startswith(
                    _UNVERIFIED_PREFIXES):
            verified_roots.add(members[0])
    merged_roots = {
        member for members in clusters.values()
        if len(members) > 1 for member in members}

    flag_kinds_by_index: dict[int, list[str]] = {}
    suspicious_indices: set[int] = set()
    for flag, indices, is_suspicion in collected:
        for index in indices:
            flag_kinds_by_index.setdefault(index, []).append(
                flag.kind)
            if is_suspicion:
                suspicious_indices.add(index)

    record_reports: list[RecordIndependence] = []
    root_by_record: dict[str, set[str]] = {}
    declared_root_by_record: dict[str, set[str]] = {}
    for index in selected_indices:
        record = coerced[index]
        declared = declared_by_index[index]
        effective = frozenset(
            label_by_root[root] for root in declared)
        unverified = any(
            root in tainted or root in merged_roots
            or root.startswith(_UNVERIFIED_PREFIXES)
            for root in declared)
        record_reports.append(RecordIndependence(
            record_id=record.record_id,
            source_id=record.source_id,
            declared_roots=declared,
            roots=effective,
            flag_kinds=tuple(sorted(set(
                flag_kinds_by_index.get(index, [])))),
            suspicious=index in suspicious_indices,
            unverified=unverified,
        ))
        root_by_record.setdefault(
            record.record_id, set()).update(effective)
        declared_root_by_record.setdefault(
            record.record_id, set()).update(declared)
    for wanted_id in unknown_selected:
        root = f"derived:{wanted_id}"
        root_by_record[wanted_id] = {root}
        declared_root_by_record[wanted_id] = {root}

    suspicious_ids = tuple(sorted({
        coerced[i].record_id for i in suspicious_indices}))
    unverified_ids = tuple(sorted(
        {r.record_id for r in record_reports if r.unverified}
        | set(unknown_selected)))
    return IndependenceReport(
        record_reports=tuple(record_reports),
        root_by_record={k: frozenset(v)
                        for k, v in root_by_record.items()},
        declared_root_by_record={
            k: frozenset(v)
            for k, v in declared_root_by_record.items()},
        effective_roots=frozenset(effective_roots),
        verified_roots=frozenset(verified_roots),
        declared_roots=frozenset(declared_roots),
        flags=tuple(flag for flag, _, _ in collected),
        suspicious_record_ids=suspicious_ids,
        unverified_record_ids=unverified_ids,
        similarity_threshold=threshold,
        shingle_size=size,
    )
