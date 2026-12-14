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

Deterministic and JSON-serializable throughout.
"""

from __future__ import annotations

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
