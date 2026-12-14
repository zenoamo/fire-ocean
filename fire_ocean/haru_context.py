"""HARU context layer (layer 3a): integration and contradiction.

New implementation, started 2026-12-14; see ``docs/haru.md``
for the honest status.  Builds on layer 1 (language) and
layer 2 (structure); nothing here is a restoration.

Integration merges entities by *exact name only* -- no synonym
or paraphrase merging -- and keeps every claim with its
evidence id.  The integrated result (entity set, claim
multiset by normalized key, contradiction set) is invariant
under input order; ``to_dict`` sorts so equal integrations
serialize identically regardless of observation order.

Contradiction rule: an asserted claim and a negated claim
with the same subject, normalized content, and object
(本を読んだ vs 新聞を読まなかった do not contradict) contradict when
their explicit time words do not separate them (same time
words, or time unknown on either side).  Different explicit
time words mean no contradiction.  Reported / conditional /
uncertain claims never contradict asserted claims directly;
they are held separately.  A contradiction is recorded as
ambiguous and held -- this layer never resolves which side
is right.

Order invariance, structurally: ``analyze``/``organize`` run
per text, independent of the text's position, so each text
contributes a fixed (structure, integrated claims, entity
names) triple.  Integration only combines those triples --
entity names by set union (first-appearance order is kept in
the tuple, but identity is the set), claims and evidence ids
as multisets (addition commutes), contradictions grouped by
key and emitted sorted.  The ``context_signature`` of an
integration is therefore a function of the *multiset* of
texts, not their order; no permutation can change it unless
the implementation is buggy.  ``check_order_invariance`` is
a regression guard against such bugs, not the proof: it is
exhaustive over distinct permutations for <= 4 texts and a
deterministic seeded sample above that (see its docstring
for the exact coverage trade-off).

Performance: per-text contributions and per-claim content
keys are memoised in bounded LRU caches (exact-text /
exact-claim keys; ``analyze`` and ``predicate_core`` are
deterministic pure functions, so a hit returns exactly what
recomputation would).  This is what makes permutation
re-integration cheap: permuting re-merges cached
contributions instead of re-analyzing every text.  The
caches retain source texts/claims in process memory until
evicted; call ``clear_context_caches()`` to drop them.
Cached structures are never handed out directly --
``integrate`` copies the one mutable field
(``claims_by_kind`` dict) per call, and every other shared
object is a frozen dataclass or tuple.
"""

from __future__ import annotations

import itertools
import random
from collections import Counter
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Any, Optional

from .haru_language import analyze
from .haru_structure import (
    HaruStructure,
    claim_object_key,
    effective_time_words,
    organize,
    predicate_core,
)
from .haru_types import Claim


@dataclass(frozen=True)
class Contradiction:
    """Opposite-polarity claims, held ambiguous, never resolved."""

    subject: Optional[str]
    content: Optional[str]
    positive_evidence_ids: tuple[str, ...]
    negative_evidence_ids: tuple[str, ...]
    time_words: tuple[str, ...] = ()
    object: Optional[str] = None
    status: str = "AMBIGUOUS_HELD"
    resolved: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "subject": self.subject,
            "content": self.content,
            "object": self.object,
            "positive_evidence_ids": list(self.positive_evidence_ids),
            "negative_evidence_ids": list(self.negative_evidence_ids),
            "time_words": list(self.time_words),
            "status": self.status,
            "resolved": self.resolved,
        }


@dataclass(frozen=True)
class IntegratedClaim:
    """A claim plus its source text and effective time words."""

    claim: Claim
    source_text: str
    time_words: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        data = self.claim.to_dict()
        data["source_text"] = self.source_text
        data["effective_time_words"] = list(self.time_words)
        return data


@dataclass(frozen=True)
class HaruContext:
    """Order-invariant integration of several observation texts."""

    structures: tuple[HaruStructure, ...]
    integrated_claims: tuple[IntegratedClaim, ...]
    entity_names: tuple[str, ...]
    contradictions: tuple[Contradiction, ...]

    def claim_multiset(self) -> Counter:
        """Normalized-key multiset; order-invariant by construction.

        Identical to counting ``normalized_claim_key(claim)``
        (subject, content core, object key, polarity, kind);
        the content/object pair comes from the memoised
        ``_content_key`` instead of recomputing the suffix
        stripping in ``predicate_core`` for every claim.
        """
        return Counter(
            (ic.claim.subject, *_content_key(ic.claim),
             ic.claim.polarity, ic.claim.kind)
            for ic in self.integrated_claims)

    def held_claims(self) -> tuple[IntegratedClaim, ...]:
        """Reported/conditional/uncertain/unknown: held separately."""
        return tuple(ic for ic in self.integrated_claims
                     if ic.claim.kind not in ("asserted", "negated"))

    def to_dict(self) -> dict[str, Any]:
        claims = sorted(
            (ic.to_dict() for ic in self.integrated_claims),
            key=lambda d: (str(d["subject"]), str(d["predicate"]),
                           d["polarity"], d["evidence_id"]))
        return {
            "entity_names": sorted(self.entity_names),
            "claims": claims,
            "contradictions": [c.to_dict()
                                for c in self.contradictions],
        }


@lru_cache(maxsize=8192)
def _content_key_cached(
        claim: Claim) -> tuple[Optional[str], Optional[str]]:
    return predicate_core(claim), claim_object_key(claim)


def _content_key(
        claim: Claim) -> tuple[Optional[str], Optional[str]]:
    """Memoised ``(predicate_core, claim_object_key)``.

    ``predicate_core`` strips suffixes by scanning a long
    suffix table, which dominated permutation re-integration
    when recomputed per claim per permutation.  Claims are
    frozen/hashable, so the exact claim is the cache key.
    Unhashable (tampered/duck-typed) claims fall back to
    direct computation, exactly as before caching existed.
    """
    try:
        return _content_key_cached(claim)
    except TypeError:
        return predicate_core(claim), claim_object_key(claim)


@lru_cache(maxsize=512)
def _text_contribution(
        text: str,
) -> tuple[HaruStructure, tuple[IntegratedClaim, ...],
           tuple[str, ...]]:
    """One text's fixed contribution to any integration.

    ``analyze`` is deterministic, so caching by exact text
    returns exactly what recomputation would.  Callers must
    not hand the cached structure out directly (its
    ``claims_by_kind`` dict is mutable); ``integrate`` copies
    that dict per call.
    """
    result = analyze(text)
    structure = organize(result)
    integrated = tuple(
        IntegratedClaim(
            claim=claim, source_text=text,
            time_words=effective_time_words(result, claim))
        for claim in result.claims)
    entity_names = tuple(dict.fromkeys(
        entity.name for entity in structure.entities))
    return structure, integrated, entity_names


def clear_context_caches() -> None:
    """Drop memoised texts/claims (retention + test hygiene)."""
    _text_contribution.cache_clear()
    _content_key_cached.cache_clear()


def context_cache_info() -> dict[str, Any]:
    """LRU statistics for the two context caches."""
    return {
        "text_contribution": _text_contribution.cache_info()
        ._asdict(),
        "content_key": _content_key_cached.cache_info()
        ._asdict(),
    }


def detect_contradictions(
        integrated: tuple[IntegratedClaim, ...]
) -> tuple[Contradiction, ...]:
    """Same subject+content+object, opposite polarity, unseparated time.

    Linear in the number of claims plus their time words.
    The previous pairwise formulation marked a positive claim
    when some negative claim was not time-separated from it
    (separated = both sides carry explicit, disjoint time
    words; a timeless claim is never separated).  That is
    equivalent to the aggregate form used here: a positive
    claim is marked iff a timeless negative exists, or it is
    itself timeless, or its time words intersect the union of
    negative time words (and symmetrically).  The shared
    time words are the intersection of the two unions: a word
    is shared by some non-separated pair iff it appears on
    both sides.  Equivalence is pinned by a reference
    implementation in ``tests/test_haru_performance.py``.
    """
    positives: dict[tuple, list[IntegratedClaim]] = {}
    negatives: dict[tuple, list[IntegratedClaim]] = {}
    for ic in integrated:
        claim = ic.claim
        if claim.subject is None:
            continue
        core, object_key = _content_key(claim)
        if core is None:
            continue
        key = (claim.subject, core, object_key)
        if claim.kind == "asserted" and claim.polarity > 0:
            positives.setdefault(key, []).append(ic)
        elif claim.kind == "negated" and claim.polarity < 0:
            negatives.setdefault(key, []).append(ic)
        # reported/conditional/uncertain never contradict directly.

    out: list[Contradiction] = []
    for key in sorted(set(positives) & set(negatives),
                      key=lambda k: (str(k[0]), str(k[1]),
                                     str(k[2]))):
        pos, neg = positives[key], negatives[key]
        pos_times: set[str] = set()
        neg_times: set[str] = set()
        for p in pos:
            pos_times.update(p.time_words)
        for n in neg:
            neg_times.update(n.time_words)
        pos_timeless = any(not p.time_words for p in pos)
        neg_timeless = any(not n.time_words for n in neg)
        bad_pos = {
            p.claim.evidence_id for p in pos
            if neg_timeless or not p.time_words
            or not neg_times.isdisjoint(p.time_words)}
        if not bad_pos:
            continue
        bad_neg = {
            n.claim.evidence_id for n in neg
            if pos_timeless or not n.time_words
            or not pos_times.isdisjoint(n.time_words)}
        out.append(Contradiction(
            subject=key[0], content=key[1], object=key[2],
            positive_evidence_ids=tuple(sorted(bad_pos)),
            negative_evidence_ids=tuple(sorted(bad_neg)),
            time_words=tuple(sorted(pos_times & neg_times)),
        ))
    return tuple(out)


def integrate(texts: list[str]) -> HaruContext:
    """Integrate observation texts; order-invariant result.

    Repeated texts (within one call or across calls, e.g.
    permutation re-integration in the gate) reuse the cached
    per-text contribution; only the merge runs again.  The
    returned structures are fresh objects with a fresh
    ``claims_by_kind`` dict, so mutating one cannot poison
    the cache or another context.
    """
    structures: list[HaruStructure] = []
    integrated: list[IntegratedClaim] = []
    entity_names: list[str] = []
    seen_entities: set[str] = set()
    for text in texts:
        structure, claims, entities = _text_contribution(text)
        structures.append(replace(
            structure,
            claims_by_kind=dict(structure.claims_by_kind)))
        integrated.extend(claims)
        for name in entities:
            if name not in seen_entities:
                seen_entities.add(name)
                entity_names.append(name)
    integrated_tuple = tuple(integrated)
    return HaruContext(
        structures=tuple(structures),
        integrated_claims=integrated_tuple,
        entity_names=tuple(entity_names),
        contradictions=detect_contradictions(integrated_tuple),
    )


def context_signature(context: HaruContext) -> tuple:
    """Order-invariant identity of an integration.

    Entity set, claim-key multiset, evidence-id multiset, and
    the contradiction set (full records, time words
    included).  Two integrations of the same multiset of
    texts have equal signatures; see the module docstring
    for why that is structural, not empirical.
    """
    return (
        frozenset(context.entity_names),
        context.claim_multiset(),
        Counter(ic.claim.evidence_id
                for ic in context.integrated_claims),
        frozenset(context.contradictions),
    )


def sampled_permutations(
        texts: list[str], max_permutations: int = 12,
        seed: int = 0) -> tuple[tuple[str, ...], ...]:
    """Deterministic permutation sample for order checking.

    Coverage, honestly: for <= 4 texts every *distinct*
    permutation is returned (exhaustive; duplicate texts
    collapse, since re-checking an identical ordering checks
    nothing).  Above 4 texts at most ``max_permutations``
    distinct orderings are returned -- identity, reversed,
    sorted, reverse-sorted, then ``random.Random(seed)``
    shuffles, de-duplicated, in that order -- out of ``n!``
    possible orderings.  That sample cannot prove invariance
    by itself; it is a regression guard on top of the
    structural argument in the module docstring, and its
    size is a hard cap (unlike a rotations-plus-shuffles
    scheme, whose count grows with ``n``).
    """
    if max_permutations < 1:
        raise ValueError("max_permutations must be >= 1")
    items = list(texts)
    if len(items) <= 4:
        return tuple(dict.fromkeys(
            itertools.permutations(items)))
    candidates: list[tuple[str, ...]] = [
        tuple(items),
        tuple(reversed(items)),
        tuple(sorted(items)),
        tuple(sorted(items, reverse=True)),
    ]
    seen = set(candidates)
    rng = random.Random(seed)
    attempts = 0
    while len(candidates) < max_permutations \
            and attempts < 100 * max_permutations:
        attempts += 1
        shuffled = list(items)
        rng.shuffle(shuffled)
        key = tuple(shuffled)
        if key not in seen:
            seen.add(key)
            candidates.append(key)
    return tuple(candidates[:max_permutations])


@dataclass(frozen=True)
class OrderInvarianceReport:
    """Result of ``check_order_invariance`` (see its docstring)."""

    texts: int
    permutations_checked: int
    exhaustive: bool
    mismatches: int
    seed: int = 0
    max_permutations: int = 12

    @property
    def ok(self) -> bool:
        return self.mismatches == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "texts": self.texts,
            "permutations_checked": self.permutations_checked,
            "exhaustive": self.exhaustive,
            "mismatches": self.mismatches,
            "seed": self.seed,
            "max_permutations": self.max_permutations,
            "ok": self.ok,
        }


def check_order_invariance(
        texts: list[str], max_permutations: int = 12,
        seed: int = 0) -> OrderInvarianceReport:
    """Re-integrate sampled permutations; compare signatures.

    Exhaustive for <= 4 texts; above that a deterministic
    sample of at most ``max_permutations`` orderings (see
    ``sampled_permutations`` for the exact selection and the
    trade-off).  Per-text contributions are cached, so each
    permutation costs a merge, not a re-analysis.  This is
    the fast path a gate order-invariance check should call
    instead of re-integrating an unbounded rotation set.
    """
    items = list(texts)
    permutations = sampled_permutations(
        items, max_permutations=max_permutations, seed=seed)
    base = context_signature(integrate(items))
    mismatches = sum(
        1 for permuted in permutations
        if context_signature(integrate(list(permuted))) != base)
    return OrderInvarianceReport(
        texts=len(items),
        permutations_checked=len(permutations),
        exhaustive=len(items) <= 4,
        mismatches=mismatches,
        seed=seed,
        max_permutations=max_permutations,
    )
