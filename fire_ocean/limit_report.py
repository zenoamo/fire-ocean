"""Residual regularity after a hypothesis class has nothing to say.

The scan is a human prior, not a new predictive schema and not
evidence that a rejected world has been understood.  It asks one
question of the observed triples: does any freely reduced word in
the observed maps and their partial inverses act as the identity?

Definitional cancellation (a generator immediately followed by the
inverse built from the same map) is excluded.  Those words are the
identity for every bijection, structured or not.  A flag puts them
back so that exclusion can be ablated.

The scan does not read a probe, does not emit an object prediction,
and does not name a group.  A law that holds only because the word
was made long enough to fit one family would be a prior aimed at
that family; the length bound is a parameter for that reason.
"""

from __future__ import annotations

from dataclasses import dataclass

from .graph import Triple


Generator = tuple[int, str]
Word = tuple[Generator, ...]


@dataclass(frozen=True)
class WordLaw:
    """A word that failed nowhere it could be evaluated."""

    length: int
    verified: int
    undefined: int
    definitional: bool
    word: Word

    def text(self) -> str:
        parts = []
        for sign, name in self.word:
            parts.append(name if sign == 1 else f"{name}^-1")
        return " ".join(parts)


@dataclass(frozen=True)
class RelationCoverage:
    """How much of one relation was actually observed."""

    relation: str
    defined: int
    missing: int


@dataclass(frozen=True)
class ObservationCoverage:
    """Coverage is a count of missing pairs, not a claim that no structure exists."""

    n_entities: int
    conflicts: tuple[str, ...]
    relations: tuple[RelationCoverage, ...]
    unobserved: tuple[str, ...]

    @property
    def min_defined(self) -> int:
        if not self.relations:
            return 0
        return min(row.defined for row in self.relations)

    @property
    def total(self) -> bool:
        """Every known relation is a total function, and none conflict.

        A missing entity is an incomplete observation.  It is not
        evidence that the missing pair had no value.
        """
        return (self.n_entities > 0
                and not self.conflicts
                and not self.unobserved
                and bool(self.relations)
                and all(row.missing == 0 for row in self.relations))


@dataclass(frozen=True)
class ResidualScan:
    """Laws are exact on their defined set.  They are not probabilities."""

    n_entities: int
    conflicts: tuple[str, ...]
    n_words_tested: int
    laws: tuple[WordLaw, ...]
    best_total_holds: int
    best_total_defined: int

    def has_exact(self, min_verified: int) -> bool:
        if min_verified < 1:
            return False
        return any(law.verified >= min_verified for law in self.laws)

    def shortest(self, min_verified: int) -> int | None:
        lengths = [law.length for law in self.laws
                   if law.verified >= min_verified]
        if not lengths:
            return None
        return min(lengths)

    @property
    def best_verified(self) -> int:
        if not self.laws:
            return 0
        return max(law.verified for law in self.laws)


def _unique(entities: list[str] | tuple[str, ...]) -> tuple[str, ...]:
    seen: list[str] = []
    for entity in entities:
        if entity not in seen:
            seen.append(entity)
    return tuple(seen)


def _forward_maps(triples: list[Triple]
                  ) -> tuple[dict[str, dict[str, str]], tuple[str, ...]]:
    """One function per relation.  A conflicted relation is dropped.

    Two different objects for the same subject and relation are a
    conflict.  Repeating the same triple is not.  Inferred triples
    are not observations and are ignored.
    """
    buckets: dict[str, dict[str, str]] = {}
    conflicts: set[str] = set()
    for triple in triples:
        if triple.inferred:
            continue
        column = buckets.setdefault(triple.relation, {})
        previous = column.get(triple.subject)
        if previous is None:
            column[triple.subject] = triple.obj
        elif previous != triple.obj:
            conflicts.add(triple.relation)
    for relation in conflicts:
        buckets.pop(relation, None)
    return buckets, tuple(sorted(conflicts))


def _inverse(mapping: dict[str, str]) -> dict[str, str] | None:
    inverse: dict[str, str] = {}
    for source, image in mapping.items():
        if image in inverse and inverse[image] != source:
            return None
        inverse[image] = source
    return inverse


def _reduced_words(generators: list[Generator], max_length: int) -> list[Word]:
    """Every reduced word of length 1..max_length, in generator order.

    Reduction cancels only an adjacent generator and its own inverse
    symbol.  It does not know that some map happens to be an involution;
    that identity is what the scan is looking for.
    """
    if max_length < 1 or not generators:
        return []
    words: list[Word] = []

    def extend(prefix: Word) -> None:
        if len(prefix) >= max_length:
            return
        previous = prefix[-1] if prefix else None
        for generator in generators:
            if previous is not None and generator[1] == previous[1] \
                    and generator[0] == -previous[0]:
                continue
            nxt = prefix + (generator,)
            words.append(nxt)
            extend(nxt)

    extend(())
    return words


def _definitional_words(generators: list[Generator]) -> list[Word]:
    """Adjacent cancellation pairs.  True of every partial inverse."""
    words: list[Word] = []
    for sign, name in generators:
        words.append(((sign, name), (-sign, name)))
    return words


def _apply(forward: dict[str, dict[str, str]],
           inverse: dict[str, dict[str, str]],
           word: Word, entity: str) -> str | None:
    current = entity
    for sign, name in word:
        table = forward[name] if sign == 1 else inverse[name]
        if current not in table:
            return None
        current = table[current]
    return current


def observation_coverage(triples: list[Triple],
                        entities: list[str] | tuple[str, ...],
                        known_relations: list[str] | tuple[str, ...] | None = None
                        ) -> ObservationCoverage:
    """Count defined and missing subjects for each relation.

    ``known_relations`` is the caller's vocabulary.  A name in that
    vocabulary with no observed pair is unobserved.  When it is
    omitted, only relations that appear in ``triples`` are reported,
    because an unobserved name cannot be invented from the pairs.
    """
    entity_list = _unique(entities)
    forward, conflicts = _forward_maps(list(triples))
    rows = []
    for name in sorted(forward):
        defined = sum(1 for entity in entity_list if entity in forward[name])
        rows.append(RelationCoverage(
            name, defined, len(entity_list) - defined))
    if known_relations is None:
        known = tuple(sorted(forward))
    else:
        known = tuple(dict.fromkeys(known_relations))
    present = set(forward) | set(conflicts)
    unobserved = tuple(name for name in known if name not in present)
    return ObservationCoverage(
        n_entities=len(entity_list),
        conflicts=conflicts,
        relations=tuple(rows),
        unobserved=unobserved,
    )


def residual_scan(triples: list[Triple], entities: list[str] | tuple[str, ...],
                  *, max_length: int = 3,
                  count_definitional: bool = False) -> ResidualScan:
    """Exact identity words in the observed maps.

    ``best_total_holds`` is the largest number of entities fixed by
    any tested word that is defined on every entity.  It is recorded
    so a single disagreeing entity is visible.  It is not itself a
    law: a law in ``laws`` has zero failures on its defined set.
    """
    if isinstance(max_length, bool) or not isinstance(max_length, int):
        raise TypeError("max_length must be an integer")
    if max_length < 1:
        raise ValueError("max_length must be at least 1")
    entity_list = _unique(entities)
    forward, conflicts = _forward_maps(list(triples))
    inverse: dict[str, dict[str, str]] = {}
    generators: list[Generator] = []
    for name in sorted(forward):
        generators.append((1, name))
        inv = _inverse(forward[name])
        if inv is not None:
            inverse[name] = inv
            generators.append((-1, name))
    words = _reduced_words(generators, max_length)
    definitional = set()
    if count_definitional:
        for word in _definitional_words(generators):
            if word not in definitional:
                words.append(word)
                definitional.add(word)
    laws: list[WordLaw] = []
    best_holds = 0
    best_defined = 0
    n = len(entity_list)
    for word in words:
        holds = failed = undefined = 0
        for entity in entity_list:
            image = _apply(forward, inverse, word, entity)
            if image is None:
                undefined += 1
            elif image == entity:
                holds += 1
            else:
                failed += 1
        if undefined == 0 and holds > best_holds:
            best_holds = holds
            best_defined = holds + failed
        if failed == 0 and holds > 0:
            laws.append(WordLaw(
                length=len(word),
                verified=holds,
                undefined=undefined,
                definitional=word in definitional,
                word=word,
            ))
    laws.sort(key=lambda law: (law.length, -law.verified, law.word))
    return ResidualScan(
        n_entities=n,
        conflicts=conflicts,
        n_words_tested=len(words),
        laws=tuple(laws),
        best_total_holds=best_holds,
        best_total_defined=best_defined,
    )
