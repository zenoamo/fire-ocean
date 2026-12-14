"""Stage 7: web knowledge cycle (simulated web by default).

Koi's spec, implemented as one closed loop:

1. Encounter an unknown term in a text (a candidate term that is not
   yet a concept in the relation graph).
2. Look up its definition / related information from a pluggable
   source (``term -> list of pages``).
3. Extract relations to existing concepts from the fetched text.
4. Add the extracted triples to the RCS-style relation graph, with
   provenance (which source said it, how much support it has).
5. Verify the concept can be used in a *different* context: answer
   relation questions posed by held-out context sentences from the
   graph alone.
6. If verification / consistency checking finds a contradiction or
   misrecognition, correct the knowledge structure and log it.
   Support is *effective* support: sources that look correlated
   (same origin, or near-duplicate text) are clustered and count
   once, so corroboration has to be independent to add weight.
   Conflict resolution is order-independent: a strictly stronger
   effective support wins, and equally supported rivals are both
   marked ``contested`` and withdrawn (the system abstains instead
   of letting arrival order pick a winner).  Two refinements keep
   abstention from destroying real knowledge: claims whose
   validity periods do not overlap coexist (temporal reasoning --
   ``answer(..., at=t)`` picks the claim valid at ``t``; recency
   alone never wins an overlapping conflict), and rival ``is_a``
   claims anchored in disjoint contexts are retained as distinct
   senses of a polysemous term (``answer(..., context=c)`` picks
   the sense for ``c``; without a context the candidates are
   enumerated instead of one being forced).  Source independence
   and claim validity are scored as *separate axes* (see
   ``ClaimAxes``): independence counts distinct roots after
   following citation / republication / dependency edges (a
   republication chain with one root is one independent support,
   however many leaves it has) and clustering correlated roots;
   validity records whether the claim rests on a primary source,
   whether independent verification paths exist, and whether it
   is falsifiable.  Declared validity signals are reported but
   no longer adjudicate: only *executed* signals count -- the
   declared primary material's content is checked to actually
   entail the claim, declared verification paths must pass
   held-out cases against an independent observation set, and
   falsifiable predictions must actually be observed.  The
   predeclared adjudication rule compares executed validity
   tier first, then source track record (reputation from past
   adjudicated outcomes; unknown sources start neutral), then
   independence; ties abstain.  The axes are kept and reported
   separately, never re-compressed into one support number.
   Executed checking moves the indistinguishability boundary --
   fabricated declarations stop working -- but an attacker who
   fabricates the primary content, passes verification with
   true-but-irrelevant cases, and whose predictions the
   observation world itself confirms is still indistinguishable
   (measured in the adversarial experiments).  Real-web sources
   supply neither the metadata nor an observation oracle yet.

Honest scope: the default source is a small built-in *simulated* web
corpus, deterministic and offline, so tests and the demo reproduce
exactly.  Extraction is pattern-based (a handful of Japanese and
English definitional sentence forms); anything outside those
patterns is not extracted, and no language understanding is claimed.
An optional real-web fetcher (Wikipedia API via urllib) is included
but is never required and fails gracefully offline.  This is not
real web-browsing intelligence.
"""

from __future__ import annotations

import json
import re
import urllib.parse
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Callable, Iterable, Sequence

from .graph import RelationGraph, Triple

# Relations treated as single-valued for contradiction detection:
# a subject with two different objects for one of these is a
# contradiction (unless one object is an ancestor of the other).
FUNCTIONAL_RELATIONS = frozenset({"is_a"})

# ---------------------------------------------------------------------------
# Pages and sources
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Page:
    """One fetched page/snippet: where it came from and what it says.

    ``valid_from`` / ``valid_to`` optionally bound the period the
    page's claims are about (numeric time, e.g. a year; ``None``
    means unbounded on that side).  ``context`` optionally names
    the domain/sense the page speaks in.  Both are metadata the
    source supplies; the cycle does not infer dates or senses
    from prose (a stated limit).

    Two-axis evidence metadata (also supplied, never inferred):
    ``cites`` lists sources this page cites / republishes and
    ``depends_on`` other explicit source dependencies -- both are
    edges the independence axis follows back to roots.
    ``primary_source`` identifies the primary material the claim
    rests on (``""`` = none declared; a primary page names
    itself).  ``verification`` lists independent verification
    path identifiers (replications, datasets, observations by
    another route).  ``falsifiable`` says the claim states a
    testable prediction / falsification condition.  These three
    are *declarations*: reported on the validity axis, but they
    do not adjudicate by themselves.

    Executable artifacts (checked, not trusted):
    ``primary_text`` is the fetched content of the declared
    primary material; it counts only if extraction from it
    actually entails the claim (a primary corpus registered on
    the cycle is checked the same way).  ``verification_cases``
    are held-out (subject, relation, object) cases a declared
    verification path must reproduce against the cycle's
    independent observation set.  ``predictions`` are
    (subject, relation, object) consequences of the claim that
    must actually be observed.  Real-web sources supply none of
    this yet, and there is no real-web observation oracle
    (stated limits).
    """

    source: str
    text: str
    valid_from: float | None = None
    valid_to: float | None = None
    context: str = ""
    cites: tuple[str, ...] = ()
    depends_on: tuple[str, ...] = ()
    primary_source: str = ""
    verification: tuple[str, ...] = ()
    falsifiable: bool = False
    primary_text: str = ""
    verification_cases: tuple[tuple[str, str, str], ...] = ()
    predictions: tuple[tuple[str, str, str], ...] = ()

    def __post_init__(self) -> None:
        if (self.valid_from is not None and self.valid_to is not None
                and self.valid_from > self.valid_to):
            raise ValueError("valid_from must not exceed valid_to")


# A source maps a term to pages about it.  Plain strings are accepted
# and wrapped as pages with source "source".
Source = Callable[[str], Iterable[Page | str]]


# Built-in simulated web.  Deterministic and offline.  It deliberately
# contains misleading pages (a wrong ``is_a`` for ゼロ知識証明 and for
# 構造蒸留, each supported by only one page) so that the correction
# step is exercised: the correct definitions have multi-page support.
SIMULATED_WEB: dict[str, tuple[Page, ...]] = {
    "リザバーコンピューティング": (
        Page("sim://encyclopedia/reservoir-computing",
             "リザバーコンピューティングはニューラルネットワークの一種である。"
             "リザバーコンピューティングは時系列予測に使われる。"),
        Page("sim://blog/reservoir-intro",
             "リザバーコンピューティングはニューラルネットワークの一種である。"
             "リザバーコンピューティングはカオスと関係する。"),
    ),
    "ゼロ知識証明": (
        Page("sim://encyclopedia/zero-knowledge-proof",
             "ゼロ知識証明は暗号技術の一種である。"
             "ゼロ知識証明は認証に使われる。"),
        Page("sim://paper/zk-overview",
             "ゼロ知識証明は暗号技術の一種である。"
             "ゼロ知識証明は数学と関係する。"),
        # Misleading page: wrong category, single-page support.
        Page("sim://spam/zk-ml",
             "ゼロ知識証明は機械学習の一種である。"),
    ),
    "構造蒸留": (
        Page("sim://encyclopedia/structural-distillation",
             "構造蒸留は知識抽出手法の一種である。"
             "構造蒸留は幻覚検出に使われる。"),
        Page("sim://blog/structural-distillation",
             "構造蒸留は知識抽出手法の一種である。"
             "構造蒸留は大規模言語モデルと関係する。"),
        # Misleading page: a pun-based misrecognition (蒸留 = distillation
        # of spirits), single-page support.
        Page("sim://spam/distillation-spirits",
             "構造蒸留は蒸留酒の一種である。"),
    ),
    "transformer": (
        Page("sim://encyclopedia/transformer",
             "A transformer is a kind of neural network. "
             "A transformer is used for translation. "
             "A transformer is related to attention."),
        Page("sim://blog/transformer-intro",
             "A transformer is a kind of neural network."),
    ),
}


def simulated_web_source(term: str) -> list[Page]:
    """Default source: the built-in simulated web corpus."""
    return list(SIMULATED_WEB.get(term, ()))


def wikipedia_source(term: str, lang: str = "ja",
                     timeout: float = 10.0) -> list[Page]:
    """Compatibility entry point using the hardened Wikipedia adapter.

    Direct imports from this module receive the same language
    validation, SSRF checks, response-size limits, and JSON guards
    as the package-level source.
    """
    # Lazy import avoids the sources <-> web_cycle Page dependency
    # during module initialization.
    from .sources import wikipedia_source as safe_wikipedia_source
    return safe_wikipedia_source(term, lang=lang, timeout=timeout)


# ---------------------------------------------------------------------------
# Pattern extraction
# ---------------------------------------------------------------------------

# (pattern, relation).  Subject/object are captured groups 1 and 2.
_PATTERNS: tuple[tuple[re.Pattern, str], ...] = (
    (re.compile(r"^(.+?)は(.+?)の一種である$"), "is_a"),
    (re.compile(r"^(.+?)は(.+?)に使われる$"), "used_for"),
    (re.compile(r"^(.+?)は(.+?)と関係する$"), "related_to"),
    (re.compile(r"^(?:a |an |the )?(.+?) is a (?:kind|type) of (.+)$",
                re.IGNORECASE), "is_a"),
    (re.compile(r"^(?:a |an |the )?(.+?) is used for (.+)$",
                re.IGNORECASE), "used_for"),
    (re.compile(r"^(?:a |an |the )?(.+?) is related to (.+)$",
                re.IGNORECASE), "related_to"),
)

_SENTENCE_SPLIT = re.compile(r"[。．.!！?？\n]+")


def extract_triples(text: str) -> list[Triple]:
    """Extract (subject, relation, object) triples by sentence patterns.

    Only the definitional forms above are recognized; everything else
    is silently not extracted (a stated limit, not a parse failure
    the caller needs to handle).
    """
    triples: list[Triple] = []
    for sentence in _SENTENCE_SPLIT.split(text):
        sentence = sentence.strip().strip("「」\"' ")
        if not sentence:
            continue
        for pattern, relation in _PATTERNS:
            match = pattern.match(sentence)
            if match:
                subject = match.group(1).strip()
                obj = match.group(2).strip()
                if subject and obj and subject != obj:
                    triples.append(Triple(subject, relation, obj))
                break
    return triples


# Candidate unknown-term shapes in an encountered text: quoted terms,
# katakana runs, kanji compounds, and English words.  This is a crude
# heuristic prior, stated as such.
_CANDIDATE_PATTERNS = (
    re.compile(r"「([^」]{2,})」"),
    re.compile(r"[ァ-ヶー]{3,}"),
    re.compile(r"[一-龥]{2,}"),
    re.compile(r"[A-Za-z][A-Za-z-]{2,}"),
)
_STOPWORDS = frozenset({
    "について", "調べたい", "the", "and", "for", "with", "what",
})


# ---------------------------------------------------------------------------
# Source independence: correlated sources count once
# ---------------------------------------------------------------------------
#
# Two pages corroborating the same triple are treated as one piece
# of evidence when they look correlated by either signal:
#
# - same origin: same registrable host (``a.example.com`` and
#   ``b.example.com`` share ``example.com``), same directory for
#   local-file sources, or the same bare source label; or
# - near-duplicate text: character 4-gram Jaccard similarity at or
#   above ``NEAR_DUPLICATE_THRESHOLD`` (syndicated / copy-pasted /
#   lightly edited copies of one text, wherever they are hosted).
#
# Deliberately *not* used: words in the URL or text that label a
# page as trustworthy or as poison.  Claimed confidence and
# authoritative tone carry no weight.  The limits are equally
# plain: independently hosted, genuinely paraphrased misinformation
# is not detected as correlated, and same-origin pages that really
# are independent reporting are discounted anyway.

NEAR_DUPLICATE_THRESHOLD = 0.75


def _origin(source: str) -> str:
    """Coarse publisher key, parsed from the URL authority safely."""
    parsed = urllib.parse.urlparse(source)
    if parsed.netloc:
        # Use the parser's hostname field rather than slicing netloc:
        # userinfo, IPv6 literals, and ports have distinct syntax.
        try:
            host = parsed.hostname
            if not host:
                return source
            host = host.rstrip(".").encode("idna").decode("ascii").lower()
        except (UnicodeError, ValueError):
            return source
        labels = [label for label in host.split(".") if label]
        # Registrable-domain approximation: last two labels.  This
        # mis-groups public suffixes such as co.jp (stated limit).
        domain = ".".join(labels[-2:]) if len(labels) > 2 else host
        if ":" in domain:  # keep IPv6 literals unambiguous
            domain = f"[{domain}]"
        scheme = parsed.scheme.lower()
        return f"{scheme}://{domain}" if scheme else domain
    if "/" in source:  # local path: the containing directory
        return source.rsplit("/", 1)[0] or "/"
    return source


def _shingles(text: str) -> frozenset[str]:
    normalized = re.sub(r"[^\w]", "", text.lower(), flags=re.UNICODE)
    if len(normalized) < 4:
        return frozenset({normalized}) if normalized else frozenset()
    return frozenset(normalized[i:i + 4]
                     for i in range(len(normalized) - 3))


def text_similarity(text_a: str, text_b: str) -> float:
    """Character 4-gram Jaccard similarity of two texts (0..1)."""
    shingles_a, shingles_b = _shingles(text_a), _shingles(text_b)
    if not shingles_a or not shingles_b:
        return 0.0
    return (len(shingles_a & shingles_b)
            / len(shingles_a | shingles_b))


def _near_duplicate(text_a: str, text_b: str,
                    threshold: float = NEAR_DUPLICATE_THRESHOLD) -> bool:
    return text_similarity(text_a, text_b) >= threshold


def cluster_sources(
        evidence: Sequence[tuple[str, str]],
        threshold: float = NEAR_DUPLICATE_THRESHOLD
        ) -> tuple[tuple[str, ...], ...]:
    """Group (source, text) evidence into correlated-source clusters.

    Deterministic and input-order independent: clusters and their
    members are returned sorted.  Each cluster is one unit of
    effective support, however many pages it contains.  The
    similarity ``threshold`` is a parameter so experiments can
    measure what lowering it would cost (see the collusion
    resistance experiment); production adjudication always uses
    ``NEAR_DUPLICATE_THRESHOLD``.
    """
    items = sorted(set(evidence))
    parent = list(range(len(items)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, (source_a, text_a) in enumerate(items):
        for j in range(i + 1, len(items)):
            source_b, text_b = items[j]
            if (_origin(source_a) == _origin(source_b)
                    or _near_duplicate(text_a, text_b, threshold)):
                parent[find(j)] = find(i)
    groups: dict[int, list[str]] = defaultdict(list)
    for i, (source, _text) in enumerate(items):
        groups[find(i)].append(source)
    return tuple(sorted(tuple(sorted(members))
                          for members in groups.values()))


# ---------------------------------------------------------------------------
# Two axes: source independence vs claim validity
# ---------------------------------------------------------------------------
#
# The axes are deliberately not merged into one support number.
#
# Axis A, independence: evidence pages are joined by their
# citation / republication / dependency edges and by a shared
# declared primary source, then correlated components (same
# origin or near-duplicate text, as in ``cluster_sources``) are
# merged.  The component count is the independence score: a
# republication chain with one root scores 1 however many leaves
# it has, and three pages resting on the same primary source
# score 1 even if none cites another.
#
# Axis B, validity: three signal kinds, recorded separately --
# a declared primary source, at least one independent
# verification path, and falsifiability.  The declared validity
# *tier* is how many kinds are asserted (0..3); the components
# stay visible alongside it.  Declarations alone no longer
# adjudicate (an attacker fabricates them for free): each kind
# also has an *executed* form, checked by the cycle --
# primary material whose content actually entails the claim,
# verification cases reproduced against an independent
# observation set, predictions actually observed.  The
# executed tier counts only kinds that passed execution.
#
# Predeclared adjudication rule (conflict resolution): compare
# executed validity tier first, then source track record
# (mean reputation of the evidence sources; unknown = neutral
# 0.5), then independence; exact ties abstain as contested.
# Human-taught / pre-existing claims outrank both axes.
# Rationale: executed checks should beat assertions, a source
# with a verified history should beat an unknown one at equal
# executed validity, and independent agreement should break
# remaining ties.  The honest costs: reputation farming (earn
# trust, then betray it) and honest newcomers starting below
# established sources are both real, and an observation world
# that itself confirms the poison makes executed checks pass
# for the wrong claim -- the adversarial experiments measure
# where that boundary sits now.


@dataclass(frozen=True)
class ClaimEvidence:
    """One page's evidence for a claim, with two-axis metadata."""

    source: str
    text: str = ""
    cites: tuple[str, ...] = ()
    depends_on: tuple[str, ...] = ()
    primary_source: str = ""
    verification: tuple[str, ...] = ()
    falsifiable: bool = False
    primary_text: str = ""
    verification_cases: tuple[tuple[str, str, str], ...] = ()
    predictions: tuple[tuple[str, str, str], ...] = ()


@dataclass(frozen=True)
class ClaimAxes:
    """Independence and validity of one claim, kept separate.

    ``primary_sources`` / ``verification_paths`` / ``falsifiable``
    are the *declared* signals; the ``executed_*`` fields are the
    ones that passed execution (content entailment, held-out
    verification, observed predictions).  ``reputation`` is the
    mean track-record score of the evidence sources (0..1,
    unknown sources neutral at 0.5).
    """

    independence: float
    roots: tuple[str, ...]
    primary_sources: tuple[str, ...]
    verification_paths: tuple[str, ...]
    falsifiable: bool
    executed_primary_sources: tuple[str, ...] = ()
    executed_verification_paths: tuple[str, ...] = ()
    executed_falsifiable: bool = False
    reputation: float = 0.5

    @property
    def has_primary(self) -> bool:
        return bool(self.primary_sources)

    @property
    def validity_tier(self) -> int:
        """Declared validity signal kinds present (0..3).

        Reported for visibility; declarations do not adjudicate.
        """
        return (int(self.has_primary)
                + int(bool(self.verification_paths))
                + int(self.falsifiable))

    @property
    def declared_validity_tier(self) -> int:
        return self.validity_tier

    @property
    def executed_validity_tier(self) -> int:
        """Validity signal kinds that passed execution (0..3)."""
        return (int(bool(self.executed_primary_sources))
                + int(bool(self.executed_verification_paths))
                + int(self.executed_falsifiable))

    @property
    def adjudication_key(self) -> tuple[int, float, float]:
        """Predeclared comparison: executed validity tier, then
        source track record, then independence."""
        return (self.executed_validity_tier, self.reputation,
                self.independence)


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------


@dataclass
class Provenance:
    """Where a web-learned triple came from and how much support it has."""

    triple: Triple
    sources: list[str] = field(default_factory=list)
    # (source, page text) per distinct source: the raw evidence the
    # independence clustering runs on.  Human teaching records an
    # empty text.
    evidence: list[tuple[str, str]] = field(default_factory=list)
    # Who found/taught this: "agent", "human", or both (Browser).
    contributors: list[str] = field(default_factory=list)
    status: str = "active"  # active | removed | contested
    # Validity periods asserted by the evidence pages, one entry
    # per distinct source: (valid_from, valid_to), None = unbounded.
    validity: list[tuple[float | None, float | None]] = field(
        default_factory=list)
    # Sense contexts this claim is anchored in: explicit page
    # context metadata plus related_to objects co-mentioned on the
    # evidence pages.  Empty means unanchored/general.
    contexts: list[str] = field(default_factory=list)
    # Two-axis evidence metadata, one entry per distinct source,
    # aligned with ``sources`` / ``evidence``.
    evidence_meta: list[ClaimEvidence] = field(default_factory=list)

    @property
    def context_set(self) -> frozenset[str]:
        return frozenset(self.contexts)

    def valid_at(self, at: float) -> bool:
        """True if any evidence period covers time ``at``.

        No recorded period (e.g. human teaching without dates)
        counts as valid at all times.
        """
        if not self.validity:
            return True
        return any((start is None or start <= at)
                   and (end is None or at <= end)
                   for start, end in self.validity)

    def validity_overlaps(self, other: "Provenance") -> bool:
        """True if the two claims' validity periods intersect.

        A claim with no recorded period is unbounded and overlaps
        everything, so undated claims keep the old behavior.
        """
        mine = self.validity or [(None, None)]
        theirs = other.validity or [(None, None)]
        for start_a, end_a in mine:
            for start_b, end_b in theirs:
                low = max(start_a if start_a is not None else float("-inf"),
                          start_b if start_b is not None else float("-inf"))
                high = min(end_a if end_a is not None else float("inf"),
                           end_b if end_b is not None else float("inf"))
                if low <= high:
                    return True
        return False

    @property
    def support(self) -> int:
        """Raw distinct-source count (before independence discount)."""
        return len(self.sources)

    @property
    def source_clusters(self) -> tuple[tuple[str, ...], ...]:
        """Correlated-source clusters among this triple's evidence."""
        evidence = self.evidence or [(s, "") for s in self.sources]
        return cluster_sources(evidence)

    @property
    def axes(self) -> ClaimAxes:
        """Independence and validity scores, kept as separate axes.

        Independence joins evidence by citation / republication /
        dependency edges and shared primary sources, then merges
        components whose pages look correlated (same origin or
        near-duplicate text).  Deterministic and input-order
        independent: components and roots are derived from sorted
        node sets only.
        """
        metas = list(self.evidence_meta) or [
            ClaimEvidence(source, text)
            for source, text in
            (self.evidence or [(s, "") for s in self.sources])]
        nodes = sorted(
            {m.source for m in metas}
            | {dep for m in metas for dep in m.cites + m.depends_on}
            | {m.primary_source for m in metas if m.primary_source})
        parent = {node: node for node in nodes}

        def find(node: str) -> str:
            while parent[node] != node:
                parent[node] = parent[parent[node]]
                node = parent[node]
            return node

        def union(a: str, b: str) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)

        for meta in metas:
            for dep in meta.cites + meta.depends_on:
                union(meta.source, dep)
            if meta.primary_source:
                union(meta.source, meta.primary_source)
        # Merge components whose evidence pages look correlated,
        # exactly as cluster_sources does within one claim.
        ordered = sorted(metas, key=lambda m: (m.source, m.text))
        for i, meta_a in enumerate(ordered):
            for meta_b in ordered[i + 1:]:
                if (_origin(meta_a.source) == _origin(meta_b.source)
                        or _near_duplicate(meta_a.text, meta_b.text)):
                    union(meta_a.source, meta_b.source)
        components: dict[str, list[str]] = defaultdict(list)
        for node in nodes:
            components[find(node)].append(node)
        # Roots: terminal nodes (cited/depended-on/primary, with no
        # outgoing dependency of their own); a component with no
        # terminal (dependency cycle) reports its smallest node.
        has_outgoing = {m.source for m in metas
                        if m.cites or m.depends_on
                        or (m.primary_source
                            and m.primary_source != m.source)}
        roots = []
        for members in components.values():
            terminals = sorted(n for n in members
                               if n not in has_outgoing)
            roots.extend(terminals or [min(members)])
        return ClaimAxes(
            independence=float(len(components)),
            roots=tuple(sorted(roots)),
            primary_sources=tuple(sorted(
                {m.primary_source for m in metas if m.primary_source})),
            verification_paths=tuple(sorted(
                {path for m in metas for path in m.verification})),
            falsifiable=any(m.falsifiable for m in metas))

    @property
    def effective_support(self) -> float:
        """Independence axis (axis A), kept under its old name.

        One per root component after following citation /
        dependency edges and clustering correlated sources.  This
        is *not* the whole adjudication score: validity (axis B)
        is compared first, see ``ClaimAxes.adjudication_key``.
        """
        return self.axes.independence

    @property
    def confidence(self) -> float:
        # Each independent cluster is weak evidence; support saturates.
        effective = self.effective_support
        return 1.0 - 0.2 ** effective if effective else 0.0


@dataclass(frozen=True)
class CycleEvent:
    step: str
    detail: str


@dataclass
class LearnReport:
    term: str
    pages_fetched: int = 0
    triples_added: list[Triple] = field(default_factory=list)
    attached_to: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class VerificationCheck:
    subject: str
    relation: str
    expected: tuple[str, ...]
    predicted: tuple[str, ...]
    correct: bool


@dataclass
class VerificationReport:
    checks: list[VerificationCheck] = field(default_factory=list)

    @property
    def accuracy(self) -> float:
        if not self.checks:
            return 0.0
        return sum(c.correct for c in self.checks) / len(self.checks)


@dataclass(frozen=True)
class Correction:
    removed: Triple
    # The rival triple.  For outcome="removed" it stays in the
    # graph; for outcome="contested" it is withdrawn too (abstain).
    kept: Triple
    reason: str
    outcome: str = "removed"  # removed | contested


@dataclass
class CycleReport:
    unknown_terms: list[str] = field(default_factory=list)
    learned: list[LearnReport] = field(default_factory=list)
    verification_before: VerificationReport = field(
        default_factory=VerificationReport)
    corrections: list[Correction] = field(default_factory=list)
    verification_after: VerificationReport = field(
        default_factory=VerificationReport)

    @property
    def triples_added(self) -> int:
        return sum(len(r.triples_added) for r in self.learned)


# ---------------------------------------------------------------------------
# The cycle
# ---------------------------------------------------------------------------


class KnowledgeCycle:
    """Unknown term -> lookup -> extract -> graph -> verify -> correct."""

    def __init__(self, graph: RelationGraph | None = None,
                 source: Source = simulated_web_source,
                 primary_corpus: dict[str, str] | None = None,
                 observations: Iterable[Triple | tuple[str, str, str]]
                 | None = None,
                 source_track_record: dict[str, tuple[int, int]]
                 | None = None,
                 trust_source_metadata: bool | None = None) -> None:
        self.graph = graph if graph is not None else RelationGraph()
        self.source = source
        # Custom source adapters are untrusted by default.  A trusted
        # local fixture/adapter can opt in explicitly; the default
        # strips source-asserted dates, senses, and verification data.
        if trust_source_metadata is None:
            trust_source_metadata = getattr(
                source, "trust_source_metadata", False)
        self.trust_source_metadata = bool(trust_source_metadata)
        self.provenance: dict[tuple[str, str, str], Provenance] = {}
        self.audit_log: list[CycleEvent] = []
        # Triples a human marked wrong: never re-learned from the web.
        self.blocked: set[tuple[str, str, str]] = set()
        # Executed-validity environment.  ``primary_corpus`` maps a
        # declared primary-source id to its fetched content;
        # ``observations`` is the independent observation set
        # verification cases and predictions are executed against
        # (a fixture world in experiments; no real-web oracle
        # exists yet).  ``source_track_record`` maps a source to
        # (correct, wrong) counts from past adjudicated outcomes.
        self.primary_corpus = dict(primary_corpus or {})
        self.observations: set[tuple[str, str, str]] = {
            (o.subject, o.relation, o.obj) if isinstance(o, Triple)
            else tuple(o) for o in (observations or ())}
        self.source_track_record: dict[str, list[int]] = {
            src: [int(c), int(w)]
            for src, (c, w) in (source_track_record or {}).items()}

    # -- source track record ---------------------------------------------
    def record_source_outcome(self, source: str, correct: bool) -> None:
        """Record one adjudicated outcome for a source's reputation."""
        record = self.source_track_record.setdefault(source, [0, 0])
        record[0 if correct else 1] += 1
        self._log("reputation",
                  f"{source}: outcome {'correct' if correct else 'wrong'} "
                  f"(record {record[0]} correct / {record[1]} wrong, "
                  f"reputation {self.source_reputation(source):.3f})")

    def source_reputation(self, source: str) -> float:
        """Laplace-smoothed accuracy; unknown sources are neutral."""
        correct, wrong = self.source_track_record.get(source, (0, 0))
        return (correct + 1) / (correct + wrong + 2)

    def _log(self, step: str, detail: str) -> None:
        self.audit_log.append(CycleEvent(step, detail))

    # -- 1. encounter ---------------------------------------------------
    def detect_unknown_terms(self, text: str) -> list[str]:
        """Candidate terms in ``text`` that are not graph concepts yet."""
        known = self.graph.entities
        found: list[str] = []
        for pattern in _CANDIDATE_PATTERNS:
            for match in pattern.finditer(text):
                term = (match.group(1) if match.groups()
                        else match.group(0)).strip()
                if (len(term) < 2 or term in known
                        or term in _STOPWORDS or term in found):
                    continue
                # Skip fragments of a known concept or of a longer
                # candidate already found (e.g. 知識証明 inside
                # the quoted ゼロ知識証明).
                if any(term in concept for concept in known):
                    continue
                if any(term in other for other in found):
                    continue
                found.append(term)
        self._log("encounter",
                  f"unknown terms in text: {found or 'none'}")
        return found

    # -- 2-4. look up, extract, add -------------------------------------
    def learn_term(self, term: str, found_by: str = "agent") -> LearnReport:
        # A human discovering a page is not the same as a human
        # teaching/confirming its claim.  Source-ingestion labels
        # must never inherit the trusted human adjudication priority.
        if found_by == "human":
            found_by = "human-found"
        report = LearnReport(term=term)
        try:
            pages = [p if isinstance(p, Page) else Page("source", p)
                     for p in self.source(term)]
            if not self.trust_source_metadata:
                # Strip source-asserted provenance metadata and sanitize
                # untrusted text before extraction or graph ingestion.
                from .sources import canonical_page
                pages = [canonical_page(page) for page in pages]
        except Exception as exc:  # a broken source must not break the cycle
            self._log("lookup", f"{term}: source failed ({exc!r})")
            return report
        report.pages_fetched = len(pages)
        self._log("lookup", f"{term}: fetched {len(pages)} page(s)")
        known_before = self.graph.entities
        for page in pages:
            page_triples = extract_triples(page.text)
            # Sense anchor for this page's claims about the term:
            # explicit context metadata, plus related concepts the
            # page co-mentions (related_to objects).  Attributes
            # like used_for do not anchor a sense.
            page_contexts = {page.context} if page.context else set()
            page_contexts |= {t.obj for t in page_triples
                              if t.subject == term
                              and t.relation == "related_to"}
            for triple in page_triples:
                if triple.subject != term:
                    continue  # only learn about the queried term
                key = (triple.subject, triple.relation, triple.obj)
                if key in self.blocked:
                    self._log("extract+add",
                              f"skipped human-rejected triple {key}")
                    continue
                prov = self.provenance.get(key)
                if prov is None:
                    prov = Provenance(triple)
                    self.provenance[key] = prov
                    report.triples_added.append(triple)
                    if triple.obj in known_before:
                        report.attached_to.append(triple.obj)
                    self._log(
                        "extract+add",
                        f"{triple.subject} -[{triple.relation}]-> "
                        f"{triple.obj} (from {page.source})"
                        + (" [attaches to existing concept]"
                           if triple.obj in known_before else ""))
                if page.source not in prov.sources:
                    prov.sources.append(page.source)
                    prov.evidence.append((page.source, page.text))
                    prov.evidence_meta.append(ClaimEvidence(
                        page.source, page.text, cites=page.cites,
                        depends_on=page.depends_on,
                        primary_source=page.primary_source,
                        verification=page.verification,
                        falsifiable=page.falsifiable,
                        primary_text=page.primary_text,
                        verification_cases=page.verification_cases,
                        predictions=page.predictions))
                    prov.validity.append(
                        (page.valid_from, page.valid_to))
                    for context in sorted(page_contexts):
                        if context not in prov.contexts:
                            prov.contexts.append(context)
                if found_by not in prov.contributors:
                    prov.contributors.append(found_by)
                # Refresh the graph copy with support-based confidence.
                self.graph.remove(*key)
                self.graph.add(Triple(
                    triple.subject, triple.relation, triple.obj,
                    confidence=prov.confidence))
        if not report.triples_added:
            self._log("extract+add", f"{term}: nothing extracted")
        return report

    # -- human teaching / correction (Fire Ocean Browser) ----------------
    def teach(self, subject: str, relation: str, obj: str,
              who: str = "human",
              valid_from: float | None = None,
              valid_to: float | None = None,
              context: str = "") -> Triple:
        """A human (or the agent) directly teaches a triple.

        Recorded with high-confidence provenance: in contradiction
        correction it outranks web-found triples.  Optional
        validity period / sense context work as on ``Page``.
        """
        triple = Triple(subject, relation, obj)
        key = (subject, relation, obj)
        self.blocked.discard(key)
        prov = self.provenance.get(key)
        if prov is None:
            prov = Provenance(triple)
            self.provenance[key] = prov
        if who not in prov.sources:
            prov.sources.append(who)
            prov.evidence.append((who, ""))
            prov.evidence_meta.append(ClaimEvidence(who, ""))
            prov.validity.append((valid_from, valid_to))
        if context and context not in prov.contexts:
            prov.contexts.append(context)
        if who not in prov.contributors:
            prov.contributors.append(who)
        prov.status = "active"
        self.graph.remove(*key)
        self.graph.add(Triple(subject, relation, obj,
                              confidence=prov.confidence))
        self._log("teach", f"{who} taught {subject} -[{relation}]-> {obj}")
        return triple

    def confirm(self, subject: str, relation: str, obj: str,
                who: str = "human") -> Triple:
        """Confirm a definition: same high-confidence provenance as teach."""
        return self.teach(subject, relation, obj, who=who)

    def mark_wrong(self, subject: str, relation: str, obj: str,
                   who: str = "human") -> bool:
        """Mark a triple wrong: remove it and block re-learning it."""
        key = (subject, relation, obj)
        self.blocked.add(key)
        removed = self.graph.remove(*key)
        prov = self.provenance.get(key)
        if prov is not None:
            prov.status = "removed"
            if who not in prov.contributors:
                prov.contributors.append(who)
        self._log("correct",
                  f"{who} marked wrong: {subject} -[{relation}]-> {obj}")
        return removed

    # -- 5. verify in another context -----------------------------------
    def verify(self, contexts: Sequence[str]) -> VerificationReport:
        """Answer relation questions posed by held-out context sentences.

        Each context sentence states a fact in a (possibly new)
        wording; the graph must reproduce exactly the expected object
        set for that (subject, relation).  Extra wrong objects count
        as incorrect -- that is what makes misrecognition visible.
        """
        expected: dict[tuple[str, str], set[str]] = defaultdict(set)
        for context in contexts:
            for triple in extract_triples(context):
                expected[(triple.subject, triple.relation)].add(triple.obj)
        report = VerificationReport()
        for (subject, relation), objects in sorted(expected.items()):
            predicted = tuple(sorted(self.graph.objects(subject, relation)))
            check = VerificationCheck(
                subject, relation, tuple(sorted(objects)), predicted,
                correct=set(predicted) == objects)
            report.checks.append(check)
            self._log("verify",
                      f"{subject} -[{relation}]-> predicted {predicted} "
                      f"expected {check.expected} "
                      f"{'OK' if check.correct else 'MISMATCH'}")
        self._log("verify",
                  f"verification accuracy {report.accuracy:.3f} "
                  f"({sum(c.correct for c in report.checks)}/"
                  f"{len(report.checks)})")
        return report

    def answer(self, subject: str, relation: str,
               at: float | None = None,
               context: str | None = None) -> tuple[str, ...]:
        """Believed objects, sorted; empty means abstain.

        Contested triples are withdrawn from the graph, so an
        unresolved equal-support conflict answers ``()`` rather
        than whichever claim arrived first.  ``at`` restricts to
        claims whose validity period covers that time (undated
        claims count as always valid), so past and current answers
        can differ.  ``context`` restricts to claims anchored in
        that sense context (unanchored/general claims, e.g.
        human-taught, apply in every context); without a context,
        multiple retained senses are enumerated, not forced into
        a single answer.
        """
        objects = []
        for obj in sorted(set(self.graph.objects(subject, relation))):
            prov = self.provenance.get((subject, relation, obj))
            if at is not None and prov is not None \
                    and not prov.valid_at(at):
                continue
            if context is not None and prov is not None \
                    and prov.contexts \
                    and context not in prov.context_set:
                continue
            objects.append(obj)
        return tuple(objects)

    def sense_candidates(
            self, subject: str, relation: str = "is_a"
            ) -> tuple[tuple[str, tuple[str, ...],
                             tuple[tuple[float | None,
                                         float | None], ...], str],
                       ...]:
        """Retained sense candidates with contexts and validity.

        One entry per provenance-tracked claim (including withdrawn
        ones, with their status), sorted by object: the relation
        model keeps multiple senses instead of one ``is_a``.
        """
        entries = []
        for (subj, rel, obj), prov in sorted(self.provenance.items()):
            if subj == subject and rel == relation:
                entries.append((obj, tuple(sorted(prov.contexts)),
                                tuple(prov.validity), prov.status))
        return tuple(entries)

    def _executed_axes(self, prov: Provenance) -> ClaimAxes:
        """Declared axes plus executed validity and reputation.

        Execution, per evidence page:
        - primary: the declared primary material's content
          (page-supplied ``primary_text`` or the registered
          primary corpus) must extract to a triple set containing
          the claim -- a missing or non-entailing primary source
          does not count;
        - verification: a declared path counts only if its
          held-out cases are all in the independent observation
          set and at least one case is about the claim's subject
          in a different relation (an independent context, not a
          restatement of the claim);
        - falsifiability: counts only if the claim's predictions
          are non-empty and every one is observed.
        Reputation is the mean track-record score of the distinct
        evidence sources.
        """
        base = prov.axes
        claim = (prov.triple.subject, prov.triple.relation,
                 prov.triple.obj)
        executed_primary: set[str] = set()
        executed_verification: set[str] = set()
        executed_falsifiable = False
        for meta in prov.evidence_meta:
            if meta.primary_source:
                content = (meta.primary_text
                           or self.primary_corpus.get(
                               meta.primary_source, ""))
                if content and claim in {
                        (t.subject, t.relation, t.obj)
                        for t in extract_triples(content)}:
                    executed_primary.add(meta.primary_source)
            if meta.verification and meta.verification_cases:
                cases = [tuple(c) for c in meta.verification_cases]
                if (all(c in self.observations for c in cases)
                        and any(c[0] == claim[0] and c != claim
                                for c in cases)):
                    executed_verification.update(meta.verification)
            if meta.predictions and all(
                    tuple(p) in self.observations
                    for p in meta.predictions):
                executed_falsifiable = True
        sources = sorted({m.source for m in prov.evidence_meta}
                         or set(prov.sources))
        reputation = (sum(self.source_reputation(s) for s in sources)
                      / len(sources)) if sources else 0.5
        return ClaimAxes(
            independence=base.independence, roots=base.roots,
            primary_sources=base.primary_sources,
            verification_paths=base.verification_paths,
            falsifiable=base.falsifiable,
            executed_primary_sources=tuple(sorted(executed_primary)),
            executed_verification_paths=tuple(
                sorted(executed_verification)),
            executed_falsifiable=executed_falsifiable,
            reputation=reputation)

    def claim_axes(self, subject: str, relation: str,
                   obj: str) -> ClaimAxes | None:
        """Two-axis scores of one claim, or None if untracked.

        Independence (root components) and validity (declared
        vs executed primary source / verification paths /
        falsifiability, plus source reputation) are reported
        separately, never merged into one number.
        """
        prov = self.provenance.get((subject, relation, obj))
        return self._executed_axes(prov) if prov is not None else None

    # -- 6. correct contradictions --------------------------------------
    def _adjudication_key(
            self, triple: Triple) -> tuple[float, float, float]:
        """Predeclared rule: executed validity tier, then source
        track record, then independence.  Declared signals do
        not adjudicate.  Human-taught and pre-existing triples
        outrank both axes.
        """
        prov = self.provenance.get(
            (triple.subject, triple.relation, triple.obj))
        if prov is None or "human" in prov.contributors:
            return (float(10 ** 6), float(10 ** 6), float(10 ** 6))
        tier, reputation, independence = \
            self._executed_axes(prov).adjudication_key
        return (float(tier), reputation, independence)

    def _axes_detail(self, triple: Triple) -> str:
        prov = self.provenance.get(
            (triple.subject, triple.relation, triple.obj))
        if prov is None or "human" in prov.contributors:
            return "human/pre-existing provenance"
        axes = self._executed_axes(prov)
        return (f"executed validity tier "
                f"{axes.executed_validity_tier} "
                f"(declared tier {axes.declared_validity_tier}; "
                f"executed primary="
                f"{bool(axes.executed_primary_sources)}, "
                f"executed verification="
                f"{len(axes.executed_verification_paths)}, "
                f"executed falsifiable={axes.executed_falsifiable}), "
                f"reputation {axes.reputation:.3f}, "
                f"independence {axes.independence:g}")

    def _support(self, triple: Triple) -> float:
        """Effective (independence-discounted) support of a triple."""
        prov = self.provenance.get(
            (triple.subject, triple.relation, triple.obj))
        # Human-taught/confirmed and pre-existing triples outrank
        # anything the agent found on the web.
        if prov is None or "human" in prov.contributors:
            return float(10 ** 6)
        return prov.effective_support

    def _is_ancestor(self, maybe_ancestor: str, concept: str) -> bool:
        seen, stack = set(), [concept]
        while stack:
            node = stack.pop()
            if node in seen:
                continue
            seen.add(node)
            for parent in self.graph.objects(node, "is_a"):
                if parent == maybe_ancestor:
                    return True
                stack.append(parent)
        return False

    def correct_contradictions(self) -> list[Correction]:
        """Resolve functional-relation conflicts and ``is_a`` cycles.

        Order-independent adjudication on a snapshot of the graph:

        - the two axes decide by the predeclared rule: executed
          validity tier (primary content entailing the claim /
          verification cases reproduced / predictions observed)
          first, then source track record, then independence
          (root components after citation / dependency edges and
          correlated-source clustering); declared-but-unexecuted
          signals never decide; a strictly stronger rival wins
          and the weaker triple is removed;
        - equally scored rivals are *both* withdrawn and marked
          ``contested`` -- the system abstains rather than letting
          arrival order (or alphabetical order) pick a winner;
        - human-taught and pre-existing triples outrank web triples
          (two such triples in conflict abstain like any other tie);
        - ancestor-related ``is_a`` objects legitimately coexist;
        - rivals whose validity periods do not overlap coexist
          (temporal succession, not contradiction) -- recency by
          itself never wins an *overlapping* conflict;
        - rivals anchored in disjoint sense contexts coexist as
          distinct senses of a polysemous term (both must be
          anchored; an unanchored rival is adjudicated normally).

        Provenance is kept for every withdrawn triple, and every
        decision is audit-logged in sorted order, so permuting the
        input pages changes neither the final graph, the answers,
        the correction list, nor the correction log entries.
        """
        corrections: list[Correction] = []
        changed = True
        while changed:
            changed = False
            # Snapshot decisions: key -> (outcome, rival, reason).
            # "removed" (beaten by a stronger rival) outranks
            # "contested" (tied with a rival) for the same triple.
            decisions: dict[tuple[str, str, str],
                            tuple[str, Triple, str]] = {}

            def decide(triple: Triple, outcome: str, rival: Triple,
                       reason: str) -> None:
                key = (triple.subject, triple.relation, triple.obj)
                existing = decisions.get(key)
                if existing is None or (existing[0] == "contested"
                                        and outcome == "removed"):
                    decisions[key] = (outcome, rival, reason)

            triples = sorted(self._all_triples(),
                             key=lambda t: (t.subject, t.relation, t.obj))
            for relation in sorted(FUNCTIONAL_RELATIONS):
                by_subject: dict[str, list[Triple]] = defaultdict(list)
                for triple in triples:
                    if triple.relation == relation:
                        by_subject[triple.subject].append(triple)
                for subject in sorted(by_subject):
                    group = by_subject[subject]  # already obj-sorted
                    for i, a in enumerate(group):
                        for b in group[i + 1:]:
                            if (a.obj == b.obj
                                    or self._is_ancestor(a.obj, b.obj)
                                    or self._is_ancestor(b.obj, a.obj)):
                                continue
                            prov_a = self.provenance.get(
                                (a.subject, a.relation, a.obj))
                            prov_b = self.provenance.get(
                                (b.subject, b.relation, b.obj))
                            if prov_a is not None and prov_b is not None:
                                # Temporal succession: validity
                                # periods that never overlap are
                                # not a contradiction.
                                if not prov_a.validity_overlaps(prov_b):
                                    continue
                                # Distinct senses: both anchored,
                                # in disjoint contexts.
                                if (prov_a.contexts and prov_b.contexts
                                        and prov_a.context_set.isdisjoint(
                                            prov_b.context_set)):
                                    continue
                            reason = (f"{subject} has two {relation} "
                                      f"objects: {a.obj} vs {b.obj}")
                            support_a = self._adjudication_key(a)
                            support_b = self._adjudication_key(b)
                            if support_a > support_b:
                                decide(b, "removed", a, reason)
                            elif support_b > support_a:
                                decide(a, "removed", b, reason)
                            else:
                                decide(a, "contested", b, reason)
                                decide(b, "contested", a, reason)
            for triple in triples:
                if (triple.relation == "is_a"
                        and triple.subject != triple.obj
                        and self._is_ancestor(triple.subject, triple.obj)):
                    decide(triple, "removed", triple,
                           f"is_a cycle through {triple.subject}")
            by_key = {(t.subject, t.relation, t.obj): t for t in triples}
            for key in sorted(decisions):
                if key not in self.graph:
                    continue
                outcome, rival, reason = decisions[key]
                removed = by_key[key]
                self.graph.remove(*key)
                prov = self.provenance.get(key)
                if prov is not None:
                    prov.status = outcome
                corrections.append(
                    Correction(removed, rival, reason, outcome))
                changed = True
                if outcome == "contested":
                    detail = (
                        f"contested {removed.subject} "
                        f"-[{removed.relation}]-> {removed.obj} removed "
                        f"from graph ({self._axes_detail(removed)}); "
                        f"rival {rival.obj} "
                        f"({self._axes_detail(rival)}); "
                        f"abstaining, no winner by arrival order; "
                        f"{reason}")
                else:
                    detail = (
                        f"removed {removed.subject} "
                        f"-[{removed.relation}]-> {removed.obj} "
                        f"({self._axes_detail(removed)}); "
                        f"kept {rival.obj} "
                        f"({self._axes_detail(rival)}); "
                        f"{reason}")
                self._log("correct", detail)
        if not corrections:
            self._log("correct", "no contradictions found")
        return corrections

    def _all_triples(self) -> list[Triple]:
        triples: list[Triple] = []
        # Sorted: set iteration order varies with PYTHONHASHSEED, which
        # would make correction order (and the audit log) differ
        # between processes under identical conditions.
        for subject in sorted(self.graph.entities):
            triples.extend(self.graph.outgoing(subject))
        return triples

    # -- the whole loop ---------------------------------------------------
    def run_cycle(self, text: str,
                  verification_contexts: Sequence[str] = ()
                  ) -> CycleReport:
        """Encounter -> learn each unknown term -> verify -> correct ->
        re-verify.  Returns measured before/after verification."""
        report = CycleReport()
        report.unknown_terms = self.detect_unknown_terms(text)
        for term in report.unknown_terms:
            report.learned.append(self.learn_term(term))
        if verification_contexts:
            report.verification_before = self.verify(verification_contexts)
        report.corrections = self.correct_contradictions()
        if verification_contexts:
            report.verification_after = self.verify(verification_contexts)
        return report


def seed_graph() -> RelationGraph:
    """Small pre-existing concept graph the cycle attaches new terms to."""
    graph = RelationGraph()
    for subject, relation, obj in [
        ("ニューラルネットワーク", "is_a", "機械学習"),
        ("機械学習", "is_a", "人工知能"),
        ("暗号技術", "is_a", "情報セキュリティ"),
        ("認証", "related_to", "情報セキュリティ"),
        ("時系列予測", "related_to", "機械学習"),
        ("カオス", "related_to", "数学"),
        ("知識抽出手法", "related_to", "大規模言語モデル"),
        ("幻覚検出", "related_to", "大規模言語モデル"),
        ("neural network", "is_a", "machine learning"),
    ]:
        graph.add_triple(subject, relation, obj)
    return graph
