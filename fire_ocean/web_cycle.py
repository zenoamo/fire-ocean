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
   enumerated instead of one being forced).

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
import urllib.request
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
    """

    source: str
    text: str
    valid_from: float | None = None
    valid_to: float | None = None
    context: str = ""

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
    """Optional real-web fetcher (Wikipedia extracts API).

    Never required by tests or the demo.  Any network/parse failure
    returns an empty list instead of raising, so the cycle degrades
    to "term not learned" offline.
    """
    query = urllib.parse.urlencode({
        "action": "query", "prop": "extracts", "explaintext": "1",
        "exintro": "1", "format": "json", "titles": term,
    })
    url = f"https://{lang}.wikipedia.org/w/api.php?{query}"
    request = urllib.request.Request(
        url, headers={"User-Agent": "fire-ocean-stage7/0.1"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        pages = payload["query"]["pages"].values()
        return [Page(f"https://{lang}.wikipedia.org/wiki/"
                     f"{urllib.parse.quote(term)}", page["extract"])
                for page in pages if page.get("extract")]
    except Exception:
        return []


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
    """Coarse origin of a source string, for correlation clustering."""
    parsed = urllib.parse.urlparse(source)
    if parsed.netloc:
        host = parsed.netloc.rsplit("@", 1)[-1].split(":")[0].lower()
        labels = [label for label in host.split(".") if label]
        # Registrable-domain approximation: last two labels.  This
        # mis-groups public suffixes such as co.jp (stated limit).
        domain = ".".join(labels[-2:]) if len(labels) > 2 else host
        return f"{parsed.scheme}://{domain}" if parsed.scheme else domain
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
    def effective_support(self) -> float:
        """Independent-evidence count: one per correlated cluster."""
        return float(len(self.source_clusters))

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
                 source: Source = simulated_web_source) -> None:
        self.graph = graph if graph is not None else RelationGraph()
        self.source = source
        self.provenance: dict[tuple[str, str, str], Provenance] = {}
        self.audit_log: list[CycleEvent] = []
        # Triples a human marked wrong: never re-learned from the web.
        self.blocked: set[tuple[str, str, str]] = set()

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
        report = LearnReport(term=term)
        try:
            pages = [p if isinstance(p, Page) else Page("source", p)
                     for p in self.source(term)]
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

    # -- 6. correct contradictions --------------------------------------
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

        - effective support (correlated sources clustered, see
          ``cluster_sources``) decides; a strictly stronger rival
          wins and the weaker triple is removed;
        - equally supported rivals are *both* withdrawn and marked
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
                            support_a = self._support(a)
                            support_b = self._support(b)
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
                        f"from graph (effective support "
                        f"{self._support(removed):g}); rival {rival.obj} "
                        f"(effective support {self._support(rival):g}); "
                        f"abstaining, no winner by arrival order; "
                        f"{reason}")
                else:
                    detail = (
                        f"removed {removed.subject} "
                        f"-[{removed.relation}]-> {removed.obj} "
                        f"(effective support "
                        f"{self._support(removed):g}); kept {rival.obj} "
                        f"(effective support {self._support(rival):g}); "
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
