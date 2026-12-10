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
   misrecognition, correct the knowledge structure (remove the
   weaker-supported offending triple) and log the correction.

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
    """One fetched page/snippet: where it came from and what it says."""

    source: str
    text: str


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
# Reports
# ---------------------------------------------------------------------------


@dataclass
class Provenance:
    """Where a web-learned triple came from and how much support it has."""

    triple: Triple
    sources: list[str] = field(default_factory=list)
    # Who found/taught this: "agent", "human", or both (Browser).
    contributors: list[str] = field(default_factory=list)
    status: str = "active"  # active | removed

    @property
    def support(self) -> int:
        return len(self.sources)

    @property
    def confidence(self) -> float:
        # Each independent page is weak evidence; support saturates.
        return 1.0 - 0.2 ** self.support if self.support else 0.0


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
    kept: Triple
    reason: str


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
            for triple in extract_triples(page.text):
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
              who: str = "human") -> Triple:
        """A human (or the agent) directly teaches a triple.

        Recorded with high-confidence provenance: in contradiction
        correction it outranks web-found triples.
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

    # -- 6. correct contradictions --------------------------------------
    def _support(self, triple: Triple) -> int:
        prov = self.provenance.get(
            (triple.subject, triple.relation, triple.obj))
        # Human-taught/confirmed and pre-existing triples outrank
        # anything the agent found on the web.
        if prov is None or "human" in prov.contributors:
            return 10 ** 6
        return prov.support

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

        The weaker-supported triple is removed from the graph (its
        provenance is kept, marked removed, for audit); ties keep the
        pre-existing / earlier triple.  Every correction is logged.
        """
        corrections: list[Correction] = []
        changed = True
        while changed:
            changed = False
            conflicts: list[tuple[Triple, Triple, str]] = []
            for relation in FUNCTIONAL_RELATIONS:
                by_subject: dict[str, list[Triple]] = defaultdict(list)
                for triple in self._all_triples():
                    if triple.relation == relation:
                        by_subject[triple.subject].append(triple)
                for subject, triples in by_subject.items():
                    for i, a in enumerate(triples):
                        for b in triples[i + 1:]:
                            if (a.obj != b.obj
                                    and not self._is_ancestor(a.obj, b.obj)
                                    and not self._is_ancestor(b.obj, a.obj)):
                                conflicts.append((
                                    a, b,
                                    f"{subject} has two {relation} "
                                    f"objects: {a.obj} vs {b.obj}"))
            for triple in self._all_triples():
                if (triple.relation == "is_a"
                        and self._is_ancestor(triple.subject, triple.obj)
                        and triple.subject != triple.obj):
                    conflicts.append((
                        triple, triple,
                        f"is_a cycle through {triple.subject}"))
            for a, b, reason in conflicts:
                if a == b:
                    removed, kept = a, a
                elif self._support(a) >= self._support(b):
                    kept, removed = a, b
                else:
                    kept, removed = b, a
                key = (removed.subject, removed.relation, removed.obj)
                if key not in self.graph:
                    continue
                self.graph.remove(*key)
                prov = self.provenance.get(key)
                if prov is not None:
                    prov.status = "removed"
                correction = Correction(removed, kept, reason)
                corrections.append(correction)
                changed = True
                self._log(
                    "correct",
                    f"removed {removed.subject} -[{removed.relation}]-> "
                    f"{removed.obj} (support {self._support(removed)}); "
                    f"kept {kept.obj} (support {self._support(kept)}); "
                    f"{reason}")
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
