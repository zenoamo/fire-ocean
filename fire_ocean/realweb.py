"""Real-web observational evaluation -- COMPLETELY SEPARATE from fixtures.

This module intentionally shares nothing with the fixture
scorecards (``fire_ocean/evaluate.py``, ``fire_ocean/adversarial.py``):
no ground truth exists for real web pages, so there are no
accuracy numbers, no thresholds, and no PASS/FAIL here.  It only
observes what the Stage 7 loop does against real sources -- terms
processed, pages fetched, triples added and surviving correction,
contradictions flagged, and which sources the triples came from.

Never mix these numbers into fixture results: a surviving triple
is not a correct triple, and a flagged contradiction is not a
detected error.  Extraction quality on real prose is the known
bottleneck (see README), so small triple counts are expected.
"""

from __future__ import annotations

import time
import urllib.parse
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Iterable

from .sources import default_browser_source
from .web_cycle import KnowledgeCycle, seed_graph


@dataclass
class TermObservation:
    term: str
    pages_fetched: int = 0
    triples_added: int = 0
    triples_surviving: int = 0


@dataclass
class RealWebObservation:
    """Observational counts only.  No correctness is claimed."""

    terms: list[TermObservation] = field(default_factory=list)
    contradictions_flagged: int = 0
    # Provenance source attributions by host, for added triples and
    # for triples surviving correction.  A triple supported by two
    # pages on one host counts once for that host.
    source_breakdown_added: dict[str, int] = field(default_factory=dict)
    source_breakdown_surviving: dict[str, int] = field(default_factory=dict)
    elapsed_seconds: float = 0.0

    @property
    def terms_processed(self) -> int:
        return len(self.terms)

    @property
    def terms_with_pages(self) -> int:
        return sum(1 for t in self.terms if t.pages_fetched)

    @property
    def pages_fetched(self) -> int:
        return sum(t.pages_fetched for t in self.terms)

    @property
    def triples_added(self) -> int:
        return sum(t.triples_added for t in self.terms)

    @property
    def triples_surviving(self) -> int:
        return sum(t.triples_surviving for t in self.terms)


def _host(source: str) -> str:
    return urllib.parse.urlparse(source).netloc or source


def run_realweb_observation(
        terms: Iterable[str],
        source: Callable | None = None) -> RealWebObservation:
    """Run the Stage 7 loop over real sources and observe counts.

    ``source=None`` uses the Browser default multi-source
    (Wikipedia/Wikidata/Wiktionary/DuckDuckGo, Google CSE only if
    configured via environment).  Sources cache and rate-limit
    themselves; this runner adds no extra requests.
    """
    cycle = KnowledgeCycle(
        seed_graph(),
        source=source if source is not None else default_browser_source())
    observation = RealWebObservation()
    added_keys: dict[str, list[tuple[str, str, str]]] = {}
    start = time.perf_counter()
    for term in terms:
        report = cycle.learn_term(term)
        keys = [(t.subject, t.relation, t.obj)
                for t in report.triples_added]
        added_keys[term] = keys
        observation.terms.append(TermObservation(
            term=term, pages_fetched=report.pages_fetched,
            triples_added=len(keys)))
    observation.contradictions_flagged = len(
        cycle.correct_contradictions())
    observation.elapsed_seconds = time.perf_counter() - start

    added_hosts: Counter = Counter()
    surviving_hosts: Counter = Counter()
    for term_obs in observation.terms:
        surviving = 0
        for key in added_keys[term_obs.term]:
            hosts = {_host(s)
                     for s in cycle.provenance[key].sources}
            added_hosts.update(hosts)
            if key in cycle.graph:
                surviving += 1
                surviving_hosts.update(hosts)
        term_obs.triples_surviving = surviving
    observation.source_breakdown_added = dict(sorted(added_hosts.items()))
    observation.source_breakdown_surviving = dict(
        sorted(surviving_hosts.items()))
    return observation


def format_realweb_observation(observation: RealWebObservation) -> str:
    lines = [
        "Real-web observational evaluation "
        "(NO ground truth; observational counts only)",
        "Completely separate from fixture evaluation: no accuracy, "
        "no thresholds, no verdict. A surviving triple is not a "
        "correct triple.",
        "",
        f"terms processed: {observation.terms_processed} "
        f"(with pages: {observation.terms_with_pages})",
        f"pages fetched: {observation.pages_fetched}",
        f"triples added: {observation.triples_added}",
        f"triples surviving correction: "
        f"{observation.triples_surviving}",
        f"contradictions flagged: "
        f"{observation.contradictions_flagged}",
        f"elapsed: {observation.elapsed_seconds:.1f} s "
        f"(rate limits and cache state included)",
        "",
        "per term (pages / added / surviving):",
    ]
    for term in observation.terms:
        lines.append(f"  {term.term}: {term.pages_fetched} / "
                     f"{term.triples_added} / {term.triples_surviving}")
    lines += [
        "",
        f"source breakdown, added triples: "
        f"{observation.source_breakdown_added or '{}'}",
        f"source breakdown, surviving triples: "
        f"{observation.source_breakdown_surviving or '{}'}",
    ]
    return "\n".join(lines)
