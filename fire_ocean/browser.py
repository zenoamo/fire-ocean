"""Fire Ocean Browser: a search session shared by human and agent.

Koi's spec: 「Fire Ocean Browserは、人間とFire Oceanの両方が情報を
探せる」 -- and, crucially, 「膨大な情報がなきゃ意味ねぇよ」: without
massive information it is meaningless.  So the Browser's default
search source is real and multi-source (Wikipedia + Wikidata +
Wiktionary via ``sources.py``; Wikipedia alone would make
everything Wikipedia-syntax / Wikipedia-style),
pluggable but real.  The simulated corpus is only an offline test
fixture; if the real source returns nothing (offline, no hits) and
the fixture happens to know the term, the session falls back to it
and *labels the fallback clearly* in the search record and audit log.

Both parties search the same source, both see the results, and
whatever either finds can be fed into the relation graph with
provenance recording WHO found it (``human`` vs ``agent``) and with
what confidence.  The human can teach and correct: mark a triple
wrong (it is removed and blocked from re-learning) or confirm a
definition (high-confidence provenance that outranks web-found
triples in the agent's correction cycle).  The agent proactively
surfaces unknown terms it encountered and what it looked up; the
full audit log is visible to the human.

Session logic is headless and testable; ``examples/
fire_ocean_browser.py`` is a dependency-free stdlib web UI over it.
"""

from __future__ import annotations

import hmac
import re
import secrets
import time
from dataclasses import dataclass, field
from itertools import islice
from typing import Iterable
from urllib.parse import urlparse

from .graph import RelationGraph
from .sanitize import sanitize_field
from .sources import (MAX_PAGE_CHARS, IngestReport, available_sources,
                      bulk_ingest, canonical_page,
                      default_browser_source, safe_found_by)
from .web_cycle import (KnowledgeCycle, LearnReport, Page, Source,
                        seed_graph, simulated_web_source)


# Work limits (CWE-400): the session is driven from a local web UI,
# so every externally supplied string/list is bounded before it can
# turn into unbounded search, learning, history, or rendering work.
MAX_QUERY_CHARS = 500
MAX_ENCOUNTER_CHARS = 20_000
MAX_FIELD_CHARS = 500
MAX_RESULTS = 50
MAX_HISTORY = 100
MAX_BULK_TERMS = 1_000
MAX_UNKNOWN_TERMS = 20
MAX_STATE_TRIPLES = 1_000
MAX_STATE_AUDIT = 200
# Total wall-clock budget for one agent_encounter: unknown-term
# lookups are network searches, so count alone does not bound how
# long the single-threaded local UI is occupied.
MAX_ENCOUNTER_SECONDS = 60.0


def _bounded(name: str, value: str, limit: int) -> str:
    value = str(value)
    if len(value) > limit:
        raise ValueError(f"{name} exceeds {limit} characters")
    # UI-supplied strings land in the graph, audit log, and
    # rendered HTML: strip control/bidi/zero-width characters
    # (log forging, visual spoofing, lookalike entities) and
    # collapse embedded newlines in single-line fields.
    if limit <= MAX_FIELD_CHARS:
        value = sanitize_field(value)
    else:
        from .sanitize import sanitize_untrusted_text
        value = sanitize_untrusted_text(value)
    return value


# -- local web UI request checks (CSRF / Origin / Host) -------------------
#
# The UI binds 127.0.0.1 only, but any website the user visits can
# still POST to it (CSRF) or rebind a hostname to it (DNS
# rebinding).  Defenses, all checked before any state change:
# a per-process CSRF token embedded in every form, an Origin check
# when the browser sends one, and a Host allowlist of loopback
# names.  These helpers are pure functions so they unit-test
# without a server; examples/fire_ocean_browser.py wires them in.

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def make_csrf_token() -> str:
    """Fresh per-process CSRF token for the local UI forms."""
    return secrets.token_urlsafe(32)


def csrf_token_valid(expected: str, supplied: str | None) -> bool:
    return bool(expected and supplied) and hmac.compare_digest(
        expected, supplied)


_HOST_RE = re.compile(
    r"^(127\.0\.0\.1|localhost\.?|\[::1\])(?::([0-9]{1,5}))?$")


def host_allowed(host_header: str | None) -> bool:
    """True iff the Host header names this loopback server.

    Strict shape: exactly a loopback name, optionally with a
    numeric port.  Suffix/prefix tricks (``127.0.0.1.evil.com``,
    ``[::1]evil``, ``localhost:abc``) do not pass.
    """
    if not host_header:
        return False
    match = _HOST_RE.match(host_header.strip().lower())
    if not match:
        return False
    port = match.group(2)
    return port is None or 1 <= int(port) <= 65535


def origin_allowed(origin: str | None, host_header: str | None) -> bool:
    """True iff Origin (when sent) is this same loopback origin.

    Browsers send Origin on POST; a missing Origin is left to the
    CSRF token check, a present-but-foreign Origin is refused.
    """
    if not origin:
        return True
    parsed = urlparse(origin)
    # A real Origin header is scheme://host[:port] and nothing
    # else: no userinfo, path, query, or fragment.
    return (parsed.scheme == "http"
            and not parsed.username and not parsed.password
            and parsed.path in ("", "/")
            and not parsed.query and not parsed.fragment
            and parsed.netloc.lower() == (host_header or "").strip().lower()
            and host_allowed(host_header))


@dataclass
class SearchRecord:
    who: str               # "human" or "agent"
    query: str
    results: list[Page] = field(default_factory=list)
    source_label: str = ""  # e.g. "wikipedia(ja)" or fixture fallback


class BrowserSession:
    """Shared human+agent search over one source, feeding one graph."""

    def __init__(self, graph: RelationGraph | None = None,
                 source: Source | None = None,
                 source_label: str | None = None,
                 allow_fixture_fallback: bool = True) -> None:
        # Default: the real massive source.  Simulated corpus is a
        # test fixture / labeled fallback only, never the default.
        if source is None:
            # Multi-source by default: Wikipedia alone would make
            # everything Wikipedia-syntax / Wikipedia-style.
            source = default_browser_source()
            source_label = source_label or source.label
        self.cycle = KnowledgeCycle(
            graph if graph is not None else seed_graph(), source=source)
        self.source_label = source_label or "custom source"
        self.allow_fixture_fallback = allow_fixture_fallback
        self.history: list[SearchRecord] = []

    # -- shared search -----------------------------------------------------
    def search(self, query: str, who: str) -> SearchRecord:
        """Search the shared source; both parties see the same results."""
        if who not in ("human", "agent"):
            raise ValueError("who must be 'human' or 'agent'")
        query = _bounded("query", query, MAX_QUERY_CHARS)
        results: list[Page] = []
        label = self.source_label
        try:
            results = [p if isinstance(p, Page) else Page("source", p)
                       for p in islice(self.cycle.source(query),
                                       MAX_RESULTS)]
        except Exception:
            results = []
        if not results and self.allow_fixture_fallback:
            fixture = simulated_web_source(query)
            if fixture:
                results = fixture
                label = ("simulated fixture [FALLBACK: real source "
                         "returned nothing]")
        # Cap result count and per-page text before storing or
        # learning from them, whatever the source returned.
        # Canonicalize source identity scheme-insensitively at
        # this ingestion boundary: http/https copies of one
        # publisher must cluster as one source downstream.
        from dataclasses import replace as _replace
        results = [_replace(canonical_page(p),
                            text=p.text[:MAX_PAGE_CHARS])
                   for p in results[:MAX_RESULTS]]
        record = SearchRecord(who, query, results, label)
        self.history.append(record)
        del self.history[:-MAX_HISTORY]
        self.cycle._log(
            "browser-search",
            f"{who} searched {query!r} via {label}: "
            f"{len(results)} result(s)")
        return record

    def human_search(self, query: str) -> SearchRecord:
        """Search as the human; results are shared with the agent."""
        return self.search(query, who="human")

    def agent_search(self, query: str) -> SearchRecord:
        """Search as the agent; results are shared with the human."""
        return self.search(query, who="agent")

    # -- feeding results into the graph, with WHO provenance ----------------
    def learn(self, term: str, who: str) -> LearnReport:
        """Look a term up (as ``who``) and feed findings into the graph."""
        record = self.search(term, who=who)
        # Learn from exactly the pages this search returned (including
        # a labeled fixture fallback), not a second hidden lookup.
        original = self.cycle.source
        self.cycle.source = lambda _term: record.results
        try:
            return self.cycle.learn_term(term, found_by=safe_found_by(who))
        finally:
            self.cycle.source = original

    def human_learn(self, term: str) -> LearnReport:
        """Look ``term`` up as the human and learn from the pages."""
        return self.learn(term, who="human")

    def agent_learn(self, term: str) -> LearnReport:
        """Look ``term`` up as the agent and learn from the pages."""
        return self.learn(term, who="agent")

    def bulk_learn(self, terms: Iterable[str],
                   who: str = "agent") -> IngestReport:
        """Ingest many terms through the shared (real) source."""
        return bulk_ingest(
            self.cycle, islice(terms, MAX_BULK_TERMS), found_by=who)

    # -- agent proactively surfaces unknowns --------------------------------
    def agent_encounter(self, text: str) -> dict:
        """Agent reads a text, surfaces unknown terms, looks them up."""
        text = _bounded("text", text, MAX_ENCOUNTER_CHARS)
        unknowns = self.cycle.detect_unknown_terms(
            text)[:MAX_UNKNOWN_TERMS]
        deadline = time.monotonic() + MAX_ENCOUNTER_SECONDS
        learned = []
        for term in unknowns:
            if time.monotonic() >= deadline:
                break  # bounded total lookup time, partial result
            learned.append(self.agent_learn(term))
        corrections = self.cycle.correct_contradictions()
        return {"unknown_terms": unknowns, "learned": learned,
                "corrections": corrections,
                "truncated": len(learned) < len(unknowns)}

    # -- human teach / correct ------------------------------------------------
    def human_teach(self, subject: str, relation: str, obj: str):
        """Human teaches a triple (high-confidence provenance)."""
        return self.cycle.teach(
            _bounded("subject", subject, MAX_FIELD_CHARS),
            _bounded("relation", relation, MAX_FIELD_CHARS),
            _bounded("object", obj, MAX_FIELD_CHARS), who="human")

    def human_confirm(self, subject: str, relation: str, obj: str):
        """Human confirms a triple (same provenance as teaching)."""
        return self.cycle.confirm(
            _bounded("subject", subject, MAX_FIELD_CHARS),
            _bounded("relation", relation, MAX_FIELD_CHARS),
            _bounded("object", obj, MAX_FIELD_CHARS), who="human")

    def human_mark_wrong(self, subject: str, relation: str,
                         obj: str) -> bool:
        """Human marks a triple wrong: removed and blocked."""
        return self.cycle.mark_wrong(
            _bounded("subject", subject, MAX_FIELD_CHARS),
            _bounded("relation", relation, MAX_FIELD_CHARS),
            _bounded("object", obj, MAX_FIELD_CHARS), who="human")

    # -- state for UI / inspection ---------------------------------------------
    def state(self) -> dict:
        """JSON-serializable session state for the UI."""
        triples = []
        for subject in sorted(self.cycle.graph.entities):
            if len(triples) >= MAX_STATE_TRIPLES:
                break
            for t in self.cycle.graph.outgoing(subject):
                prov = self.cycle.provenance.get(
                    (t.subject, t.relation, t.obj))
                triples.append({
                    "subject": t.subject, "relation": t.relation,
                    "obj": t.obj, "confidence": t.confidence,
                    "found_by": list(prov.contributors) if prov else [],
                    "sources": list(prov.sources) if prov else [],
                })
        # Provenance stats: which sources the graph's triples came
        # from, so source monoculture is visible, not hidden.
        source_stats: dict[str, int] = {}
        for prov in self.cycle.provenance.values():
            if prov.status != "active":
                continue
            for src in prov.sources:
                host = src.split("/")[2] if "://" in src else src
                source_stats[host] = source_stats.get(host, 0) + 1
        return {
            "source_label": self.source_label,
            "source_stats": source_stats,
            "available_sources": available_sources(),
            "history": [{"who": r.who, "query": r.query,
                         "n_results": len(r.results),
                         "source_label": r.source_label}
                        for r in self.history],
            "triples": triples[:MAX_STATE_TRIPLES],
            "triples_total": len(self.cycle.graph),
            "audit_log": [{"step": sanitize_field(e.step),
                           "detail": sanitize_field(e.detail)
                           [:2000]}
                          for e in
                          self.cycle.audit_log[-MAX_STATE_AUDIT:]],
        }
