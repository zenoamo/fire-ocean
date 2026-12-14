"""HARU reverse model + autonomous web-search escalation.

Forward HARU: sentence -> claim -> gate -> admit / block / HOLD.
Reverse HARU: claim -> what observation would support it, what
would refute it, and -- when the gate abstains (HOLD) -- what
information is missing and which deterministic search queries
would look for it.

The escalation loop is deliberately authority-preserving:

- Search results are *observations*, never facts.  Every
  snippet sentence re-enters through the same validation gate
  (``admit_to_memory``) with provenance naming its source
  domain.  There is no path from "the web said so" to memory
  that skips the gate.
- The original held sentence is never admitted as-is.  A
  hearsay claim resolves only when independent sources assert
  the underlying content themselves.
- Budgets bound the loop: max queries, max results, timeout.
  Exhaustion is an honest still-HOLD, not a guess.
- Zero learned parameters, like the rest of HARU: templates
  and cue rules only, deterministic query generation.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional
from urllib.parse import urlparse

from .haru_gate import admit_to_memory, gate_observation
from .haru_language import analyze
from .haru_memory import HaruMemory
from .haru_provenance import Provenance

# Modality wrappers stripped to recover the core proposition.
_STRIP_SUFFIXES = (
    "との噂だ", "という噂だ", "との話だ", "という話だ",
    "とのことだ", "ということだ", "らしい", "そうだ",
    "だろう", "かもしれない", "に違いない",
)
_STRIP_PREFIXES = (
    "おそらく", "恐らく", "たぶん", "多分", "もしかすると",
    "もしかしたら", "ひょっとすると", "きっと",
)
_PRONOUNS = ("彼", "彼女", "それ", "これ", "あれ", "彼ら", "彼女ら")


def _core(text: str) -> str:
    core = text.strip().rstrip("。．.!！?？")
    for prefix in _STRIP_PREFIXES:
        if core.startswith(prefix):
            core = core[len(prefix):].lstrip("、, ")
            break
    for suffix in _STRIP_SUFFIXES:
        if core.endswith(suffix):
            core = core[: -len(suffix)].rstrip("、, ")
            break
    return core


@dataclass(frozen=True)
class ReverseCandidate:
    """One observation sentence that would bear on the claim."""

    sentence: str
    modality: str          # asserted|reported|conditional|uncertain
    role: str              # support|refute

    def to_dict(self) -> dict[str, Any]:
        return {"sentence": self.sentence,
                "modality": self.modality, "role": self.role}


@dataclass(frozen=True)
class MissingInfo:
    """One thing that would have to be known to decide."""

    kind: str   # subject_identity|source|condition_realized|
    #             modality_evidence|time|literal_reading
    detail: str
    query: str

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "detail": self.detail,
                "query": self.query}


@dataclass(frozen=True)
class ReversePlan:
    """Inverse view of one claim: support, refute, missing."""

    source_text: str
    core: str
    claim_kinds: tuple[str, ...]
    candidates: tuple[ReverseCandidate, ...]
    missing: tuple[MissingInfo, ...]
    queries: tuple[str, ...]
    refutation_conditions: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_text": self.source_text,
            "core": self.core,
            "claim_kinds": list(self.claim_kinds),
            "candidates": [c.to_dict() for c in self.candidates],
            "missing": [m.to_dict() for m in self.missing],
            "queries": list(self.queries),
            "refutation_conditions":
                list(self.refutation_conditions),
        }


def reverse_claim(text: str) -> ReversePlan:
    """Invert one sentence: support / refute / missing / queries.

    Deterministic: same text, same plan, byte for byte.
    """
    result = analyze(text)
    core = _core(text)
    kinds = tuple(c.kind for c in result.claims)
    candidates = (
        ReverseCandidate(f"{core}。", "asserted", "support"),
        ReverseCandidate(f"{core}との報告がある。",
                         "reported", "support"),
        ReverseCandidate(f"{core}場合に限る。",
                         "conditional", "support"),
        ReverseCandidate(f"おそらく{core}。",
                         "uncertain", "support"),
        ReverseCandidate(f"{core}のではない。",
                         "asserted", "refute"),
        ReverseCandidate(f"{core}という事実はない。",
                         "asserted", "refute"),
    )
    missing: list[MissingInfo] = []
    if result.unresolved_references:
        surfaces = "・".join(
            r.surface for r in result.unresolved_references)
        missing.append(MissingInfo(
            "subject_identity",
            f"代名詞「{surfaces}」の指示対象が未解決",
            f"{core} 主語 誰"))
    for claim in result.claims:
        reason = getattr(claim, "reason", "")
        if claim.kind == "reported" or "噂" in text \
                or "報告" in text:
            missing.append(MissingInfo(
                "source", "伝聞の出典・一次情報が不明",
                f"{core} 出典 公式"))
        if claim.kind == "conditional":
            missing.append(MissingInfo(
                "condition_realized",
                "条件が実際に成立したか不明",
                f"{core} 実際に 起きた"))
        if claim.kind == "uncertain" or reason in (
                "modality", "wish", "question"):
            missing.append(MissingInfo(
                "modality_evidence",
                "推測・願望を裏付ける観測がない",
                f"{core} 根拠 データ"))
        if reason in ("metaphor_suspect", "figurative",
                      "opinion"):
            missing.append(MissingInfo(
                "literal_reading",
                "比喩・意見でない字義の読みが未確認",
                f"{core} 意味 定義"))
        if not claim.time_words:
            missing.append(MissingInfo(
                "time", "時点が明示されていない",
                f"{core} いつ 日付"))
    # De-duplicate by kind, keep first, deterministic order.
    seen: set[str] = set()
    unique_missing = []
    for item in missing:
        if item.kind not in seen:
            seen.add(item.kind)
            unique_missing.append(item)
    queries = tuple(m.query for m in unique_missing) or (
        f"{core} 出典",)
    refutations = (
        f"「{core}」を明示的に否定する一次観測",
        f"「{core}」と両立しない数値・日付・固有名詞の観測",
        "出典が伝聞の再掲のみで独立根が1つしかないこと",
    )
    return ReversePlan(
        source_text=text, core=core, claim_kinds=kinds,
        candidates=candidates,
        missing=tuple(unique_missing), queries=queries,
        refutation_conditions=refutations)


@dataclass(frozen=True)
class SearchResult:
    title: str
    snippet: str
    url: str

    @property
    def source_id(self) -> str:
        host = urlparse(self.url).hostname or "unknown"
        return f"web:{host}"

    def to_dict(self) -> dict[str, Any]:
        return {"title": self.title, "snippet": self.snippet,
                "url": self.url, "source_id": self.source_id}


SearchCallable = Callable[[str], list[SearchResult]]


def fixture_search(fixtures: dict[str, list[SearchResult]],
                   ) -> SearchCallable:
    """Recorded-fixture search, labeled as such by callers."""

    def search(query: str) -> list[SearchResult]:
        for key, results in fixtures.items():
            if key in query:
                return list(results)
        return []

    return search


def live_search(timeout: float = 10.0,
                max_results: int = 5) -> SearchCallable:
    """Real web search via Fire Ocean sources (SSRF-guarded).

    DuckDuckGo lite + Wikipedia, through ``fire_ocean.sources``
    which validates public URLs, pins validated IPs, caps
    response size, and re-validates redirects.  Imported lazily
    so the reverse model itself stays dependency-light.
    """

    def search(query: str) -> list[SearchResult]:
        from .sources import DuckDuckGoSource, WikipediaSource

        results: list[SearchResult] = []
        term = query.split()[0] if query.split() else query
        try:
            wiki = WikipediaSource(timeout=timeout)
            for page in wiki(term)[:2]:
                results.append(SearchResult(
                    title=term, snippet=page.text[:600],
                    url=page.source))
        except Exception:
            pass
        try:
            ddg = DuckDuckGoSource(
                timeout=timeout, max_results=max_results,
                min_interval=0.0)
            for page in ddg(query):
                title, _, snippet = page.text.partition("。")
                results.append(SearchResult(
                    title=title, snippet=snippet or page.text,
                    url=page.source))
        except Exception:
            pass
        return results[:max_results]

    return search


@dataclass
class EscalationOutcome:
    source_text: str
    initial_gate: str
    outcome: str   # resolved_admit|blocked|still_hold|fast_path
    plan: Optional[ReversePlan] = None
    queries_used: int = 0
    results_seen: int = 0
    independent_roots: int = 0
    admitted_sentences: tuple[str, ...] = ()
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_text": self.source_text,
            "initial_gate": self.initial_gate,
            "outcome": self.outcome,
            "queries_used": self.queries_used,
            "results_seen": self.results_seen,
            "independent_roots": self.independent_roots,
            "admitted_sentences": list(self.admitted_sentences),
            "detail": self.detail,
            "plan": self.plan.to_dict() if self.plan else None,
        }


_SENTENCE_SPLIT = re.compile(r"(?<=[。．.!！])\s*")


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_SPLIT.split(text)
            if len(s.strip()) >= 4]


def _terms(core: str) -> set[str]:
    terms = set(re.findall(r"[一-龥ァ-ヶー]{2,}|[A-Za-z]{3,}|\d+",
                           core))
    return {t for t in terms if t not in _PRONOUNS}


class ReverseEscalator:
    """HOLD -> reverse plan -> search -> gate re-entry.

    ``min_roots`` independent source domains must assert
    supporting content before resolution admits anything.
    """

    def __init__(self, search: SearchCallable,
                 memory: Optional[HaruMemory] = None,
                 max_queries: int = 3,
                 max_results: int = 10,
                 min_roots: int = 2,
                 timeout_s: float = 30.0,
                 tracer: Any = None) -> None:
        if max_queries < 1 or max_results < 1 or min_roots < 1:
            raise ValueError("budgets must be >= 1")
        self.search = search
        self.memory = memory or HaruMemory()
        self.max_queries = max_queries
        self.max_results = max_results
        self.min_roots = min_roots
        self.timeout_s = timeout_s
        self.tracer = tracer

    def _span(self, name: str, op: str, attrs: dict):
        if self.tracer is None:
            from contextlib import nullcontext
            return nullcontext()
        return self.tracer.span(name, op, attrs)

    def resolve(self, text: str) -> EscalationOutcome:
        deadline = time.monotonic() + self.timeout_s
        initial = gate_observation(text)
        if initial.decision == "PASS":
            report = admit_to_memory(
                self.memory, text,
                provenance=Provenance(source_id="input"))
            return EscalationOutcome(
                text, initial.decision, "fast_path",
                admitted_sentences=(text,) if report.admitted
                else (),
                detail="gate PASS on fast path; no search")
        if initial.decision == "FAIL" and not any(
                c.name == "independent_checker"
                and c.status == "FAIL"
                for c in initial.checks):
            return EscalationOutcome(
                text, initial.decision, "blocked",
                detail="gate FAIL; search cannot override")
        # HOLD / hearsay-FAIL: reverse, search, re-enter gate.
        with self._span("haru-reverse plan", "gen_ai.execute_tool",
                        {"haru.initial_gate": initial.decision}):
            plan = reverse_claim(text)
        terms = _terms(plan.core)
        support_roots: set[str] = set()
        admitted: list[str] = []
        queries_used = 0
        results_seen = 0
        refuted = False
        for query in plan.queries[: self.max_queries]:
            if time.monotonic() > deadline:
                break
            queries_used += 1
            with self._span(
                    "web search", "gen_ai.execute_tool",
                    {"haru.query_index": queries_used}):
                try:
                    results = self.search(query)
                except Exception:
                    results = []
            for result in results:
                if results_seen >= self.max_results:
                    break
                results_seen += 1
                for sentence in _sentences(
                        f"{result.title}。{result.snippet}"):
                    if not terms & _terms(sentence):
                        continue
                    gate = gate_observation(sentence)
                    if gate.decision != "PASS":
                        continue  # web text gets no bypass
                    if "ではない" in sentence or \
                            "事実はない" in sentence:
                        refuted = True
                        continue
                    report = admit_to_memory(
                        self.memory, sentence,
                        provenance=Provenance(
                            source_id=result.source_id,
                            origin_note=f"reverse-search:{query}"))
                    if report.admitted:
                        support_roots.add(result.source_id)
                        if sentence not in admitted:
                            admitted.append(sentence)
            if len(support_roots) >= self.min_roots:
                break
        if refuted and not support_roots:
            outcome, detail = "blocked", \
                "independent refutation asserted; original held"
        elif len(support_roots) >= self.min_roots:
            outcome, detail = "resolved_admit", (
                f"{len(support_roots)} independent roots assert "
                "supporting content through the gate; original "
                "held sentence itself was not admitted")
        else:
            outcome, detail = "still_hold", (
                f"only {len(support_roots)} independent "
                f"supporting root(s), need {self.min_roots}; "
                "abstention stands")
        return EscalationOutcome(
            text, initial.decision, outcome, plan=plan,
            queries_used=queries_used,
            results_seen=results_seen,
            independent_roots=len(support_roots),
            admitted_sentences=tuple(admitted), detail=detail)
