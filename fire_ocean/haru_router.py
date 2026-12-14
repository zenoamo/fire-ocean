"""Tiered HARU -> LLM -> human escalation router.

Architecture (see docs/haru-tiered-architecture.md):

- Tier 1 (HARU, ~ms): the audit agent decides immediately when
  it is confident.  Gate PASS admits, gate FAIL blocks.  Both
  are final; no heavy model is consulted.
- Tier 2 (LLM, ~seconds): only observations HARU abstains on
  (gate HOLD / UNVERIFIED -- complex free text outside the cue
  grammar's confident region) escalate to a pluggable LLM
  callable.
- Tier 3 (human): LLM low confidence, LLM/HARU disagreement on
  a would-be fact, LLM failure, or an exhausted escalation
  budget lands in a human review queue instead of being
  silently admitted.

The LLM is a pluggable callable.  No API key is required to run
this module: ``StubLLM`` is a clearly labelled simulation used
for demos/tests, and ``openai_compatible_llm`` is an adapter
skeleton for a real endpoint (key from environment, never
hard-coded).  Simulated latencies/tokens are labelled as
assumptions wherever they are reported.
"""

from __future__ import annotations

import json
import os
import time
import urllib.request
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from fire_ocean.haru_memory import HaruMemory
from fire_ocean.haru_trace import Tracer, estimate_tokens, run_audit_agent

# Assumed heavy-LLM latency for cost modelling only.  This is a
# labelled assumption, not a measurement: typical hosted LLM
# agent steps run 1.2-5.6 s end to end.
ASSUMED_LLM_LATENCY_MS = 1500.0
# Assumed prompt overhead (system prompt + tool schemas) for a
# typical LLM agent call, tokens.  Labelled assumption.
ASSUMED_LLM_PROMPT_OVERHEAD_TOKENS = 800

# Abstention reason codes for HOLD / UNVERIFIED routes.
# ``none`` is the fast path (gate PASS / FAIL decided at
# tier 1); the rest name the primary held-content type so
# escalation volume can be broken down by cause.  Priority
# is content-first (see ``derive_reason_code``): a pronoun
# is reported only when no held-content reason applies,
# because opinion / conditional / metaphor / hearsay /
# speculation / fragment describe *what* escalated, while
# the pronoun often merely accompanies it.
REASON_CODES = (
    "opinion_held", "conditional", "metaphor_suspect",
    "hearsay_reported", "speculation", "fragment",
    "pronoun_unresolved", "other", "none",
)


def derive_reason_code(
        claim_kinds: tuple[str, ...],
        claim_reasons: tuple[str, ...] = (),
        unresolved_reference_count: int = 0,
        unknown_count: int = 0) -> str:
    """Primary abstention reason from claim kinds/reasons.

    Pure function over the audit result's diagnostics; the
    caller decides whether the gate abstained (PASS/FAIL
    routes carry ``none`` regardless of content).
    """
    reasons = set(claim_reasons)
    kinds = set(claim_kinds)
    if "opinion" in reasons:
        return "opinion_held"
    if "conditional" in kinds:
        return "conditional"
    if reasons & {"metaphor_suspect", "figurative"}:
        return "metaphor_suspect"
    if "reported" in kinds:
        return "hearsay_reported"
    if "modality" in reasons:
        return "speculation"
    if "unknown" in kinds or "unparseable" in reasons \
            or unknown_count:
        return "fragment"
    if unresolved_reference_count:
        return "pronoun_unresolved"
    return "other"


@dataclass
class LLMDecision:
    """One heavy-model judgement on an escalated observation."""

    outcome: str  # "admit" | "block" | "held"
    kind: str  # claim kind the LLM believes applies
    confidence: float  # 0..1
    input_tokens: int
    output_tokens: int
    latency_ms: float
    simulated: bool = True
    note: str = ""


# An LLM adapter: (text, haru_context) -> LLMDecision.
LLMCallable = Callable[[str, dict[str, Any]], LLMDecision]


class StubLLM:
    """Simulated LLM adapter.  NOT a real model.

    Uses deliberately different, cruder heuristics than HARU's
    cue grammar so the demo exercises agreement/disagreement
    paths.  Latency is *reported* as the assumed value but not
    actually slept, so benchmarks stay fast; every number it
    emits is labelled simulated.
    """

    name = "stub-llm-simulated"

    def __init__(self, latency_ms: float = ASSUMED_LLM_LATENCY_MS,
                 fail: bool = False) -> None:
        self.latency_ms = latency_ms
        self.fail = fail
        self.calls = 0

    def __call__(self, text: str,
                 haru_context: dict[str, Any]) -> LLMDecision:
        self.calls += 1
        if self.fail:
            raise RuntimeError("stub LLM failure (simulated)")
        in_tok = (ASSUMED_LLM_PROMPT_OVERHEAD_TOKENS
                  + estimate_tokens(text))
        # Crude heuristics, intentionally not HARU's grammar.
        if "「" in text and "」" in text:
            kind, conf = "reported", 0.82
        elif "ではない" in text or "じゃない" in text:
            kind, conf = "negated", 0.78
        elif "心は" in text or "のように" in text:
            kind, conf = "figurative", 0.55  # low -> human
        elif "噂" in text or "らしい" in text:
            kind, conf = "reported", 0.85
        elif "かもしれない" in text or "だろう" in text:
            kind, conf = "uncertain", 0.8
        else:
            kind, conf = "asserted", 0.6
        outcome = "admit" if kind in (
            "reported", "negated", "uncertain") else "held"
        return LLMDecision(
            outcome=outcome, kind=kind, confidence=conf,
            input_tokens=in_tok, output_tokens=48,
            latency_ms=self.latency_ms, simulated=True,
            note="stub heuristic, not a real model")


def openai_compatible_llm(
        base_url: str = "https://api.openai.com/v1",
        model: str = "gpt-4o-mini",
        api_key_env: str = "OPENAI_API_KEY",
        timeout_s: float = 30.0) -> LLMCallable:
    """Adapter skeleton for a real OpenAI-compatible endpoint.

    The key is read from the environment at call time.  Not
    exercised by tests (no key in CI); wire a real key to use.
    """
    def call(text: str,
             haru_context: dict[str, Any]) -> LLMDecision:
        key = os.environ.get(api_key_env)
        if not key:
            raise RuntimeError(
                f"{api_key_env} not set; cannot call real LLM")
        prompt = (
            "Classify the claim kind of this Japanese sentence "
            "as one of asserted/reported/conditional/negated/"
            "uncertain/figurative. Reply JSON "
            '{"kind": "...", "confidence": 0.0}. '
            f"HARU abstained with kinds={haru_context.get('claim_kinds')}. "
            f"Sentence: {text}")
        body = json.dumps({
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
        }).encode()
        req = urllib.request.Request(
            f"{base_url}/chat/completions", data=body,
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {key}"})
        start = time.perf_counter()
        with urllib.request.urlopen(req, timeout=timeout_s) as r:
            payload = json.loads(r.read())
        latency = (time.perf_counter() - start) * 1000.0
        content = payload["choices"][0]["message"]["content"]
        parsed = json.loads(content)
        usage = payload.get("usage", {})
        kind = str(parsed.get("kind", "uncertain"))
        return LLMDecision(
            outcome="admit" if kind != "asserted" else "held",
            kind=kind,
            confidence=float(parsed.get("confidence", 0.5)),
            input_tokens=int(usage.get("prompt_tokens", 0)),
            output_tokens=int(usage.get("completion_tokens", 0)),
            latency_ms=latency, simulated=False,
            note=f"real call to {model}")
    return call


@dataclass
class ReviewItem:
    """One observation waiting for a human decision."""

    item_id: int
    text: str
    reason: str
    haru_gate: str
    claim_kinds: tuple[str, ...]
    llm_kind: Optional[str] = None
    llm_confidence: Optional[float] = None
    resolved: Optional[str] = None  # "admit" | "block" | "held"
    reason_code: str = "other"  # see REASON_CODES


@dataclass
class RouteDecision:
    """Final routing outcome for one observation."""

    tier: str  # "haru" | "llm" | "human"
    outcome: str  # "admit" | "block" | "held" | "queued"
    haru_gate: str
    claim_kinds: tuple[str, ...]
    latency_ms: float  # measured HARU + reported LLM latency
    haru_latency_ms: float
    reason: str
    llm: Optional[LLMDecision] = None
    review_item_id: Optional[int] = None
    # Abstention reason code (REASON_CODES); "none" on the
    # tier-1 fast path.  Default keeps old constructions valid.
    reason_code: str = "none"


@dataclass
class RouterMetrics:
    total: int = 0
    fast_path: int = 0
    escalated_llm: int = 0
    queued_human: int = 0
    llm_failures: int = 0
    budget_rejections: int = 0
    haru_latency_ms_total: float = 0.0
    llm_latency_ms_total: float = 0.0  # reported/simulated
    llm_input_tokens: int = 0
    llm_output_tokens: int = 0
    escalation_by_reason: dict[str, int] = field(
        default_factory=dict)
    human_by_reason: dict[str, int] = field(
        default_factory=dict)

    def summary(self) -> dict[str, Any]:
        n = max(1, self.total)
        always_llm_ms = self.total * ASSUMED_LLM_LATENCY_MS
        tiered_ms = (self.haru_latency_ms_total
                     + self.llm_latency_ms_total)
        return {
            "total": self.total,
            "fast_path_coverage": round(self.fast_path / n, 4),
            "escalation_rate": round(self.escalated_llm / n, 4),
            "human_queue_rate": round(self.queued_human / n, 4),
            "mean_haru_latency_ms": round(
                self.haru_latency_ms_total / n, 3),
            "mean_tiered_latency_ms": round(tiered_ms / n, 1),
            "assumed_always_llm_latency_ms": (
                ASSUMED_LLM_LATENCY_MS),
            "latency_saved_vs_always_llm": round(
                1.0 - tiered_ms / always_llm_ms, 4)
            if always_llm_ms else 0.0,
            "llm_calls": self.escalated_llm,
            "llm_input_tokens": self.llm_input_tokens,
            "llm_output_tokens": self.llm_output_tokens,
            "llm_failures": self.llm_failures,
            "budget_rejections": self.budget_rejections,
            "escalation_by_reason": dict(sorted(
                self.escalation_by_reason.items())),
            "human_by_reason": dict(sorted(
                self.human_by_reason.items())),
            "note": ("LLM latency/tokens simulated or assumed; "
                     "HARU latency measured"),
        }


class TieredRouter:
    """HARU fast path, LLM escalation, human review queue.

    Policy:
    - gate PASS -> admit at tier 1; gate FAIL -> block tier 1.
    - gate HOLD/UNVERIFIED -> escalate to LLM (budget and
      circuit breaker permitting).
    - LLM confidence < threshold, LLM would admit as asserted
      fact while HARU abstained, LLM failure, budget exhausted,
      or breaker open -> human queue.  Nothing escalated is
      ever silently admitted as a graph fact.
    """

    def __init__(
            self,
            llm: Optional[LLMCallable] = None,
            memory: Optional[HaruMemory] = None,
            tracer: Optional[Tracer] = None,
            confidence_threshold: float = 0.7,
            max_escalations: Optional[int] = None,
            breaker_failure_threshold: int = 3,
            breaker_cooldown_s: float = 60.0) -> None:
        self.llm: LLMCallable = llm if llm is not None else StubLLM()
        self.memory = memory if memory is not None else HaruMemory()
        self.tracer = tracer if tracer is not None else Tracer()
        self.confidence_threshold = confidence_threshold
        self.max_escalations = max_escalations
        self.breaker_failure_threshold = breaker_failure_threshold
        self.breaker_cooldown_s = breaker_cooldown_s
        self.metrics = RouterMetrics()
        self.review_queue: list[ReviewItem] = []
        self._escalations_used = 0
        self._consecutive_failures = 0
        self._breaker_opened_at: Optional[float] = None
        self._next_item_id = 1
        self._route_counter = 0

    # -- circuit breaker -------------------------------------
    @property
    def breaker_open(self) -> bool:
        if self._breaker_opened_at is None:
            return False
        if (time.monotonic() - self._breaker_opened_at
                >= self.breaker_cooldown_s):
            self._breaker_opened_at = None
            self._consecutive_failures = 0
            return False
        return True

    def _queue(self, text: str, reason: str, gate: str,
               kinds: tuple[str, ...],
               llm: Optional[LLMDecision],
               reason_code: str = "other") -> ReviewItem:
        item = ReviewItem(
            item_id=self._next_item_id, text=text, reason=reason,
            haru_gate=gate, claim_kinds=kinds,
            llm_kind=llm.kind if llm else None,
            llm_confidence=llm.confidence if llm else None,
            reason_code=reason_code)
        self._next_item_id += 1
        self.review_queue.append(item)
        self.metrics.queued_human += 1
        self.metrics.human_by_reason[reason_code] = (
            self.metrics.human_by_reason.get(reason_code, 0) + 1)
        return item

    def resolve_review(self, item_id: int,
                       resolution: str) -> ReviewItem:
        """Human resolves a queued item (admit/block/held)."""
        if resolution not in ("admit", "block", "held"):
            raise ValueError(f"bad resolution: {resolution!r}")
        for item in self.review_queue:
            if item.item_id == item_id:
                item.resolved = resolution
                return item
        raise KeyError(f"no review item {item_id}")

    def route(self, text: str,
              source_id: str = "router") -> RouteDecision:
        self._route_counter += 1
        scenario = f"route-{self._route_counter}"
        self.metrics.total += 1
        start = time.perf_counter()
        with self.tracer.span(
                f"tiered-router:{scenario}", "gen_ai.invoke_agent",
                {"gen_ai.operation.name": "invoke_agent",
                 "gen_ai.agent.name": "haru-tiered-router",
                 "haru.router": True}) as root:
            # Tier 1: HARU audit agent (admits only on PASS).
            result = run_audit_agent(
                self.tracer, scenario, text, self.memory,
                source_id=source_id)
            haru_ms = (time.perf_counter() - start) * 1000.0
            self.metrics.haru_latency_ms_total += haru_ms
            gate = result.gate_decision
            reason_code = (
                "none" if gate in ("PASS", "FAIL")
                else derive_reason_code(
                    result.claim_kinds,
                    getattr(result, "claim_reasons", ()),
                    getattr(result,
                            "unresolved_reference_count", 0),
                    getattr(result, "unknown_count", 0)))
            root.attributes.update({
                "haru.gate_decision": gate,
                "haru.claim_kinds": ",".join(result.claim_kinds),
                "haru.reason_code": reason_code,
            })

            if gate == "PASS":
                self.metrics.fast_path += 1
                root.attributes.update(
                    {"haru.tier": "haru", "haru.outcome": "admit"})
                return RouteDecision(
                    tier="haru", outcome="admit", haru_gate=gate,
                    claim_kinds=result.claim_kinds,
                    latency_ms=haru_ms, haru_latency_ms=haru_ms,
                    reason="HARU PASS: admitted on fast path",
                    reason_code=reason_code)
            if gate == "FAIL":
                self.metrics.fast_path += 1
                root.attributes.update(
                    {"haru.tier": "haru", "haru.outcome": "block"})
                return RouteDecision(
                    tier="haru", outcome="block", haru_gate=gate,
                    claim_kinds=result.claim_kinds,
                    latency_ms=haru_ms, haru_latency_ms=haru_ms,
                    reason="HARU FAIL: blocked on fast path",
                    reason_code=reason_code)

            # HOLD / UNVERIFIED: HARU abstains -> escalate.
            reason_prefix = (
                f"HARU {gate} (abstain: {reason_code})")
            if self.breaker_open:
                item = self._queue(
                    text, f"{reason_prefix}; circuit breaker open",
                    gate, result.claim_kinds, None, reason_code)
                root.attributes.update(
                    {"haru.tier": "human", "haru.outcome": "queued"})
                return RouteDecision(
                    tier="human", outcome="queued", haru_gate=gate,
                    claim_kinds=result.claim_kinds,
                    latency_ms=haru_ms, haru_latency_ms=haru_ms,
                    reason=item.reason, review_item_id=item.item_id,
                    reason_code=reason_code)
            if (self.max_escalations is not None
                    and self._escalations_used
                    >= self.max_escalations):
                self.metrics.budget_rejections += 1
                item = self._queue(
                    text, f"{reason_prefix}; escalation budget "
                    "exhausted", gate, result.claim_kinds, None, reason_code)
                root.attributes.update(
                    {"haru.tier": "human", "haru.outcome": "queued"})
                return RouteDecision(
                    tier="human", outcome="queued", haru_gate=gate,
                    claim_kinds=result.claim_kinds,
                    latency_ms=haru_ms, haru_latency_ms=haru_ms,
                    reason=item.reason, review_item_id=item.item_id,
                    reason_code=reason_code)

            self._escalations_used += 1
            self.metrics.escalated_llm += 1
            self.metrics.escalation_by_reason[reason_code] = (
                self.metrics.escalation_by_reason.get(
                    reason_code, 0) + 1)
            llm: Optional[LLMDecision] = None
            llm_error: Optional[str] = None
            with self.tracer.span(
                    "llm escalation", "gen_ai.chat",
                    {"gen_ai.operation.name": "chat",
                     "gen_ai.provider.name": "llm-escalation",
                     "gen_ai.request.model": getattr(
                         self.llm, "name", "pluggable-llm"),
                     "haru.tier": "llm",
                     "haru.escalation_reason": gate,
                     "haru.reason_code": reason_code}) as llm_span:
                try:
                    llm = self.llm(text, {
                        "claim_kinds": result.claim_kinds,
                        "gate_decision": gate,
                        "reason_code": reason_code})
                    self._consecutive_failures = 0
                except Exception as exc:  # LLM tier must not crash routing
                    llm_error = str(exc)
                    llm_span.status = "error"
                    self.metrics.llm_failures += 1
                    self._consecutive_failures += 1
                    if (self._consecutive_failures
                            >= self.breaker_failure_threshold):
                        self._breaker_opened_at = time.monotonic()
                if llm is not None:
                    llm_span.attributes.update({
                        "gen_ai.usage.input_tokens":
                            llm.input_tokens,
                        "gen_ai.usage.output_tokens":
                            llm.output_tokens,
                        "gen_ai.usage.total_tokens":
                            llm.input_tokens + llm.output_tokens,
                        "haru.llm_kind": llm.kind,
                        "haru.llm_confidence": llm.confidence,
                        "haru.llm_simulated": llm.simulated,
                        "haru.llm_latency_ms": llm.latency_ms,
                    })
                    self.metrics.llm_latency_ms_total += llm.latency_ms
                    self.metrics.llm_input_tokens += llm.input_tokens
                    self.metrics.llm_output_tokens += llm.output_tokens

            total_ms = haru_ms + (llm.latency_ms if llm else 0.0)
            if llm is None:
                item = self._queue(
                    text, f"{reason_prefix}; LLM failed: {llm_error}",
                    gate, result.claim_kinds, None, reason_code)
                root.attributes.update(
                    {"haru.tier": "human", "haru.outcome": "queued"})
                return RouteDecision(
                    tier="human", outcome="queued", haru_gate=gate,
                    claim_kinds=result.claim_kinds,
                    latency_ms=total_ms, haru_latency_ms=haru_ms,
                    reason=item.reason, review_item_id=item.item_id,
                    reason_code=reason_code)
            if llm.confidence < self.confidence_threshold:
                item = self._queue(
                    text, f"{reason_prefix}; LLM low confidence "
                    f"{llm.confidence:.2f} < "
                    f"{self.confidence_threshold:.2f}",
                    gate, result.claim_kinds, llm, reason_code)
                root.attributes.update(
                    {"haru.tier": "human", "haru.outcome": "queued"})
                return RouteDecision(
                    tier="human", outcome="queued", haru_gate=gate,
                    claim_kinds=result.claim_kinds,
                    latency_ms=total_ms, haru_latency_ms=haru_ms,
                    reason=item.reason, llm=llm,
                    review_item_id=item.item_id,
                    reason_code=reason_code)
            if llm.outcome == "admit" and llm.kind == "asserted":
                # Disagreement guard: HARU abstained, LLM wants a
                # fact.  A human decides, never the LLM alone.
                item = self._queue(
                    text, f"{reason_prefix}; LLM asserts fact "
                    "against HARU abstention",
                    gate, result.claim_kinds, llm, reason_code)
                root.attributes.update(
                    {"haru.tier": "human", "haru.outcome": "queued"})
                return RouteDecision(
                    tier="human", outcome="queued", haru_gate=gate,
                    claim_kinds=result.claim_kinds,
                    latency_ms=total_ms, haru_latency_ms=haru_ms,
                    reason=item.reason, llm=llm,
                    review_item_id=item.item_id,
                    reason_code=reason_code)

            root.attributes.update(
                {"haru.tier": "llm", "haru.outcome": llm.outcome})
            return RouteDecision(
                tier="llm", outcome=llm.outcome, haru_gate=gate,
                claim_kinds=result.claim_kinds,
                latency_ms=total_ms, haru_latency_ms=haru_ms,
                reason=f"{reason_prefix}; LLM {llm.kind} "
                f"conf={llm.confidence:.2f}"
                + (" (simulated)" if llm.simulated else ""),
                llm=llm, reason_code=reason_code)
