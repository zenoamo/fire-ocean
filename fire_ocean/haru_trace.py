"""Agent tracing for the HARU audit pipeline (Sentry-ready).

Instruments one HARU audit-agent run as a trace tree:

- ``gen_ai.invoke_agent`` transaction (the whole run)
- ``gen_ai.chat`` model-call span (language analysis; token usage
  is *estimated* from text length and labelled as such -- HARU's
  cue grammar makes no API calls, so no real API tokens exist)
- ``gen_ai.execute_tool`` spans for structure organize, the
  validation gate, the independent checker, memory admission,
  and hypothesis verification

Two sinks, same span model:

- Local (default): spans are recorded in memory and can be dumped
  as JSON / printed as a tree.  Works with no account and no
  third-party packages.
- Sentry: if ``SENTRY_DSN`` is set in the environment *and*
  ``sentry-sdk`` is installed (optional dependency:
  ``pip install -e ".[sentry]"``), spans are also sent to Sentry
  Agent Tracing.  A missing SDK or DSN never breaks the pipeline;
  the local record is always kept.

Span attributes carry counts, kinds, decisions, and evidence-id
*counts* only.  Source text is never put on a span, so sealed or
private text cannot leak into a trace backend.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Optional

from fire_ocean.haru_gate import admit_to_memory, gate_observation
from fire_ocean.haru_independent import validate_independent
from fire_ocean.haru_language import analyze
from fire_ocean.haru_memory import HaruMemory
from fire_ocean.haru_provenance import Observation, Provenance
from fire_ocean.haru_reason import verify
from fire_ocean.haru_structure import organize

# Rough chars-per-token for Japanese text; used only to label an
# *estimate*.  HARU makes no model API calls.
_CHARS_PER_TOKEN_ESTIMATE = 2.0


def estimate_tokens(text: str) -> int:
    """Estimated token count for ``text`` (labelled estimate)."""
    if not text:
        return 0
    return max(1, round(len(text) / _CHARS_PER_TOKEN_ESTIMATE))


@dataclass
class Span:
    """One recorded span in the local trace tree."""

    name: str
    op: str
    span_id: str
    parent_id: Optional[str]
    start_ms: float
    duration_ms: float = 0.0
    status: str = "ok"
    attributes: dict[str, Any] = field(default_factory=dict)
    children: list["Span"] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "op": self.op,
            "span_id": self.span_id,
            "parent_id": self.parent_id,
            "duration_ms": round(self.duration_ms, 3),
            "status": self.status,
            "attributes": self.attributes,
            "children": [c.to_dict() for c in self.children],
        }


class Tracer:
    """Records a span tree locally; mirrors to Sentry if ready.

    Sentry mirroring activates only when ``dsn`` is given (or
    ``SENTRY_DSN`` is set) *and* ``sentry_sdk`` imports cleanly.
    ``sentry_active`` reports which sink(s) are live.
    """

    def __init__(self, dsn: Optional[str] = None) -> None:
        self.roots: list[Span] = []
        self._stack: list[Span] = []
        self._sentry: Any = None
        self._sentry_stack: list[Any] = []
        self.dsn = dsn if dsn is not None else os.environ.get(
            "SENTRY_DSN") or None
        if self.dsn:
            try:
                import sentry_sdk

                try:
                    sentry_sdk.init(
                        dsn=self.dsn, traces_sample_rate=1.0,
                        send_default_pii=False)
                except TypeError:
                    # sentry-sdk 3.x dropped send_default_pii.
                    sentry_sdk.init(
                        dsn=self.dsn, traces_sample_rate=1.0)
                self._sentry = sentry_sdk
            except Exception:
                # Missing SDK / bad DSN: local sink still works.
                self._sentry = None

    @property
    def sentry_active(self) -> bool:
        return self._sentry is not None

    @contextmanager
    def span(self, name: str, op: str,
             attributes: Optional[dict[str, Any]] = None,
             ) -> Iterator[Span]:
        parent = self._stack[-1] if self._stack else None
        current = Span(
            name=name, op=op, span_id=uuid.uuid4().hex[:16],
            parent_id=parent.span_id if parent else None,
            start_ms=time.perf_counter() * 1000.0,
            attributes=dict(attributes or {}))
        if parent is None:
            self.roots.append(current)
        else:
            parent.children.append(current)
        self._stack.append(current)
        sentry_ctx = self._sentry_enter(name, op, current)
        try:
            yield current
        except Exception:
            current.status = "error"
            raise
        finally:
            current.duration_ms = (
                time.perf_counter() * 1000.0 - current.start_ms)
            self._stack.pop()
            self._sentry_exit(sentry_ctx, current)

    def _sentry_enter(self, name: str, op: str,
                      span: Span) -> Any:
        if self._sentry is None:
            return None
        try:
            if hasattr(self._sentry, "start_transaction"):
                # sentry-sdk 2.x: transaction + child spans.
                if not self._sentry_stack:
                    ctx = self._sentry.start_transaction(
                        op=op, name=name)
                else:
                    ctx = self._sentry.start_span(
                        op=op, name=name)
            else:
                # sentry-sdk 3.x: one start_span API; the op
                # travels as the ``sentry.op`` attribute.  This
                # is the shape Sentry Agent Tracing aggregates
                # (gen_ai.* span attributes, incl. token usage);
                # 2.x set_data values were not counted.
                ctx = self._sentry.start_span(
                    name=name,
                    attributes={"sentry.op": op})
            entered = ctx.__enter__()
            self._sentry_stack.append(ctx)
            return entered
        except Exception:
            return None

    def _sentry_exit(self, entered: Any, span: Span) -> None:
        if self._sentry is None or entered is None:
            return
        try:
            attrs = {
                k: v for k, v in span.attributes.items()
                if isinstance(v, (str, int, float, bool))}
            if hasattr(entered, "set_attributes"):
                entered.set_attributes(attrs)
            elif hasattr(entered, "set_attribute"):
                for key, value in attrs.items():
                    entered.set_attribute(key, value)
            else:
                for key, value in attrs.items():
                    entered.set_data(key, value)
            entered.set_status(
                "ok" if span.status == "ok" else "internal_error")
        except Exception:
            pass
        try:
            ctx = self._sentry_stack.pop()
            ctx.__exit__(None, None, None)
        except Exception:
            pass

    def to_json(self) -> str:
        return json.dumps(
            [r.to_dict() for r in self.roots],
            ensure_ascii=False, indent=2)

    def render_tree(self) -> str:
        lines: list[str] = []

        def walk(span: Span, depth: int) -> None:
            attrs = " ".join(
                f"{k}={v}" for k, v in span.attributes.items())
            lines.append(
                f"{'  ' * depth}{span.op} {span.name} "
                f"[{span.duration_ms:.2f}ms {span.status}]"
                + (f" {attrs}" if attrs else ""))
            for child in span.children:
                walk(child, depth + 1)

        for root in self.roots:
            walk(root, 0)
        return "\n".join(lines)


@dataclass
class AgentRunResult:
    """Outcome of one traced HARU audit-agent run."""

    scenario: str
    gate_decision: str
    gate_without_independent: str
    independent_decision: str
    admitted: bool
    claim_kinds: tuple[str, ...]
    verdict_status: Optional[str]
    verdict_accepted: Optional[bool]


def _decision_without(checks: Any, exclude: str) -> str:
    """Gate decision if one named check were absent.

    Shows what the gate would have decided without the
    independent checker -- i.e. the false PASS it prevents.
    """
    statuses = {c.status for c in checks if c.name != exclude}
    for decision in ("FAIL", "HOLD", "UNVERIFIED"):
        if decision in statuses:
            return decision
    return "PASS"


def run_audit_agent(
        tracer: Tracer, scenario: str, text: str,
        memory: HaruMemory,
        hypothesis: Optional[str] = None,
        source_id: str = "demo") -> AgentRunResult:
    """Run one HARU audit-agent pass under a trace.

    Steps, each a span: model call (language analysis), tool
    calls for structure, gate, independent checker, memory
    admission, and optional hypothesis verification.
    """
    with tracer.span(
            f"haru-audit-agent:{scenario}",
            "gen_ai.invoke_agent",
            {"gen_ai.operation.name": "invoke_agent",
             "gen_ai.agent.name": "haru-audit-agent",
             "scenario": scenario}) as run:
        input_tokens = estimate_tokens(text)
        with tracer.span(
                "haru-language analyze", "gen_ai.chat",
                {"gen_ai.operation.name": "chat",
                 "gen_ai.provider.name": "haru",
                 "gen_ai.request.model": "haru-language",
                 "gen_ai.response.model": "haru-language",
                 "gen_ai.usage.input_tokens": input_tokens,
                 "haru.tokens_estimated": True,
                 "haru.model_note":
                     "cue grammar, no API call; tokens estimated",
                 "input_chars": len(text)}) as model_span:
            result = analyze(text)
            kinds = tuple(c.kind for c in result.claims)
            output_tokens = estimate_tokens(" ".join(kinds))
            model_span.attributes.update({
                "claims": len(result.claims),
                "claim_kinds": ",".join(kinds),
                "evidence_ids": len(
                    {c.evidence_id for c in result.claims}),
                "gen_ai.usage.output_tokens": output_tokens,
                "gen_ai.usage.total_tokens":
                    input_tokens + output_tokens,
            })

        with tracer.span(
                "organize", "gen_ai.execute_tool",
                {"gen_ai.operation.name": "execute_tool",
                 "gen_ai.tool.name": "haru_structure.organize"}
                ) as tool_span:
            structure = organize(result)
            tool_span.attributes.update({
                "entities": len(structure.entities),
                "ambiguities": len(structure.ambiguity_registry),
                "duplicate_groups": len(structure.duplicate_groups),
            })

        with tracer.span(
                "validation gate", "gen_ai.execute_tool",
                {"gen_ai.operation.name": "execute_tool",
                 "gen_ai.tool.name": "haru_gate.gate_observation"}
                ) as gate_span:
            report = gate_observation(
                text, result=result, structure=structure,
                provenance=Provenance(source_id=source_id))
            gate_span.attributes.update({
                "gate_decision": report.decision,
                "checks": len(report.checks),
                "gate_without_independent_checker":
                    _decision_without(
                        report.checks, "independent_checker"),
            })

        with tracer.span(
                "independent checker", "gen_ai.execute_tool",
                {"gen_ai.operation.name": "execute_tool",
                 "gen_ai.tool.name":
                 "haru_independent.validate_independent"}
                ) as ind_span:
            independent = validate_independent(text, result)
            failed = [c.name for c in independent.checks
                      if c.status == "FAIL"]
            ind_span.attributes.update({
                "independent_decision": independent.decision,
                "failed_checks": ",".join(failed) or "none",
            })
            if independent.decision == "FAIL":
                ind_span.status = "error"

        with tracer.span(
                "memory admit", "gen_ai.execute_tool",
                {"gen_ai.operation.name": "execute_tool",
                 "gen_ai.tool.name": "haru_gate.admit_to_memory"}
                ) as admit_span:
            admit_report = admit_to_memory(
                memory, text, result=result, structure=structure,
                source_id=source_id)
            admit_span.attributes.update({
                "admitted": admit_report.admitted,
                "gate_decision": admit_report.decision,
                "memory_records": memory.stats()["records"],
                "dependency_roots":
                    memory.stats()["dependency_roots"],
            })

        verdict_status: Optional[str] = None
        verdict_accepted: Optional[bool] = None
        if hypothesis is not None:
            with tracer.span(
                    "verify hypothesis", "gen_ai.execute_tool",
                    {"gen_ai.operation.name": "execute_tool",
                 "gen_ai.tool.name": "haru_reason.verify"}
                    ) as verify_span:
                verdict = verify(hypothesis, [
                    Observation(
                        text, Provenance(source_id=source_id))])
                verdict_status = verdict.status
                verdict_accepted = verdict.accepted
                verify_span.attributes.update({
                    "verdict_status": verdict.status,
                    "accepted": verdict.accepted,
                    "independent_support_count":
                        verdict.independent_support_count,
                    "support_roots": len(verdict.support_roots),
                    "causal_claim": verdict.causal_claim,
                })

        run.attributes.update({
            "gate_decision": report.decision,
            "independent_decision": independent.decision,
            "admitted": admit_report.admitted,
        })
        return AgentRunResult(
            scenario=scenario,
            gate_decision=report.decision,
            gate_without_independent=_decision_without(
                report.checks, "independent_checker"),
            independent_decision=independent.decision,
            admitted=admit_report.admitted,
            claim_kinds=kinds,
            verdict_status=verdict_status,
            verdict_accepted=verdict_accepted)


SCENARIOS: tuple[tuple[str, str, Optional[str]], ...] = (
    # Invented example sentences only; no sealed content.
    ("clean-fact", "猫は動物だ。", "猫は動物だ。"),
    ("hearsay-false-pass", "明日は雨だとの噂だ。", None),
    ("held-modality", "彼は来るかもしれない。", None),
)


def run_demo(tracer: Optional[Tracer] = None) -> Tracer:
    """Run the three demo scenarios; return the tracer."""
    tracer = tracer if tracer is not None else Tracer()
    memory = HaruMemory()
    for scenario, text, hypothesis in SCENARIOS:
        run_audit_agent(
            tracer, scenario, text, memory,
            hypothesis=hypothesis)
    return tracer
