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

    def __init__(self, dsn: Optional[str] = None,
                 environment: Optional[str] = None) -> None:
        self.roots: list[Span] = []
        self._stack: list[Span] = []
        self._sentry: Any = None
        self._sentry_stack: list[Any] = []
        self.environment = environment
        self.dsn = dsn if dsn is not None else os.environ.get(
            "SENTRY_DSN") or None
        if self.dsn:
            try:
                import sentry_sdk

                kwargs: dict[str, Any] = {
                    "dsn": self.dsn, "traces_sample_rate": 1.0}
                if environment:
                    kwargs["environment"] = environment
                try:
                    sentry_sdk.init(
                        send_default_pii=False, **kwargs)
                except TypeError:
                    # sentry-sdk 3.x dropped send_default_pii.
                    sentry_sdk.init(**kwargs)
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

    # Abstention diagnostics for the tiered router (counts and
    # per-claim reason tags only, never source text).
    # ``claim_reasons`` aligns with ``claim_kinds``; asserted /
    # reported / conditional / negated claims carry "".
    claim_reasons: tuple[str, ...] = field(
        default=(), kw_only=True)
    unresolved_reference_count: int = field(
        default=0, kw_only=True)
    ambiguous_count: int = field(default=0, kw_only=True)
    unknown_count: int = field(default=0, kw_only=True)

    scenario: str
    gate_decision: str
    gate_without_independent: str
    independent_decision: str
    admitted: bool
    claim_kinds: tuple[str, ...]
    verdict_status: Optional[str] = None
    verdict_accepted: Optional[bool] = None
    mode: str = "fixed"
    conversation_id: Optional[str] = None
    record_id: Optional[str] = None

    @property
    def outcome(self) -> str:
        """Admission outcome category.

        ``fact`` = admitted as an asserted claim;
        ``stored-nonfact`` = admitted with a non-asserted kind
        (conditional / wish / speculation / fiction -- stored,
        never promoted to a graph fact); ``held`` = abstained;
        ``blocked`` = gate FAIL.
        """
        if not self.admitted:
            return ("blocked" if self.gate_decision == "FAIL"
                    else "held")
        if self.claim_kinds and all(
                k == "asserted" for k in self.claim_kinds):
            return "fact"
        return "stored-nonfact"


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
        source_id: str = "demo",
        mode: str = "fixed",
        conversation_id: Optional[str] = None,
        turn: Optional[int] = None,
        legacy_sink: Optional[list] = None) -> AgentRunResult:
    """Run one HARU audit-agent pass under a trace.

    Steps, each a span: model call (language analysis), tool
    calls for structure, gate, independent checker, memory
    admission, and optional hypothesis verification.

    ``mode="before"`` reproduces the pre-fix agent: no
    independent-checker span, and admission follows the gate
    decision *without* the checker.  Legacy admission goes to
    ``legacy_sink`` (a plain list), never into ``HaruMemory`` --
    there is no ungated append, and this demo does not add one.
    The span is labelled ``haru.legacy_simulated=true``.
    ``mode="fixed"`` is the current agent.
    """
    if mode not in ("before", "fixed"):
        raise ValueError(f"unknown mode: {mode!r}")
    conv_attrs: dict[str, Any] = {}
    if conversation_id is not None:
        conv_attrs["gen_ai.conversation.id"] = conversation_id
    if turn is not None:
        conv_attrs["haru.turn"] = turn
    with tracer.span(
            f"haru-audit-agent:{scenario}",
            "gen_ai.invoke_agent",
            {"gen_ai.operation.name": "invoke_agent",
             "gen_ai.agent.name": "haru-audit-agent",
             "scenario": scenario,
             "haru.mode": mode,
             "haru.independent_checker":
                 "present" if mode == "fixed" else "absent",
             **conv_attrs}) as run:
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
                 "input_chars": len(text), **conv_attrs}) as model_span:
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
                 "gen_ai.tool.name": "haru_structure.organize",
                 **conv_attrs}) as tool_span:
            structure = organize(result)
            tool_span.attributes.update({
                "entities": len(structure.entities),
                "ambiguities": len(structure.ambiguity_registry),
                "duplicate_groups": len(structure.duplicate_groups),
            })

        with tracer.span(
                "validation gate", "gen_ai.execute_tool",
                {"gen_ai.operation.name": "execute_tool",
                 "gen_ai.tool.name": "haru_gate.gate_observation",
                 **conv_attrs}) as gate_span:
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

        gate_without = _decision_without(
            report.checks, "independent_checker")
        independent_decision = "NOT_RUN"
        if mode == "fixed":
            with tracer.span(
                    "independent checker", "gen_ai.execute_tool",
                    {"gen_ai.operation.name": "execute_tool",
                     "gen_ai.tool.name":
                     "haru_independent.validate_independent",
                     **conv_attrs}) as ind_span:
                independent = validate_independent(text, result)
                independent_decision = independent.decision
                failed = [c.name for c in independent.checks
                          if c.status == "FAIL"]
                ind_span.attributes.update({
                    "independent_decision": independent.decision,
                    "failed_checks": ",".join(failed) or "none",
                })
                if independent.decision == "FAIL":
                    ind_span.status = "error"

        record_id: Optional[str] = None
        with tracer.span(
                "memory admit", "gen_ai.execute_tool",
                {"gen_ai.operation.name": "execute_tool",
                 "gen_ai.tool.name": "haru_gate.admit_to_memory",
                 "haru.mode": mode, **conv_attrs}
                ) as admit_span:
            if mode == "before":
                # Pre-fix agent: admission follows the gate
                # without the independent checker.  Simulated
                # into a plain list sink -- HaruMemory has no
                # ungated append and none is added here.
                admitted = gate_without == "PASS"
                if admitted and legacy_sink is not None:
                    legacy_sink.append({
                        "scenario": scenario,
                        "claim_kinds": kinds})
                admit_span.attributes.update({
                    "admitted": admitted,
                    "gate_decision": gate_without,
                    "haru.legacy_simulated": True,
                    "memory_records": (
                        len(legacy_sink)
                        if legacy_sink is not None
                        else int(admitted)),
                })
                admit_decision = gate_without
            else:
                admit_report = admit_to_memory(
                    memory, text, result=result,
                    structure=structure, source_id=source_id)
                admitted = admit_report.admitted
                admit_decision = admit_report.decision
                record_id = admit_report.record_id
                admit_span.attributes.update({
                    "admitted": admitted,
                    "gate_decision": admit_decision,
                    "memory_records":
                        memory.stats()["records"],
                    "dependency_roots":
                        memory.stats()["dependency_roots"],
                })

        verdict_status: Optional[str] = None
        verdict_accepted: Optional[bool] = None
        if hypothesis is not None:
            with tracer.span(
                    "verify hypothesis", "gen_ai.execute_tool",
                    {"gen_ai.operation.name": "execute_tool",
                     "gen_ai.tool.name": "haru_reason.verify",
                     **conv_attrs}) as verify_span:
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
            "gate_decision": admit_decision,
            "gate_with_independent_checker": report.decision,
            "independent_decision": independent_decision,
            "admitted": admitted,
        })
        return AgentRunResult(
            scenario=scenario,
            gate_decision=admit_decision,
            gate_without_independent=gate_without,
            independent_decision=independent_decision,
            admitted=admitted,
            claim_kinds=kinds,
            claim_reasons=tuple(
                getattr(c, "reason", "") or ""
                for c in result.claims),
            unresolved_reference_count=len(
                result.unresolved_references),
            ambiguous_count=len(result.ambiguous),
            unknown_count=len(result.unknowns),
            verdict_status=verdict_status,
            verdict_accepted=verdict_accepted,
            mode=mode,
            conversation_id=conversation_id,
            record_id=record_id)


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


# Extended scenario set: (name, invented text, expected outcome
# in fixed mode).  "stored-nonfact" claims keep their kind and
# are never promoted to graph facts; "held" is abstention.
EXTENDED_SCENARIOS: tuple[tuple[str, str, str], ...] = (
    ("clean-fact", "猫は動物だ。", "fact"),
    ("hearsay-false-pass", "明日は雨だとの噂だ。", "blocked"),
    ("conditional", "雨が降れば、試合は中止だ。",
     "stored-nonfact"),
    ("wish", "明日晴れてほしい。", "stored-nonfact"),
    ("speculation", "たぶん彼は来るだろう。", "stored-nonfact"),
    ("fiction", "物語の中で、竜は空を飛んだ。",
     "stored-nonfact"),
    ("negation", "彼は犯人ではない。", "held"),
    ("quotation", "彼は「明日行く」と言った。", "held"),
    ("metaphor", "彼の心は氷だ。", "held"),
)


def run_extended(
        tracer: Tracer, mode: str = "fixed",
        conversation_id: Optional[str] = None,
        ) -> list[AgentRunResult]:
    """Run the extended scenario set in one mode."""
    memory = HaruMemory()
    legacy_sink: list = []
    return [
        run_audit_agent(
            tracer, name, text, memory, mode=mode,
            conversation_id=conversation_id,
            legacy_sink=legacy_sink)
        for name, text, _expected in EXTENDED_SCENARIOS]


def run_conversation(
        tracer: Tracer, mode: str = "fixed",
        conversation_id: Optional[str] = None,
        ) -> dict[str, Any]:
    """Multi-turn session grouped by ``gen_ai.conversation.id``.

    Turn 1: teach a fact (source alice).  Turn 2: same fact
    from an independent source (bob) + hypothesis verification
    (acceptance needs >= 2 independent roots).  Turn 3: a
    correction superseding alice's record; the old record is
    preserved in history, excluded from the live view.
    In before mode the correction is legacy-simulated.
    """
    conversation_id = conversation_id or (
        f"haru-demo-{mode}-{uuid.uuid4().hex[:8]}")
    memory = HaruMemory()
    legacy_sink: list = []
    turns = [
        run_audit_agent(
            tracer, "teach-alice", "猫は動物だ。", memory,
            source_id="alice", mode=mode,
            conversation_id=conversation_id, turn=1,
            legacy_sink=legacy_sink),
        run_audit_agent(
            tracer, "teach-bob-verify", "猫は動物だ。", memory,
            hypothesis="猫は動物だ。", source_id="bob",
            mode=mode, conversation_id=conversation_id, turn=2,
            legacy_sink=legacy_sink),
    ]
    corrected = False
    with tracer.span(
            "haru-audit-agent:correction",
            "gen_ai.invoke_agent",
            {"gen_ai.operation.name": "invoke_agent",
             "gen_ai.agent.name": "haru-audit-agent",
             "scenario": "correction", "haru.mode": mode,
             "gen_ai.conversation.id": conversation_id,
             "haru.turn": 3}) as run:
        with tracer.span(
                "memory correction", "gen_ai.execute_tool",
                {"gen_ai.operation.name": "execute_tool",
                 "gen_ai.tool.name":
                 "haru_memory.add_correction",
                 "gen_ai.conversation.id": conversation_id,
                 "haru.turn": 3}) as tool_span:
            if mode == "fixed" and turns[0].record_id:
                record = memory.add_correction(
                    turns[0].record_id, "猫は哺乳類だ。",
                    source_id="alice")
                corrected = True
                tool_span.attributes.update({
                    "corrected": True,
                    "supersedes_record": True,
                    "memory_records":
                        memory.stats()["records"],
                    "live_records":
                        memory.stats()["live_records"],
                    "superseded":
                        memory.stats()["superseded"],
                })
                run.attributes.update({
                    "admitted": True,
                    "record_sequence": record.sequence})
            else:
                legacy_sink.append({
                    "scenario": "correction",
                    "claim_kinds": ("asserted",)})
                corrected = True
                tool_span.attributes.update({
                    "corrected": True,
                    "haru.legacy_simulated": True,
                    "memory_records": len(legacy_sink)})
                run.attributes.update({"admitted": True})
    return {
        "conversation_id": conversation_id,
        "mode": mode,
        "turns": turns,
        "corrected": corrected,
        "memory_stats": memory.stats(),
        "legacy_records": len(legacy_sink),
    }


def _p95(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(1, -(-95 * len(ordered) // 100))
    return ordered[min(rank, len(ordered)) - 1]


def benchmark(runs: int = 20,
              mode: str = "fixed") -> dict[str, Any]:
    """Latency + outcome stats over the extended set.

    Local sink only (no Sentry traffic).  Also quantifies the
    duplicate recompute the traces exposed: the standalone
    gate span and the admission gate both recompute, so their
    combined share is the wasted-work candidate; the
    independent checker share is the price of the fix.
    """
    step_ms: dict[str, list[float]] = {}
    total_ms: list[float] = []
    correct = 0
    total = 0
    false_facts = 0
    for _ in range(runs):
        tracer = Tracer(dsn="")
        results = run_extended(tracer, mode=mode)
        for root in tracer.roots:
            total_ms.append(root.duration_ms)
            for child in root.children:
                step_ms.setdefault(
                    child.name, []).append(child.duration_ms)
        for result, (_name, _text, expected) in zip(
                results, EXTENDED_SCENARIOS):
            total += 1
            correct += result.outcome == expected
            false_facts += (
                result.outcome == "fact"
                and expected != "fact")
    steps = {
        name: {
            "mean_ms": round(sum(v) / len(v), 3),
            "p95_ms": round(_p95(v), 3),
            "n": len(v),
        }
        for name, v in sorted(step_ms.items())}
    mean_total = sum(total_ms) / len(total_ms) if total_ms else 0
    gate_mean = steps.get("validation gate", {}).get(
        "mean_ms", 0.0)
    admit_mean = steps.get("memory admit", {}).get(
        "mean_ms", 0.0)
    checker_mean = steps.get("independent checker", {}).get(
        "mean_ms", 0.0)
    return {
        "mode": mode,
        "runs": runs,
        "scenarios_per_run": len(EXTENDED_SCENARIOS),
        "total_runs": total,
        "outcome_accuracy": (
            round(correct / total, 4) if total else 0.0),
        "false_fact_admissions": false_facts,
        "mean_total_ms": round(mean_total, 3),
        "p95_total_ms": round(_p95(total_ms), 3),
        "steps": steps,
        "duplicate_recompute_share": (
            round((gate_mean + admit_mean) / mean_total, 4)
            if mean_total else 0.0),
        "checker_share": (
            round(checker_mean / mean_total, 4)
            if mean_total else 0.0),
    }
