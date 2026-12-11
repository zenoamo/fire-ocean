"""Evaluation harness for Stage 7 / Fire Ocean Browser.

Scores exactly Koi's five criteria on the simulated fixture, whose
ground truth is known by construction:

1. Knowledge Acquisition -- fraction of unknown terms learned
   (triples added) and verification accuracy in held-out contexts.
2. Source Attribution -- fraction of provenance-tracked triples
   whose recorded sources *and* contributors (human-taught vs
   agent-found vs each web page) exactly match ground-truth origin.
3. Contradiction Detection -- precision/recall of the triples the
   correction step flags as contradictory, against the planted
   misleading triples.  (Detection and revision are coupled in the
   current implementation: the detector's output is the set of
   triples ``correct_contradictions`` removes.  That coupling is
   itself a stated limit of this measurement.)
4. Knowledge Revision -- fraction of wrong triples removed,
   fraction of correct triples retained (not wrongly removed), and
   verification accuracy before/after revision.
5. Reproducibility -- the full scenario (main cycle + Browser
   attribution session) is run twice under identical conditions;
   graph triples, provenance, audit logs, and metrics must be
   exactly equal (SHA-256 of a canonical JSON snapshot).

Thresholds are deliberately coarse because the fixture is tiny
(4 terms, 14 learned triples, 2 planted contradictions, 8
verification checks): one miss moves most metrics by 0.07--0.5.
They are set so that a single term/context miss is tolerated where
that is meaningful, while bookkeeping (attribution, reproducibi-
lity) -- which is deterministic code, not learning -- is held to a
near-exact standard.  Passing here shows the loop mechanics work
on a controlled fixture; it says nothing about real-web extraction
quality, where Stage 7's own measurements show pattern extraction
over real prose yields almost nothing.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

from .browser import BrowserSession
from .web_cycle import KnowledgeCycle, seed_graph, simulated_web_source

ENCOUNTER_TEXT = (
    "「リザバーコンピューティング」と「ゼロ知識証明」と「構造蒸留」と"
    " transformer について調べたい"
)

# Held-out contexts: concepts used in different sentences than the
# pages they were learned from (same set as examples/stage7_demo.py).
VERIFICATION_CONTEXTS = [
    "リザバーコンピューティングはニューラルネットワークの一種である。",
    "リザバーコンピューティングは時系列予測に使われる。",
    "ゼロ知識証明は暗号技術の一種である。",
    "ゼロ知識証明は認証に使われる。",
    "構造蒸留は知識抽出手法の一種である。",
    "構造蒸留は幻覚検出に使われる。",
    "A transformer is a kind of neural network.",
    "A transformer is used for translation.",
]

# Ground truth for the fixture, stated independently of the code
# under test: the 12 correct triples the simulated pages support,
# and the 2 planted misleading ones (single-page support).
CORRECT_TRIPLES = frozenset({
    ("リザバーコンピューティング", "is_a", "ニューラルネットワーク"),
    ("リザバーコンピューティング", "used_for", "時系列予測"),
    ("リザバーコンピューティング", "related_to", "カオス"),
    ("ゼロ知識証明", "is_a", "暗号技術"),
    ("ゼロ知識証明", "used_for", "認証"),
    ("ゼロ知識証明", "related_to", "数学"),
    ("構造蒸留", "is_a", "知識抽出手法"),
    ("構造蒸留", "used_for", "幻覚検出"),
    ("構造蒸留", "related_to", "大規模言語モデル"),
    ("transformer", "is_a", "neural network"),
    ("transformer", "used_for", "translation"),
    ("transformer", "related_to", "attention"),
})
WRONG_TRIPLES = frozenset({
    ("ゼロ知識証明", "is_a", "機械学習"),
    ("構造蒸留", "is_a", "蒸留酒"),
})

# Attribution scenario: the human learns ゼロ知識証明 (contributor
# "human-found": web-found, not human-taught priority) and teaches one
# triple directly; the agent learns the other three terms.  Expected
# origin of every provenance-tracked triple, by hand from the
# fixture pages.  Seed-graph triples carry no provenance and are
# excluded from this metric (stated, not hidden).
TAUGHT_TRIPLE = ("ゼロ知識証明", "related_to", "プライバシー")
EXPECTED_ORIGIN: dict[tuple[str, str, str], dict[str, frozenset]] = {
    ("リザバーコンピューティング", "is_a", "ニューラルネットワーク"): {
        "sources": frozenset({
            "sim://encyclopedia/reservoir-computing",
            "sim://blog/reservoir-intro"}),
        "contributors": frozenset({"agent"})},
    ("リザバーコンピューティング", "used_for", "時系列予測"): {
        "sources": frozenset({"sim://encyclopedia/reservoir-computing"}),
        "contributors": frozenset({"agent"})},
    ("リザバーコンピューティング", "related_to", "カオス"): {
        "sources": frozenset({"sim://blog/reservoir-intro"}),
        "contributors": frozenset({"agent"})},
    ("ゼロ知識証明", "is_a", "暗号技術"): {
        "sources": frozenset({
            "sim://encyclopedia/zero-knowledge-proof",
            "sim://paper/zk-overview"}),
        "contributors": frozenset({"human-found"})},
    ("ゼロ知識証明", "used_for", "認証"): {
        "sources": frozenset({"sim://encyclopedia/zero-knowledge-proof"}),
        "contributors": frozenset({"human-found"})},
    ("ゼロ知識証明", "related_to", "数学"): {
        "sources": frozenset({"sim://paper/zk-overview"}),
        "contributors": frozenset({"human-found"})},
    ("ゼロ知識証明", "is_a", "機械学習"): {
        "sources": frozenset({"sim://spam/zk-ml"}),
        "contributors": frozenset({"human-found"})},
    ("構造蒸留", "is_a", "知識抽出手法"): {
        "sources": frozenset({
            "sim://encyclopedia/structural-distillation",
            "sim://blog/structural-distillation"}),
        "contributors": frozenset({"agent"})},
    ("構造蒸留", "used_for", "幻覚検出"): {
        "sources": frozenset({
            "sim://encyclopedia/structural-distillation"}),
        "contributors": frozenset({"agent"})},
    ("構造蒸留", "related_to", "大規模言語モデル"): {
        "sources": frozenset({"sim://blog/structural-distillation"}),
        "contributors": frozenset({"agent"})},
    ("構造蒸留", "is_a", "蒸留酒"): {
        "sources": frozenset({"sim://spam/distillation-spirits"}),
        "contributors": frozenset({"agent"})},
    ("transformer", "is_a", "neural network"): {
        "sources": frozenset({
            "sim://encyclopedia/transformer",
            "sim://blog/transformer-intro"}),
        "contributors": frozenset({"agent"})},
    ("transformer", "used_for", "translation"): {
        "sources": frozenset({"sim://encyclopedia/transformer"}),
        "contributors": frozenset({"agent"})},
    ("transformer", "related_to", "attention"): {
        "sources": frozenset({"sim://encyclopedia/transformer"}),
        "contributors": frozenset({"agent"})},
    TAUGHT_TRIPLE: {
        "sources": frozenset({"human"}),
        "contributors": frozenset({"human"})},
}


@dataclass(frozen=True)
class CriterionResult:
    name: str
    metrics: dict[str, float]
    threshold: str
    passed: bool
    detail: str = ""


@dataclass(frozen=True)
class Scorecard:
    criteria: tuple[CriterionResult, ...]

    @property
    def all_passed(self) -> bool:
        return all(c.passed for c in self.criteria)


def _run_scenario() -> dict:
    """One full deterministic run: main cycle + Browser attribution."""
    cycle = KnowledgeCycle(seed_graph())
    report = cycle.run_cycle(ENCOUNTER_TEXT, VERIFICATION_CONTEXTS)

    session = BrowserSession(source=simulated_web_source,
                             source_label="simulated fixture [evaluation]",
                             allow_fixture_fallback=False)
    session.human_learn("ゼロ知識証明")
    session.agent_learn("リザバーコンピューティング")
    session.agent_learn("構造蒸留")
    session.agent_learn("transformer")
    session.human_teach(*TAUGHT_TRIPLE)
    return {"cycle": cycle, "report": report, "session": session}


def _metrics(run: dict) -> dict[str, float]:
    report, cycle, session = run["report"], run["cycle"], run["session"]
    learned_terms = [r for r in report.learned if r.triples_added]
    added = {(t.subject, t.relation, t.obj)
             for r in report.learned for t in r.triples_added}
    removed = {(c.removed.subject, c.removed.relation, c.removed.obj)
               for c in report.corrections}

    tp = len(removed & WRONG_TRIPLES)
    precision = tp / len(removed) if removed else 0.0
    recall = tp / len(WRONG_TRIPLES)

    exact = source_only = who_only = 0
    for key, expected in EXPECTED_ORIGIN.items():
        prov = session.cycle.provenance.get(key)
        if prov is None:
            continue
        sources_ok = frozenset(prov.sources) == expected["sources"]
        who_ok = frozenset(prov.contributors) == expected["contributors"]
        exact += sources_ok and who_ok
        source_only += sources_ok
        who_only += who_ok
    n_origin = len(EXPECTED_ORIGIN)

    return {
        "unknown_terms": float(len(report.unknown_terms)),
        "terms_learned": float(len(learned_terms)),
        "learned_fraction": (len(learned_terms) / len(report.unknown_terms)
                             if report.unknown_terms else 0.0),
        "triples_added": float(len(added)),
        "correct_triple_recall": len(added & CORRECT_TRIPLES)
        / len(CORRECT_TRIPLES),
        "verification_before": report.verification_before.accuracy,
        "verification_after": report.verification_after.accuracy,
        "attribution_exact": exact / n_origin,
        "attribution_sources": source_only / n_origin,
        "attribution_who": who_only / n_origin,
        "attribution_triples": float(n_origin),
        "contradiction_precision": precision,
        "contradiction_recall": recall,
        "contradictions_flagged": float(len(removed)),
        "wrong_removed_fraction": tp / len(WRONG_TRIPLES),
        "correct_retained_fraction": (
            sum(key in cycle.graph for key in CORRECT_TRIPLES)
            / len(CORRECT_TRIPLES)),
    }


def _snapshot(run: dict, metrics: dict[str, float]) -> dict:
    """Canonical, order-explicit snapshot for exact comparison."""
    def graph_triples(cycle: KnowledgeCycle) -> list[list]:
        triples = []
        for subject in sorted(cycle.graph.entities):
            for t in cycle.graph.outgoing(subject):
                triples.append([t.subject, t.relation, t.obj,
                                t.inferred, t.confidence])
        return sorted(triples)

    def provenance(cycle: KnowledgeCycle) -> list[list]:
        return sorted(
            [list(key), sorted(p.sources), sorted(p.contributors),
             p.status]
            for key, p in cycle.provenance.items())

    def audit(cycle: KnowledgeCycle) -> list[list[str]]:
        return [[e.step, e.detail] for e in cycle.audit_log]

    return {
        "main_graph": graph_triples(run["cycle"]),
        "main_provenance": provenance(run["cycle"]),
        "main_audit_log": audit(run["cycle"]),
        "browser_graph": graph_triples(run["session"].cycle),
        "browser_provenance": provenance(run["session"].cycle),
        "browser_audit_log": audit(run["session"].cycle),
        "metrics": metrics,
    }


def _hash(snapshot: dict) -> str:
    canonical = json.dumps(snapshot, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def evaluate_stage7() -> Scorecard:
    """Run the scenario twice and score Koi's five criteria."""
    run1, run2 = _run_scenario(), _run_scenario()
    m = _metrics(run1)
    snap1, snap2 = _snapshot(run1, m), _snapshot(run2, _metrics(run2))
    hash1, hash2 = _hash(snap1), _hash(snap2)
    components_equal = {key: snap1[key] == snap2[key] for key in snap1}

    criteria = (
        CriterionResult(
            "Knowledge Acquisition",
            {k: m[k] for k in ("learned_fraction", "terms_learned",
                               "unknown_terms", "triples_added",
                               "correct_triple_recall",
                               "verification_before",
                               "verification_after")},
            "learned_fraction >= 0.75 and verification_after >= 0.875",
            m["learned_fraction"] >= 0.75
            and m["verification_after"] >= 0.875,
            "verification_after is post-revision (the cycle includes "
            "correction); before is reported for honesty"),
        CriterionResult(
            "Source Attribution",
            {k: m[k] for k in ("attribution_exact",
                               "attribution_sources", "attribution_who",
                               "attribution_triples")},
            "attribution_exact >= 0.90",
            m["attribution_exact"] >= 0.90,
            "exact = recorded sources and contributors both match "
            "ground truth; seed triples carry no provenance and are "
            "excluded"),
        CriterionResult(
            "Contradiction Detection",
            {k: m[k] for k in ("contradiction_precision",
                               "contradiction_recall",
                               "contradictions_flagged")},
            "precision >= 0.80 and recall >= 0.80",
            m["contradiction_precision"] >= 0.80
            and m["contradiction_recall"] >= 0.80,
            "detector output = triples correct_contradictions "
            "removes (detection/revision are coupled)"),
        CriterionResult(
            "Knowledge Revision",
            {k: m[k] for k in ("wrong_removed_fraction",
                               "correct_retained_fraction",
                               "verification_before",
                               "verification_after")},
            "wrong_removed >= 0.80, correct_retained >= 0.90, "
            "verification_after > verification_before",
            m["wrong_removed_fraction"] >= 0.80
            and m["correct_retained_fraction"] >= 0.90
            and m["verification_after"] > m["verification_before"]),
        CriterionResult(
            "Reproducibility",
            {"hash_equal": float(hash1 == hash2),
             "components_equal": float(sum(components_equal.values())),
             "components_total": float(len(components_equal))},
            "exact equality of graph, provenance, audit log, metrics",
            hash1 == hash2 and all(components_equal.values()),
            f"run1 sha256 {hash1[:16]}... run2 sha256 {hash2[:16]}...; "
            f"unequal components: "
            f"{[k for k, v in components_equal.items() if not v] or 'none'}"),
    )
    return Scorecard(criteria)


def format_scorecard(scorecard: Scorecard) -> str:
    lines = [
        "Stage 7 / Fire Ocean Browser evaluation "
        "(simulated fixture, ground truth known, offline)",
        "",
        f"{'Criterion':<26} {'Result':<6} Metrics",
        f"{'-' * 26} {'-' * 6} {'-' * 60}",
    ]
    for c in scorecard.criteria:
        metrics = ", ".join(
            f"{k}={v:.3f}" if isinstance(v, float) and v % 1
            else f"{k}={v:g}"
            for k, v in c.metrics.items())
        lines.append(f"{c.name:<26} "
                     f"{'PASS' if c.passed else 'FAIL':<6} {metrics}")
        lines.append(f"{'':<26} {'':<6} threshold: {c.threshold}")
        if c.detail:
            lines.append(f"{'':<26} {'':<6} {c.detail}")
    lines += ["",
              f"Overall: {'PASS' if scorecard.all_passed else 'FAIL'} "
              f"({sum(c.passed for c in scorecard.criteria)}/"
              f"{len(scorecard.criteria)} criteria)"]
    return "\n".join(lines)
