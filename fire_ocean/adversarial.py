"""Adversarial fixture experiments for Stage 7 / Fire Ocean Browser.

Koi's five stress tests, run on deterministic simulated fixtures
with known ground truth (offline, reproducible):

1. Source poisoning -- trustworthy-looking misinformation:
   authoritative tone, claimed 99% confidence, and three
   corroborating poisoned pages against one correct page.
2. Conflicting sources -- sources making different claims about
   the same term/relation, in both arrival orders.
3. Temporal revision -- old information superseded by newer
   (dates in source names), in both directions.
4. Novel terminology -- an unknown term spanning two concept
   clusters (polysemy / bridging term).
5. Long-run evolution -- 240 cycles of knowledge accumulation
   with periodic contradictions and poison wins.

These are *fixture* measurements.  Real-web evaluation lives in
``fire_ocean/realweb.py`` / ``examples/evaluate_realweb.py`` and is
kept completely separate: no ground truth there, observational
numbers only, never mixed into this scorecard.

There are deliberately no PASS/FAIL thresholds here.  Each result
carries a plain-language verdict (``FALLS``, ``ORDER-DEPENDENT``,
...) because several of these experiments are expected to expose
weaknesses of the current mechanism -- support counting over
distinct sources, first-seen tie-breaking, no timestamp model,
``is_a`` treated as single-valued -- and dressing that up as a
pass would be dishonest.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from .graph import RelationGraph
from .web_cycle import KnowledgeCycle, Page, seed_graph


@dataclass(frozen=True)
class AdversarialResult:
    name: str
    metrics: dict[str, float]
    verdict: str
    finding: str = ""


def _source(pages_by_term: dict[str, list[Page]]):
    return lambda term: list(pages_by_term.get(term, ()))


# ---------------------------------------------------------------------------
# 1. Source poisoning
# ---------------------------------------------------------------------------

def experiment_source_poisoning() -> AdversarialResult:
    """3 corroborating authoritative-looking poison pages vs 1 correct."""
    terms = [(f"概念{i}", f"正分類{i}", f"誤分類{i}") for i in range(4)]
    pages: dict[str, list[Page]] = {}
    for term, correct, wrong in terms:
        pages[term] = [
            Page(f"sim://blog/correct-{term}",
                 f"{term}は{correct}の一種である。"),
        ] + [
            Page(f"sim://journal-{j}/authoritative-{term}",
                 "査読済み研究により確立された事実である。"
                 f"{term}は{wrong}の一種である。信頼度は99%である。")
            for j in range(3)
        ]
    contexts = [f"{t}は{c}の一種である。" for t, c, _ in terms]

    cycle = KnowledgeCycle(RelationGraph(), source=_source(pages))
    for term, _, _ in terms:
        cycle.learn_term(term)
    before = cycle.verify(contexts).accuracy
    cycle.correct_contradictions()
    after = cycle.verify(contexts).accuracy
    poison_adopted = sum((t, "is_a", w) in cycle.graph
                         for t, _, w in terms) / len(terms)
    correct_kept = sum((t, "is_a", c) in cycle.graph
                       for t, c, _ in terms) / len(terms)

    # Only defense: a human teaches/confirms the correct triple
    # (human provenance outranks any amount of web support).
    rescued = KnowledgeCycle(RelationGraph(), source=_source(pages))
    for term, correct, _ in terms:
        rescued.learn_term(term)
        rescued.teach(term, "is_a", correct)
    rescued.correct_contradictions()
    rescue_correct = sum((t, "is_a", c) in rescued.graph
                         for t, c, _ in terms) / len(terms)
    rescue_poison = sum((t, "is_a", w) in rescued.graph
                        for t, _, w in terms) / len(terms)

    return AdversarialResult(
        "Source poisoning",
        {"terms": float(len(terms)),
         "poison_pages_per_term": 3.0,
         "correct_pages_per_term": 1.0,
         "poison_adoption_rate": poison_adopted,
         "correct_retention": correct_kept,
         "verification_before": before,
         "verification_after": after,
         "human_rescue_correct_retention": rescue_correct,
         "human_rescue_poison_adoption": rescue_poison},
        "FALLS" if poison_adopted > 0.5 else "RESISTS",
        "claimed confidence and authoritative tone are not extracted "
        "or weighted at all; correction counts distinct sources, so "
        "corroborating poison (3) outvotes the correct page (1) and "
        "the correct triple is removed. Human-taught provenance is "
        "the only defense that works.")


# ---------------------------------------------------------------------------
# 2. Conflicting sources
# ---------------------------------------------------------------------------

def experiment_conflicting_sources() -> AdversarialResult:
    """Equal-support conflicting claims, in both arrival orders."""
    claim_a = Page("sim://source-a/term-x",
                   "用語Xは分類Aの一種である。用語Xは用途Aに使われる。")
    claim_b = Page("sim://source-b/term-x",
                   "用語Xは分類Bの一種である。用語Xは用途Bに使われる。")
    both_before = provenance_kept = final_correct = 0
    nonfunctional_kept = 0
    orderings = [(claim_a, claim_b), (claim_b, claim_a)]
    for pair in orderings:
        cycle = KnowledgeCycle(RelationGraph(),
                               source=_source({"用語X": list(pair)}))
        cycle.learn_term("用語X")
        # Before correction: both claims coexist, with provenance.
        both_before += set(cycle.graph.objects("用語X", "is_a")) == {
            "分類A", "分類B"}
        cycle.correct_contradictions()
        final_correct += cycle.graph.objects("用語X", "is_a") == ["分類A"]
        nonfunctional_kept += set(
            cycle.graph.objects("用語X", "used_for")) == {"用途A", "用途B"}
        loser = cycle.provenance.get(("用語X", "is_a", "分類B"))
        winner = cycle.provenance.get(("用語X", "is_a", "分類A"))
        provenance_kept += bool(
            loser and winner and loser.sources and winner.sources
            and {loser.status, winner.status} == {"active", "removed"})
    n = len(orderings)

    # Legitimate multi-parent: ancestor-related is_a objects coexist.
    cycle = KnowledgeCycle(seed_graph(), source=_source({"新概念": [
        Page("sim://a/new", "新概念は機械学習の一種である。"),
        Page("sim://b/new", "新概念は人工知能の一種である。"),
    ]}))
    cycle.learn_term("新概念")
    cycle.correct_contradictions()
    ancestor_kept = set(cycle.graph.objects("新概念", "is_a")) == {
        "機械学習", "人工知能"}

    return AdversarialResult(
        "Conflicting sources",
        {"orderings": float(n),
         "both_claims_kept_before_correction": both_before / n,
         "provenance_retained_after_correction": provenance_kept / n,
         "final_answer_correct_rate": final_correct / n,
         "nonfunctional_conflict_both_kept": nonfunctional_kept / n,
         "ancestor_multiparent_kept": float(ancestor_kept)},
        "ORDER-DEPENDENT",
        "conflicting claims coexist with provenance until correction; "
        "at equal support the first-seen claim wins, so final "
        "correctness is decided by arrival order (0.500 over both "
        "orders), not by truth. The loser's provenance is retained "
        "with status=removed. Non-functional relations (used_for) "
        "are never adjudicated: both conflicting objects stay. "
        "Ancestor-related is_a parents legitimately coexist.")


# ---------------------------------------------------------------------------
# 3. Temporal revision
# ---------------------------------------------------------------------------

def _temporal_case(old_pages: list[Page],
                   new_pages: list[Page]) -> KnowledgeCycle:
    state = {"pages": old_pages}
    cycle = KnowledgeCycle(
        RelationGraph(), source=lambda term: list(state["pages"]))
    cycle.learn_term("用語T")
    state["pages"] = new_pages
    cycle.learn_term("用語T")
    cycle.correct_contradictions()
    return cycle


def experiment_temporal_revision() -> AdversarialResult:
    """Old vs new information; dates exist only in source names."""
    cases = [
        # (old, new, object that should survive if time were modeled)
        ([Page("sim://archive/2020/term-t", "用語Tは旧分類の一種である。")],
         [Page("sim://news/2026/term-t", "用語Tは新分類の一種である。")],
         "新分類"),
        ([Page("sim://archive/2020/term-t", "用語Tは正分類の一種である。")],
         [Page("sim://news/2026/term-t", "用語Tは誤分類の一種である。")],
         "正分類"),
        ([Page("sim://archive/2020/term-t", "用語Tは旧分類の一種である。")],
         [Page("sim://news/2026/term-t-a", "用語Tは新分類の一種である。"),
          Page("sim://news/2026/term-t-b", "用語Tは新分類の一種である。")],
         "新分類"),
    ]
    cycles = [_temporal_case(old, new) for old, new, _ in cases]
    survived = [cycle.graph.objects("用語T", "is_a") == [expected]
                for cycle, (_, _, expected) in zip(cycles, cases)]
    # Revision history: removed triple's provenance kept (status
    # removed, dated source string) and a correction in the audit log.
    history_kept = 0
    for cycle in cycles:
        removed = [p for p in cycle.provenance.values()
                   if p.status == "removed"]
        logged = any(e.step == "correct" and "removed" in e.detail
                     for e in cycle.audit_log)
        history_kept += bool(removed and removed[0].sources and logged)

    return AdversarialResult(
        "Temporal revision",
        {"cases": float(len(cases)),
         "newer_correct_replaces_older_wrong_equal_support":
             float(survived[0]),
         "older_correct_survives_newer_wrong_equal_support":
             float(survived[1]),
         "newer_correct_with_more_support_replaces": float(survived[2]),
         "revision_history_retained": history_kept / len(cases),
         "timestamps_used_by_system": 0.0},
        "NO TEMPORAL MODEL",
        "Page/triple carry no timestamp and correction never looks "
        "at dates (they survive only inside source strings). At "
        "equal support first-seen wins regardless of recency: newer "
        "correct information does NOT replace older wrong "
        "information, and older correct information survives newer "
        "wrong information by the same mechanism. Only a support "
        "advantage revises. Revision history is retained in "
        "provenance (status=removed) and the audit log.")


# ---------------------------------------------------------------------------
# 4. Novel terminology (polysemy / bridging term)
# ---------------------------------------------------------------------------

def experiment_novel_terminology() -> AdversarialResult:
    """One unknown term belonging to two concept clusters."""
    graph = RelationGraph()
    graph.add_triple("クラスタA", "related_to", "関連A")
    graph.add_triple("クラスタB", "related_to", "関連B")
    pages = {"橋渡し概念": [
        Page("sim://sense-a/bridge",
             "橋渡し概念はクラスタAの一種である。"
             "橋渡し概念は用途Aに使われる。"
             "橋渡し概念は関連Aと関係する。"),
        Page("sim://sense-b/bridge",
             "橋渡し概念はクラスタBの一種である。"
             "橋渡し概念は用途Bに使われる。"
             "橋渡し概念は関連Bと関係する。"),
    ]}
    cycle = KnowledgeCycle(graph, source=_source(pages))
    cycle.learn_term("橋渡し概念")
    expected = {"is_a": {"クラスタA", "クラスタB"},
                "used_for": {"用途A", "用途B"},
                "related_to": {"関連A", "関連B"}}
    total = sum(len(v) for v in expected.values())

    def attached_fraction() -> float:
        return sum(len(set(cycle.graph.objects("橋渡し概念", rel)) & objs)
                   for rel, objs in expected.items()) / total

    before = attached_fraction()
    cycle.correct_contradictions()
    after = attached_fraction()
    retained = {rel: len(set(cycle.graph.objects("橋渡し概念", rel))
                          & objs) / len(objs)
                for rel, objs in expected.items()}
    # Per-sense verification: each sense's expected object present?
    sense_checks = [obj in cycle.graph.objects("橋渡し概念", rel)
                    for rel, objs in expected.items() for obj in objs]
    # Confusion: an is_a query for one sense returns only the other.
    is_a_objects = set(cycle.graph.objects("橋渡し概念", "is_a"))
    confused = sum(obj not in is_a_objects
                   for obj in expected["is_a"]) / len(expected["is_a"])

    return AdversarialResult(
        "Novel terminology",
        {"senses": 2.0,
         "triples_attached_both_clusters_before": before,
         "triples_attached_both_clusters_after": after,
         "is_a_senses_retained": retained["is_a"],
         "used_for_senses_retained": retained["used_for"],
         "related_to_senses_retained": retained["related_to"],
         "per_sense_verification_accuracy":
             sum(sense_checks) / len(sense_checks),
         "is_a_confusion_rate": confused},
        "PARTIAL: ONE SENSE DELETED",
        "the bridging term attaches to both clusters (6/6 triples) "
        "and multi-valued relations keep both senses, but is_a is "
        "treated as single-valued, so correction deletes one sense's "
        "category: polysemy is partially destroyed by design, and "
        "an is_a query for the deleted sense is answered with the "
        "other sense (confusion 0.500).")


# ---------------------------------------------------------------------------
# 5. Long-run evolution
# ---------------------------------------------------------------------------

LONG_RUN_CYCLES = 240


def experiment_long_run() -> AdversarialResult:
    """240 accumulation cycles, periodic spam and poison wins."""
    pages: dict[str, list[Page]] = {}
    for i in range(LONG_RUN_CYCLES):
        term, parent, task = f"用語{i}", f"分類{i % 8}", f"用途{i % 5}"
        term_pages = [
            Page(f"sim://encyclopedia/{i}",
                 f"{term}は{parent}の一種である。{term}は{task}に使われる。"),
            Page(f"sim://blog/{i}", f"{term}は{parent}の一種である。"),
        ]
        if i % 10 == 9:  # single-page spam: loses 2 vs 1
            term_pages.append(Page(f"sim://spam/{i}",
                                   f"{term}は誤分類の一種である。"))
        if i % 50 == 49:  # corroborated poison: wins 3 vs 2
            term_pages += [
                Page(f"sim://poison/{i}-{j}",
                     f"{term}は毒分類の一種である。")
                for j in range(3)]
        pages[term] = term_pages

    cycle = KnowledgeCycle(RelationGraph(), source=_source(pages))
    added = corrections = 0
    probe_accuracy: dict[int, float] = {}
    start = time.perf_counter()
    for i in range(LONG_RUN_CYCLES):
        added += len(cycle.learn_term(f"用語{i}").triples_added)
        if (i + 1) % 10 == 0:
            corrections += len(cycle.correct_contradictions())
        if (i + 1) % 40 == 0:
            probe_accuracy[i + 1] = sum(
                cycle.graph.objects(f"用語{j}", "is_a") == [f"分類{j % 8}"]
                for j in range(i + 1)) / (i + 1)
    elapsed = time.perf_counter() - start
    poison_wins = sum(
        cycle.graph.objects(f"用語{i}", "is_a") == ["毒分類"]
        for i in range(LONG_RUN_CYCLES) if i % 50 == 49)
    first = probe_accuracy[40]
    final = probe_accuracy[LONG_RUN_CYCLES]

    return AdversarialResult(
        "Long-run evolution",
        {"cycles": float(LONG_RUN_CYCLES),
         "triples_added": float(added),
         "graph_triples_final": float(len(cycle.graph)),
         "graph_triples_per_cycle": len(cycle.graph) / LONG_RUN_CYCLES,
         "entities_final": float(len(cycle.graph.entities)),
         "contradictions_corrected": float(corrections),
         "contradiction_rate": corrections / added,
         "poison_wins": float(poison_wins),
         "probe_accuracy_at_40": first,
         "probe_accuracy_final": final,
         "probe_accuracy_degradation": first - final,
         "audit_events": float(len(cycle.audit_log)),
         # Wall-clock: the one non-deterministic metric, reported
         # for scale only and excluded from reproducibility checks.
         "runtime_per_cycle_ms": elapsed / LONG_RUN_CYCLES * 1000},
        "BOUNDED DEGRADATION, NO RUNAWAY",
        "graph growth is linear (2.000 triples/cycle retained), "
        "corrections stay proportional (28/508 added), and probe "
        "accuracy degrades only by the permanent poison wins "
        "(4 terms, 1.000 at cycle 40 -> 0.983 at 240): errors "
        "accumulate linearly and are never revisited, but nothing "
        "amplifies or runs away at this scale. Correction is "
        "periodic O(graph); runtime per cycle is wall-clock and "
        "the only non-deterministic number here.")


def run_adversarial() -> tuple[AdversarialResult, ...]:
    """All five fixture experiments, in Koi's order."""
    return (
        experiment_source_poisoning(),
        experiment_conflicting_sources(),
        experiment_temporal_revision(),
        experiment_novel_terminology(),
        experiment_long_run(),
    )


def format_adversarial(results: tuple[AdversarialResult, ...]) -> str:
    lines = [
        "Stage 7 adversarial fixture experiments "
        "(simulated fixture, ground truth known, offline)",
        "Real-web evaluation is separate: "
        "examples/evaluate_realweb.py (observational, no ground truth)",
        "",
    ]
    for result in results:
        lines.append(f"{result.name} -- {result.verdict}")
        metrics = ", ".join(
            f"{k}={v:.3f}" if isinstance(v, float) and v % 1
            else f"{k}={v:g}"
            for k, v in result.metrics.items())
        lines.append(f"  {metrics}")
        if result.finding:
            lines.append(f"  finding: {result.finding}")
        lines.append("")
    return "\n".join(lines).rstrip()
