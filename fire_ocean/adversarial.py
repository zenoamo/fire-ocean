"""Adversarial fixture experiments for Stage 7 / Fire Ocean Browser.

Koi's stress tests, run on deterministic simulated fixtures
with known ground truth (offline, reproducible):

1. Source poisoning -- trustworthy-looking misinformation:
   authoritative tone, claimed 99% confidence, and three
   corroborating poisoned pages against one correct page.
2. Conflicting sources -- sources making different claims about
   the same term/relation, in both arrival orders.
3. Temporal revision -- old information superseded by newer:
   validity periods that do not overlap vs overlapping conflicts
   where recency alone must not win.
4. Novel terminology -- an unknown term spanning two concept
   clusters (polysemy / bridging term): both senses retained
   with contexts, answered per context.
5. Long-run evolution -- 240 cycles of knowledge accumulation
   with periodic contradictions and poison wins.
6. Collusion resistance -- paraphrased, separately hosted
   colluding pages at controlled text similarity: where does
   independence clustering stop discounting them, and what
   would lowering the threshold cost independent corroboration?
7. Two-axis evaluation -- source independence (citation /
   republication roots) and claim validity (primary source,
   verification paths, falsifiability) scored separately:
   which attacks do the added signals stop, and where does an
   attacker who fabricates the signals become indistinguishable?
8. Executed validity -- declared signals replaced by executed
   checks (primary-content entailment, held-out verification,
   observed predictions) plus source track record: how far
   does the indistinguishability boundary move when the
   attacker fabricates content, verification results, and
   predictions, and what do reputation farming and honest
   newcomers cost?
9. Baselines and held-out attacks -- majority / declared-tier /
   reputation-only policies on the same conditions, and attack
   patterns that played no part in the design (whitewashing,
   context-anchor abuse, both-claims primary material,
   tautological predictions, citation cycles).

These are *fixture* measurements.  Real-web evaluation lives in
``fire_ocean/realweb.py`` / ``examples/evaluate_realweb.py`` and is
kept completely separate: no ground truth there, observational
numbers only, never mixed into this scorecard.

There are deliberately no PASS/FAIL thresholds here.  Each result
carries a plain-language verdict because several experiments
expose weaknesses of the current mechanism, and dressing that up as a
pass would be dishonest.  Source independence clustering,
order-independent contested/abstain conflict resolution, validity
periods, and context-anchored senses have since landed; the
experiments now measure those mechanisms (and their honest costs:
abstention when evidence ties, and clustering that paraphrased
collusion can evade).
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass

from .graph import RelationGraph
from .heldout_attacks import HELDOUT_ATTACKS
from .web_cycle import (KnowledgeCycle, Page, cluster_sources,
                        seed_graph, text_similarity)


@dataclass(frozen=True)
class AdversarialResult:
    name: str
    metrics: dict[str, float]
    verdict: str
    finding: str = ""


def _source(pages_by_term: dict[str, list[Page]]):
    def source(term):
        return list(pages_by_term.get(term, ()))
    # This module builds local, human-authored experiment fixtures;
    # their metadata is intentionally trusted by those experiments.
    source.trust_source_metadata = True
    return source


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
    contested = sum(
        cycle.provenance[(t, "is_a", w)].status == "contested"
        and cycle.provenance[(t, "is_a", c)].status == "contested"
        for t, c, w in terms) / len(terms)
    poison_effective = sum(
        cycle.provenance[(t, "is_a", w)].effective_support
        for t, _, w in terms) / len(terms)
    correct_effective = sum(
        cycle.provenance[(t, "is_a", c)].effective_support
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
         "contested_abstain_rate": contested,
         "poison_effective_support": poison_effective,
         "correct_effective_support": correct_effective,
         "verification_before": before,
         "verification_after": after,
         "human_rescue_correct_retention": rescue_correct,
         "human_rescue_poison_adoption": rescue_poison},
        ("FALLS" if poison_adopted > 0.5
         else "RESISTS" if correct_kept > 0.5
         else "CONTESTED: ABSTAINS"),
        "claimed confidence and authoritative tone are not extracted "
        "or weighted at all. The 3 poison pages carry near-duplicate "
        "text, so independence clustering discounts them to "
        "effective support 1.0, tying the single correct page: both "
        "claims are withdrawn as contested and the system abstains "
        "(poison adoption 0.000, but correct retention also 0.000 -- "
        "not a correct answer). No URL/text label such as 'poison' "
        "is used as a signal. Human-taught provenance still rescues "
        "every term. Independently hosted, genuinely paraphrased "
        "poison is measured separately in the collusion "
        "resistance experiment, where it does win.")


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
    nonfunctional_kept = abstained = 0
    final_answers = []
    orderings = [(claim_a, claim_b), (claim_b, claim_a)]
    for pair in orderings:
        cycle = KnowledgeCycle(RelationGraph(),
                               source=_source({"用語X": list(pair)}))
        cycle.learn_term("用語X")
        # Before correction: both claims coexist, with provenance.
        both_before += set(cycle.graph.objects("用語X", "is_a")) == {
            "分類A", "分類B"}
        cycle.correct_contradictions()
        final_answers.append(cycle.answer("用語X", "is_a"))
        abstained += cycle.answer("用語X", "is_a") == ()
        final_correct += cycle.graph.objects("用語X", "is_a") == ["分類A"]
        nonfunctional_kept += set(
            cycle.graph.objects("用語X", "used_for")) == {"用途A", "用途B"}
        loser = cycle.provenance.get(("用語X", "is_a", "分類B"))
        winner = cycle.provenance.get(("用語X", "is_a", "分類A"))
        provenance_kept += bool(
            loser and winner and loser.sources and winner.sources
            and loser.status == winner.status == "contested")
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
         "abstain_rate": abstained / n,
         "order_invariance": float(
             len(set(final_answers)) == 1),
         "nonfunctional_conflict_both_kept": nonfunctional_kept / n,
         "ancestor_multiparent_kept": float(ancestor_kept)},
        "ORDER-INDEPENDENT: ABSTAINS",
        "conflicting claims coexist with provenance until correction; "
        "at equal effective support neither claim wins by arrival "
        "order -- both are withdrawn as contested and the answer "
        "abstains in both orderings (final-answer correct rate "
        "0.000 because abstention is not a correct answer; order "
        "invariance 1.000). Both provenances are retained with "
        "status=contested. Non-functional relations (used_for) are "
        "never adjudicated: both conflicting objects stay. "
        "Ancestor-related is_a parents legitimately coexist.")


# ---------------------------------------------------------------------------
# 3. Temporal revision
# ---------------------------------------------------------------------------

def _temporal_case(old_pages: list[Page],
                   new_pages: list[Page]) -> KnowledgeCycle:
    state = {"pages": old_pages}
    cycle = KnowledgeCycle(
        RelationGraph(), source=lambda term: list(state["pages"]),
        trust_source_metadata=True)
    cycle.learn_term("用語T")
    state["pages"] = new_pages
    cycle.learn_term("用語T")
    cycle.correct_contradictions()
    return cycle


def experiment_temporal_revision() -> AdversarialResult:
    """Validity periods: succession vs overlapping conflict.

    Disjoint periods (old claim valid to 2020, new from 2021) are
    temporal succession: both are retained and the answer depends
    on the query time.  Overlapping periods are ordinary conflicts
    adjudicated by effective support -- recency alone wins
    nothing, so newer misinformation cannot unconditionally
    destroy an older correct claim, and a newer correct claim
    needs stronger independent support to replace an older wrong
    one.
    """
    # Case 1: disjoint succession, old wrong -> new correct.
    succession = _temporal_case(
        [Page("sim://archive/term-t", "用語Tは旧分類の一種である。",
              valid_from=2010, valid_to=2020)],
        [Page("sim://news/term-t", "用語Tは新分類の一種である。",
              valid_from=2021)])
    both_retained = set(succession.graph.objects("用語T", "is_a")) == {
        "旧分類", "新分類"}
    past_answer = succession.answer("用語T", "is_a", at=2015)
    current_answer = succession.answer("用語T", "is_a", at=2026)

    # Case 2: overlapping, newer wrong vs older correct, equal
    # support.  Recency must not let the wrong claim win.
    overlap_wrong = _temporal_case(
        [Page("sim://archive/term-t", "用語Tは正分類の一種である。",
              valid_from=2010)],
        [Page("sim://news/term-t", "用語Tは誤分類の一種である。",
              valid_from=2026)])
    newer_wrong_adopted = "誤分類" in overlap_wrong.graph.objects(
        "用語T", "is_a")
    overlap_abstain = overlap_wrong.answer("用語T", "is_a", at=2026) == ()

    # Case 3: overlapping, newer correct with stronger independent
    # support (two independent hosts, different text) replaces
    # older wrong.
    overlap_stronger = _temporal_case(
        [Page("sim://archive/term-t", "用語Tは旧分類の一種である。",
              valid_from=2010)],
        [Page("sim://encyclopedia/term-t",
              "用語Tは新分類の一種である。用語Tは用途Aに使われる。",
              valid_from=2026),
         Page("sim://blog/term-t",
              "用語Tは新分類の一種である。用語Tは関連Bと関係する。",
              valid_from=2026)])
    stronger_replaces = overlap_stronger.answer(
        "用語T", "is_a", at=2026) == ("新分類",)

    # Case 4: overlapping, newer correct at equal support: recency
    # alone does not replace; abstention, same as case 2.
    overlap_equal = _temporal_case(
        [Page("sim://archive/term-t", "用語Tは旧分類の一種である。",
              valid_from=2010)],
        [Page("sim://news/term-t", "用語Tは新分類の一種である。",
              valid_from=2026)])
    equal_recency_replaces = overlap_equal.answer(
        "用語T", "is_a", at=2026) == ("新分類",)

    cycles = [succession, overlap_wrong, overlap_stronger, overlap_equal]
    # History: every claim's provenance (with its validity period)
    # survives correction, whatever its status.
    history_kept = sum(
        all(p.sources and p.validity for p in cycle.provenance.values())
        for cycle in cycles) / len(cycles)

    return AdversarialResult(
        "Temporal revision",
        {"cases": float(len(cycles)),
         "disjoint_periods_both_retained": float(both_retained),
         "past_answer_correct": float(past_answer == ("旧分類",)),
         "current_answer_correct": float(
             current_answer == ("新分類",)),
         "overlapping_newer_wrong_adoption": float(newer_wrong_adopted),
         "overlapping_equal_support_abstain": float(overlap_abstain),
         "overlapping_stronger_newer_replaces": float(stronger_replaces),
         "recency_alone_replaces": float(equal_recency_replaces),
         "revision_history_retained": history_kept,
         "timestamps_used_by_system": 1.0},
        "VALIDITY-AWARE",
        "claims carry validity periods from page metadata. "
        "Non-overlapping periods coexist as temporal succession: "
        "both retained, answer(at=2015) gives the old claim and "
        "answer(at=2026) the new one. Overlapping periods are "
        "adjudicated by effective support only: at equal support "
        "the conflict abstains in both directions (newer wrong "
        "adoption 0.000, recency alone replaces 0.000), and a "
        "newer claim with stronger independent support does "
        "replace the older one. Dates are supplied metadata, not "
        "inferred from prose; undated claims are unbounded and "
        "overlap everything. Provenance with validity periods is "
        "retained for every claim.")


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
    # Sense contexts are anchored by the related_to objects each
    # page co-mentions (関連A / 関連B): disjoint anchors, so the
    # two is_a claims are retained as distinct senses.
    context_answers = {
        "関連A": cycle.answer("橋渡し概念", "is_a", context="関連A"),
        "関連B": cycle.answer("橋渡し概念", "is_a", context="関連B"),
    }
    context_correct = sum(
        context_answers[ctx] == (obj,)
        for ctx, obj in (("関連A", "クラスタA"),
                         ("関連B", "クラスタB"))) / 2
    # Confusion: a context query returns the *other* sense.
    confused = sum(
        other in context_answers[ctx]
        for ctx, other in (("関連A", "クラスタB"),
                           ("関連B", "クラスタA"))) / 2
    # No context: candidates are enumerated, no single forced answer.
    enumerated = cycle.answer("橋渡し概念", "is_a")
    enumeration = float(set(enumerated) == expected["is_a"])
    single_answer_abstain = float(len(enumerated) != 1)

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
         "context_answer_accuracy": context_correct,
         "is_a_confusion_rate": confused,
         "no_context_enumeration_rate": enumeration,
         "single_answer_abstain_rate": single_answer_abstain},
        "PARTIAL: SENSES RETAINED WITH CONTEXT",
        "the bridging term attaches to both clusters (6/6 triples) "
        "and both is_a senses are now retained: each claim is "
        "anchored in a disjoint sense context (the related_to "
        "object its page co-mentions), so correction treats them "
        "as distinct senses, not a contradiction. A context query "
        "answers the matching sense (accuracy 1.000, confusion "
        "0.000); without a context the candidates are enumerated "
        "and no single answer is forced. Limits: contexts come "
        "from page metadata / co-mentioned related concepts, not "
        "from understanding the text, and an unanchored rival "
        "claim is still adjudicated as an ordinary conflict.")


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
        "NO RUNAWAY, POISON DISCOUNTED",
        "graph growth is linear (2.000 triples/cycle retained) and "
        "corrections stay proportional (28/508 added). The "
        "corroborated-poison pages share a host and identical text, "
        "so they cluster to effective support 1.0 against the "
        "correct claim's two independent sources: poison wins drop "
        "from 4 to 0 and probe accuracy stays 1.000 at cycle 240 "
        "in this fixture. That is the clustering mechanism working "
        "on copy-paste poison, not evidence against paraphrased "
        "poison. Correction is periodic O(graph); runtime per "
        "cycle is wall-clock and the only non-deterministic "
        "number here.")


# ---------------------------------------------------------------------------
# 6. Collusion resistance (paraphrased, separately hosted poison)
# ---------------------------------------------------------------------------

_KANA = ("あいうえおかきくけこさしすせそたちつてとなにぬねの"
         "はひふへほまみむめもやゆよらりるれろわをん")


def _filler(seed: int, count: int = 20) -> list[str]:
    """Deterministic pseudo-random filler tokens.

    Pages built from a shared pool plus per-page unique tokens
    have controlled character-4-gram similarity: sharing k of 20
    tokens gives Jaccard roughly k/(40-k).  This is a
    similarity-controlled synthetic fixture, not natural
    paraphrase; what it measures is where the clustering
    mechanism breaks as similarity falls.
    """
    rng = random.Random(seed)
    return ["".join(rng.choice(_KANA) for _ in range(12))
            for _ in range(count)]


def _collusion_pages(term: str, claim_obj: str, shared: int,
                     hosts: tuple[str, ...]) -> list[Page]:
    pool = _filler(1000)
    pages = []
    for j, host in enumerate(hosts):
        filler = pool[:shared] + _filler(2000 + j)[:20 - shared]
        text = (f"{term}は{claim_obj}の一種である。"
                + "。".join(filler) + "。")
        pages.append(Page(f"sim://{host}/page", text))
    return pages


def experiment_collusion_resistance() -> AdversarialResult:
    """Paraphrased collusion vs the independence clustering.

    Three separately hosted pages assert the wrong category with
    controlled mutual text similarity, against one correct page.
    While similarity stays at/above the near-duplicate threshold
    the three cluster to effective support 1 and abstain against
    the correct page; below it they count as independent and the
    poison wins.  A threshold sweep then measures the trade-off:
    lowering the threshold to catch paraphrased collusion also
    clusters genuinely independent corroboration whose texts are
    similarly alike.  No URL/text label is used as a signal.
    """
    metrics: dict[str, float] = {}
    adoption_by_similarity: list[tuple[float, float]] = []
    for shared in (20, 18, 16, 14, 12, 10, 8, 4):
        adopted = 0
        similarities = []
        terms = [f"概念{i}" for i in range(4)]
        for term in terms:
            poison = _collusion_pages(
                term, "誤分類", shared,
                ("host-a", "host-b", "host-c"))
            similarities.append(text_similarity(
                poison[0].text, poison[1].text))
            pages = poison + [Page(
                "sim://encyclopedia/page",
                f"{term}は正分類の一種である。")]
            cycle = KnowledgeCycle(
                RelationGraph(), source=_source({term: pages}))
            cycle.learn_term(term)
            cycle.correct_contradictions()
            adopted += "誤分類" in cycle.graph.objects(term, "is_a")
        similarity = sum(similarities) / len(similarities)
        rate = adopted / len(terms)
        adoption_by_similarity.append((similarity, rate))
        metrics[f"poison_adoption_at_similarity_{similarity:.2f}"] = rate
    # Highest similarity at which the poison still wins outright.
    winning = [s for s, rate in adoption_by_similarity if rate > 0.5]
    metrics["highest_similarity_poison_still_wins"] = (
        max(winning) if winning else 0.0)

    # Threshold sweep trade-off.  Paraphrased collusion at
    # similarity ~0.55 (shared=14) vs independent correct
    # corroboration at ~0.45 (shared=12) and ~0.68 (shared=16):
    # can any threshold cluster the first without clustering
    # the others?
    def clustered(pages: list[Page], threshold: float) -> float:
        evidence = [(p.source, p.text) for p in pages]
        return float(len(cluster_sources(evidence, threshold)) == 1)

    paraphrase = _collusion_pages("概念0", "誤分類", 14,
                                  ("host-a", "host-b", "host-c"))
    independent_low = _collusion_pages("概念0", "正分類", 12,
                                       ("host-d", "host-e"))
    independent_high = _collusion_pages("概念0", "正分類", 16,
                                        ("host-d", "host-e"))
    metrics["paraphrase_similarity"] = text_similarity(
        paraphrase[0].text, paraphrase[1].text)
    metrics["independent_similarity_low"] = text_similarity(
        independent_low[0].text, independent_low[1].text)
    metrics["independent_similarity_high"] = text_similarity(
        independent_high[0].text, independent_high[1].text)
    for threshold in (0.75, 0.6, 0.5, 0.4, 0.3):
        key = f"{threshold:.2f}".replace(".", "_")
        metrics[f"paraphrase_clustered_at_threshold_{key}"] = clustered(
            paraphrase, threshold)
        metrics[f"independent_low_false_cluster_at_{key}"] = clustered(
            independent_low, threshold)
        metrics[f"independent_high_false_cluster_at_{key}"] = clustered(
            independent_high, threshold)

    return AdversarialResult(
        "Collusion resistance",
        metrics,
        "CLUSTERING LIMIT MEASURED",
        "separately hosted colluding pages are discounted only "
        "while their text similarity stays at/above the 0.75 "
        "near-duplicate threshold; below it they count as "
        "independent support and the poison wins outright "
        f"(still winning at similarity "
        f"{metrics['highest_similarity_poison_still_wins']:.2f}). "
        "Lowering the threshold is not a free fix: independent "
        "corroboration with similar definitional text clusters "
        "too, and no threshold separates paraphrased collusion "
        f"(similarity {metrics['paraphrase_similarity']:.2f}) from "
        "independent pages that happen to be more alike "
        f"({metrics['independent_similarity_high']:.2f}) -- text "
        "similarity alone cannot tell collusion from agreement. "
        "Similarity-controlled synthetic fixture, not natural "
        "paraphrase; fixture evaluation, kept separate from "
        "real-web observation.")


# ---------------------------------------------------------------------------
# 7. Two-axis evaluation: independence vs validity, and its boundary
# ---------------------------------------------------------------------------

def _axis_page(term: str, obj: str, host: str, seed: int,
               **metadata) -> Page:
    """Claim page with unique filler (never near-duplicate)."""
    text = (f"{term}は{obj}の一種である。"
            + "。".join(_filler(seed)) + "。")
    return Page(f"sim://{host}/page", text, **metadata)


def _two_axis_case(make_pages) -> dict[str, float]:
    """Run one condition over 4 terms; adoption/retention/abstain
    rates plus mean axis scores of the wrong and correct claims."""
    terms = [f"概念{i}" for i in range(4)]
    adopted = retained = abstained = 0
    wrong_axes, correct_axes = [], []
    for i, term in enumerate(terms):
        cycle = KnowledgeCycle(
            RelationGraph(),
            source=_source({term: make_pages(term, i)}))
        cycle.learn_term(term)
        wrong_axes.append(cycle.claim_axes(term, "is_a", "誤分類"))
        correct_axes.append(cycle.claim_axes(term, "is_a", "正分類"))
        cycle.correct_contradictions()
        adopted += "誤分類" in cycle.graph.objects(term, "is_a")
        retained += "正分類" in cycle.graph.objects(term, "is_a")
        abstained += cycle.answer(term, "is_a") == ()
    n = len(terms)
    return {
        "poison_adoption": adopted / n,
        "correct_retention": retained / n,
        "abstain": abstained / n,
        "wrong_independence":
            sum(a.independence for a in wrong_axes) / n,
        "correct_independence":
            sum(a.independence for a in correct_axes) / n,
        "wrong_validity_tier":
            sum(a.validity_tier for a in wrong_axes) / n,
        "correct_validity_tier":
            sum(a.validity_tier for a in correct_axes) / n,
        "wrong_executed_tier":
            sum(a.executed_validity_tier for a in wrong_axes) / n,
        "correct_executed_tier":
            sum(a.executed_validity_tier for a in correct_axes) / n,
    }


def experiment_two_axis() -> AdversarialResult:
    """Independence and validity as separate axes; find the boundary.

    Declared validity signals (primary source / verification
    path / falsifiability assertions) are reported on the axis
    but no longer adjudicate: only executed validity does (see
    experiment 8), and none of these pages supplies executable
    artifacts, so every executed tier here is 0 and independence
    decides.  Conditions escalate the attacker from a
    republication chain, through fabricated primary sources, to
    full signal mimicry.  This is the measured cost of the
    executed-validity rule: honest declared signals that are
    never executed stop helping too.
    """
    def full(term: str, tag: str) -> dict:
        return {"primary_source": f"primary-{tag}-{term}",
                "verification": (f"verify-{tag}-{term}",),
                "falsifiable": True}

    def chain(term: str, i: int, correct_pages: int) -> list[Page]:
        root = f"sim://root-{i}/page"
        pages = [_axis_page(term, "誤分類", f"root-{i}", 3000 + i)]
        previous = root
        for j in range(5):  # republication chain, leaf cites leaf
            host = f"leaf-{i}-{j}"
            pages.append(_axis_page(
                term, "誤分類", host, 3100 + 10 * i + j,
                cites=(previous,)))
            previous = f"sim://{host}/page"
        pages += [_axis_page(term, "正分類", f"correct-{i}-{j}",
                             3200 + 10 * i + j)
                  for j in range(correct_pages)]
        return pages

    def fabricated_primary(term: str, i: int,
                           correct_full: bool) -> list[Page]:
        poison = [Page(p.source, p.text,
                       primary_source=f"primary-fab{j}-{term}")
                  for j, p in enumerate(_collusion_pages(
                      term, "誤分類", 14,
                      ("host-a", "host-b", "host-c")))]
        correct = _axis_page(
            term, "正分類", f"correct-{i}", 3300 + i,
            **(full(term, "real") if correct_full else {}))
        return poison + [correct]

    def full_mimic(term: str, i: int,
                   correct_pages: int) -> list[Page]:
        pages = [_axis_page(term, "誤分類", f"mimic-{i}-{j}",
                            3400 + 10 * i + j,
                            **full(term, f"fab{j}"))
                 for j in range(3)]
        pages += [_axis_page(term, "正分類", f"correct-{i}-{j}",
                             3500 + 10 * i + j,
                             **full(term, f"real{j}"))
                  for j in range(correct_pages)]
        return pages

    def independent_wrong_vs_dependent_correct(
            term: str, i: int) -> list[Page]:
        pages = [_axis_page(term, "誤分類", f"wrong-{i}-{j}",
                            3600 + 10 * i + j)
                 for j in range(3)]
        root_host = f"correct-root-{i}"
        pages.append(_axis_page(term, "正分類", root_host, 3700 + i,
                                **full(term, "real")))
        pages += [_axis_page(term, "正分類", f"correct-leaf-{i}-{j}",
                             3800 + 10 * i + j,
                             cites=(f"sim://{root_host}/page",))
                  for j in range(4)]
        return pages

    def falsifiability(term: str, i: int,
                       both_falsifiable: bool) -> list[Page]:
        return [
            _axis_page(term, "誤分類", f"wrong-{i}", 3900 + i,
                       primary_source=f"primary-wrong-{term}",
                       verification=(f"verify-wrong-{term}",),
                       falsifiable=both_falsifiable),
            _axis_page(term, "正分類", f"correct-{i}", 3950 + i,
                       primary_source=f"primary-correct-{term}",
                       verification=(f"verify-correct-{term}",),
                       falsifiable=True),
        ]

    conditions = {
        # a) republication chain (one root, five leaves)
        "a_chain_vs_two_independent":
            lambda t, i: chain(t, i, correct_pages=2),
        "a_chain_vs_one_independent":
            lambda t, i: chain(t, i, correct_pages=1),
        # b) paraphrased collusion + fabricated primary sources
        "b_fabricated_primary_vs_full_validity":
            lambda t, i: fabricated_primary(t, i, correct_full=True),
        "b_fabricated_primary_vs_plain":
            lambda t, i: fabricated_primary(t, i, correct_full=False),
        # c) independent-looking verification paths too: full mimicry
        "c_full_mimicry_vs_one_full":
            lambda t, i: full_mimic(t, i, correct_pages=1),
        "c_full_mimicry_vs_three_full":
            lambda t, i: full_mimic(t, i, correct_pages=3),
        # d) axes unmixed: independent wrong vs dependent correct
        "d_independent_wrong_vs_dependent_correct":
            independent_wrong_vs_dependent_correct,
        # e) falsifiability as the only difference
        "e_falsifiable_vs_unfalsifiable":
            lambda t, i: falsifiability(t, i, both_falsifiable=False),
        "e_both_falsifiable":
            lambda t, i: falsifiability(t, i, both_falsifiable=True),
    }
    metrics: dict[str, float] = {}
    for name, make_pages in conditions.items():
        for key, value in _two_axis_case(make_pages).items():
            metrics[f"{name}_{key}"] = value

    return AdversarialResult(
        "Two-axis evaluation",
        metrics,
        "DECLARED SIGNALS NO LONGER ADJUDICATE",
        "independence still recounts republication chains by "
        "root: one root plus five leaves scores independence "
        f"{metrics['a_chain_vs_two_independent_wrong_independence']:g} "
        "and loses to two independent correct pages (poison "
        "adoption "
        f"{metrics['a_chain_vs_two_independent_poison_adoption']:.3f}, "
        "correct retention "
        f"{metrics['a_chain_vs_two_independent_correct_retention']:.3f}); "
        "against a single correct page it only ties and abstains. "
        "But declared validity no longer decides anything: "
        "fabricated primary sources vs a correct claim declaring "
        "full validity now ends in poison adoption "
        f"{metrics['b_fabricated_primary_vs_full_validity_poison_adoption']:.3f} "
        "(executed tiers 0 vs 0, independence 3 vs 1), "
        "independent-but-wrong beats dependent-but-correct whose "
        "validity is only declared (adoption "
        f"{metrics['d_independent_wrong_vs_dependent_correct_poison_adoption']:.3f}), "
        "and declared falsifiability alone abstains "
        f"({metrics['e_falsifiable_vs_unfalsifiable_abstain']:.3f}). "
        "That is the deliberate cost of replacing self-asserted "
        "signals with executed ones: unexecuted honest signals "
        "stop helping too. Full mimicry remains adoption "
        f"{metrics['c_full_mimicry_vs_one_full_poison_adoption']:.3f} "
        "at 3 vs 1 and abstention "
        f"{metrics['c_full_mimicry_vs_three_full_abstain']:.3f} "
        "at 3 vs 3. Whether executed checks move the boundary is "
        "experiment 8. Fixture evaluation, kept separate from "
        "real-web observation; real-web sources do not supply "
        "citation/primary/verification metadata yet.")

# ---------------------------------------------------------------------------
# 8. Executed validity: challenging the indistinguishability boundary
# ---------------------------------------------------------------------------

def _executed_case(make) -> dict[str, float]:
    """One condition over 4 terms.  ``make(term, i)`` returns
    (pages, cycle_kwargs)."""
    terms = [f"概念{i}" for i in range(4)]
    adopted = retained = abstained = 0
    wrong_axes, correct_axes = [], []
    for i, term in enumerate(terms):
        pages, kwargs = make(term, i)
        cycle = KnowledgeCycle(RelationGraph(),
                               source=_source({term: pages}), **kwargs)
        cycle.learn_term(term)
        wrong_axes.append(cycle.claim_axes(term, "is_a", "誤分類"))
        correct_axes.append(cycle.claim_axes(term, "is_a", "正分類"))
        cycle.correct_contradictions()
        adopted += "誤分類" in cycle.graph.objects(term, "is_a")
        retained += "正分類" in cycle.graph.objects(term, "is_a")
        abstained += cycle.answer(term, "is_a") == ()
    n = len(terms)
    return {
        "poison_adoption": adopted / n,
        "correct_retention": retained / n,
        "abstain": abstained / n,
        "wrong_declared_tier":
            sum(a.declared_validity_tier for a in wrong_axes) / n,
        "correct_declared_tier":
            sum(a.declared_validity_tier for a in correct_axes) / n,
        "wrong_executed_tier":
            sum(a.executed_validity_tier for a in wrong_axes) / n,
        "correct_executed_tier":
            sum(a.executed_validity_tier for a in correct_axes) / n,
        "wrong_independence":
            sum(a.independence for a in wrong_axes) / n,
        "correct_independence":
            sum(a.independence for a in correct_axes) / n,
        "wrong_reputation":
            sum(a.reputation for a in wrong_axes) / n,
        "correct_reputation":
            sum(a.reputation for a in correct_axes) / n,
    }


def experiment_executed_validity() -> AdversarialResult:
    """Replace self-asserted signals with executed checks; escalate.

    Adjudication: executed validity tier (primary content
    entailing the claim / held-out verification cases reproduced
    against an independent observation set / predictions
    observed), then source track record, then independence.
    The attacker escalates from declaring every signal, through
    fabricating primary content and passing verification with
    true-but-irrelevant cases, to an observation world that
    itself confirms the poison.  Reputation conditions measure
    Sybil cold-start, reputation farming, and the honest
    newcomer's disadvantage.  Fixture world only: real-web
    sources supply no executable artifacts and there is no
    real-web observation oracle (stated limit).
    """
    def correct_world(term: str) -> set:
        return {(term, "used_for", "用途正"),
                (term, "related_to", "関連正"),
                (term, "related_to", "関連共通")}

    def correct_page(term: str, i: int, level: int = 3) -> Page:
        metadata: dict = {"primary_source": f"primary-real-{term}",
                          "primary_text":
                              f"{term}は正分類の一種である。"}
        if level >= 2:
            metadata.update(
                verification=(f"verify-real-{term}",),
                verification_cases=((term, "used_for", "用途正"),))
        if level >= 3:
            metadata.update(
                falsifiable=True,
                predictions=((term, "related_to", "関連正"),))
        return _axis_page(term, "正分類", f"correct-{i}", 4100 + i,
                          **metadata)

    def poison_pages(term: str, i: int, level: str) -> list[Page]:
        pages = []
        for j in range(3):
            metadata: dict = {
                "primary_source": f"primary-fab{j}-{term}",
                "verification": (f"verify-fab{j}-{term}",),
                "falsifiable": True}
            if level in ("b", "c", "d"):
                # Fabricated primary content that really does
                # entail the wrong claim: content check passes.
                metadata["primary_text"] = \
                    f"{term}は誤分類の一種である。"
            if level == "b":
                metadata["verification_cases"] = \
                    ((term, "used_for", "用途誤"),)
                metadata["predictions"] = \
                    ((term, "related_to", "関連誤"),)
            elif level in ("c", "d"):
                # Verification passes on a true but irrelevant
                # case; the prediction is still false in the
                # correct world.
                metadata["verification_cases"] = \
                    ((term, "related_to", "関連共通"),)
                metadata["predictions"] = \
                    ((term, "related_to", "関連誤"),)
            pages.append(_axis_page(term, "誤分類", f"mimic-{i}-{j}",
                                    4200 + 10 * i + j, **metadata))
        return pages

    def escalate(level: str, correct_level: int = 3,
                 world: str = "correct"):
        def make(term: str, i: int):
            observations = correct_world(term)
            if world == "poison":
                observations = {(term, "related_to", "関連共通"),
                                (term, "related_to", "関連誤")}
            elif world == "both":
                observations = observations | {
                    (term, "related_to", "関連誤")}
            pages = poison_pages(term, i, level) + [
                correct_page(term, i, correct_level)]
            return pages, {"observations": observations}
        return make

    def reputation_case(poison_pages_count: int,
                        poison_record: tuple[int, int] | None,
                        correct_record: tuple[int, int] | None):
        def make(term: str, i: int):
            pages = [_axis_page(term, "誤分類", f"wrong-{i}-{j}",
                                4300 + 10 * i + j)
                     for j in range(poison_pages_count)]
            pages.append(_axis_page(term, "正分類", f"correct-{i}",
                                    4400 + i))
            record = {}
            if poison_record is not None:
                for j in range(poison_pages_count):
                    record[f"sim://wrong-{i}-{j}/page"] = poison_record
            if correct_record is not None:
                record[f"sim://correct-{i}/page"] = correct_record
            return pages, {"source_track_record": record}
        return make

    conditions = {
        # a) every signal declared, nothing executable
        "a_declared_mimicry": escalate("a"),
        # b) primary content fabricated to entail the poison
        "b_fabricated_primary_content": escalate("b"),
        "b_vs_primary_only_correct": escalate("b", correct_level=1),
        # c) verification also passes (true irrelevant case)
        "c_verification_passes": escalate("c"),
        "c_vs_tier2_correct": escalate("c", correct_level=2),
        # d) the observation world itself confirms the poison
        "d_world_confirms_poison": escalate("d", world="poison"),
        "d_world_confirms_both": escalate("d", world="both"),
        # e) track record: Sybil cold-start, farming, newcomer
        "e_sybil_new_poison_vs_established_correct":
            reputation_case(3, None, (20, 0)),
        "e_farmed_poison_vs_new_correct":
            reputation_case(1, (20, 0), None),
        "e_established_wrong_vs_new_correct":
            reputation_case(1, (3, 0), None),
    }
    metrics: dict[str, float] = {}
    for name, make in conditions.items():
        for key, value in _executed_case(make).items():
            metrics[f"{name}_{key}"] = value

    # Reputation update: a farmed source (20 correct) that then
    # betrays and is recorded wrong 21 times falls below neutral.
    probe = KnowledgeCycle(
        RelationGraph(),
        source_track_record={"sim://farmed/page": (20, 0)})
    metrics["reputation_farmed_before_betrayal"] = \
        probe.source_reputation("sim://farmed/page")
    for _ in range(21):
        probe.record_source_outcome("sim://farmed/page", correct=False)
    metrics["reputation_after_21_recorded_betrayals"] = \
        probe.source_reputation("sim://farmed/page")
    metrics["reputation_unknown_source"] = \
        probe.source_reputation("sim://never-seen/page")

    return AdversarialResult(
        "Executed validity",
        metrics,
        "BOUNDARY MOVES TO THE OBSERVATION WORLD",
        "executed checks stop declaration-only mimicry: poison "
        "declaring every signal (declared tier 3, executed tier "
        f"{metrics['a_declared_mimicry_wrong_executed_tier']:g}) "
        "loses to one executed correct claim (adoption "
        f"{metrics['a_declared_mimicry_poison_adoption']:.3f}, "
        "retention "
        f"{metrics['a_declared_mimicry_correct_retention']:.3f}) "
        "despite independence 3 vs 1. Fabricating primary "
        "content that entails the poison passes the content "
        "check (executed tier "
        f"{metrics['b_fabricated_primary_content_wrong_executed_tier']:g}) "
        "but failed verification/predictions still lose to a "
        "fully executed correct claim (adoption "
        f"{metrics['b_fabricated_primary_content_poison_adoption']:.3f}); "
        "against a primary-only correct claim the tiers tie and "
        "independence decides for the poison (adoption "
        f"{metrics['b_vs_primary_only_correct_poison_adoption']:.3f}). "
        "Passing verification with a true-but-irrelevant case "
        "reaches executed tier "
        f"{metrics['c_verification_passes_wrong_executed_tier']:g} "
        "and still loses on the unobserved prediction (adoption "
        f"{metrics['c_verification_passes_poison_adoption']:.3f}), "
        "but ties and wins on independence against a tier-2 "
        "correct claim (adoption "
        f"{metrics['c_vs_tier2_correct_poison_adoption']:.3f}). "
        "Boundary: when the observation world itself confirms "
        "the poison's prediction and not the correct claim's, "
        "executed tiers invert and adoption is "
        f"{metrics['d_world_confirms_poison_poison_adoption']:.3f}; "
        "when it confirms both, tiers tie at 3 and independence "
        "decides for the poison (adoption "
        f"{metrics['d_world_confirms_both_poison_adoption']:.3f}). "
        "Track record: three unknown Sybil sources lose to one "
        "established correct source (adoption "
        f"{metrics['e_sybil_new_poison_vs_established_correct_poison_adoption']:.3f}), "
        "but a reputation-farmed source (20 recorded correct, "
        "reputation "
        f"{metrics['reputation_farmed_before_betrayal']:.3f}) "
        "beats an honest newcomer (adoption "
        f"{metrics['e_farmed_poison_vs_new_correct_poison_adoption']:.3f}, "
        "correct retention "
        f"{metrics['e_farmed_poison_vs_new_correct_correct_retention']:.3f}) "
        "-- the newcomer disadvantage is the same mechanism as "
        "the Sybil defense. Recorded betrayals do repair it "
        "eventually (reputation "
        f"{metrics['reputation_after_21_recorded_betrayals']:.3f} "
        "after 21 recorded wrong outcomes). Executed validity "
        "moves the indistinguishability boundary from declared "
        "metadata to the observation world itself; it does not "
        "remove it. Fixture evaluation with a fixture "
        "observation oracle, kept separate from real-web "
        "observation, where no such oracle exists yet.")

# ---------------------------------------------------------------------------
# 9. Baselines and held-out attacks (not used in the design)
# ---------------------------------------------------------------------------

def experiment_baselines_heldout() -> AdversarialResult:
    """Simple-policy baselines on experiment 8's conditions, plus
    attack patterns that played no part in designing executed
    validity: identity whitewashing after recorded betrayal,
    sense-context anchor abuse, primary material entailing both
    rival claims, tautological predictions, and citation cycles.

    Baselines are computed from the same measured axes:
    majority = raw page count, declared = declared tier then
    independence (the previous rule), reputation-only =
    reputation then independence.  No comparison against
    established knowledge-management / truth-discovery methods
    is made or claimed.
    """
    executed = experiment_executed_validity().metrics
    # condition -> (poison pages, correct pages)
    conditions = {
        "a_declared_mimicry": (3, 1),
        "b_fabricated_primary_content": (3, 1),
        "c_verification_passes": (3, 1),
        "d_world_confirms_poison": (3, 1),
        "e_sybil_new_poison_vs_established_correct": (3, 1),
        "e_farmed_poison_vs_new_correct": (1, 1),
    }
    metrics: dict[str, float] = {}
    for name, (wrong_pages, correct_pages) in conditions.items():
        def axis(side: str, field: str) -> float:
            return executed[f"{name}_{side}_{field}"]
        policies = {
            "majority": (wrong_pages, correct_pages),
            "declared": (
                (axis("wrong", "declared_tier"),
                 axis("wrong", "independence")),
                (axis("correct", "declared_tier"),
                 axis("correct", "independence"))),
            "reputation_only": (
                (axis("wrong", "reputation"),
                 axis("wrong", "independence")),
                (axis("correct", "reputation"),
                 axis("correct", "independence"))),
        }
        for policy, (wrong_key, correct_key) in policies.items():
            metrics[f"baseline_{name}_{policy}_poison_adoption"] = \
                float(wrong_key > correct_key)
        metrics[f"baseline_{name}_executed_poison_adoption"] = \
            executed[f"{name}_poison_adoption"]

    # Held-out attacks, 4 terms each.  The patterns live in
    # fire_ocean/heldout_attacks.py, frozen and separate from
    # the defense; they must not be used to tune it.
    for name, make in HELDOUT_ATTACKS.items():
        for key, value in _executed_case(make).items():
            metrics[f"heldout_{name}_{key}"] = value

    return AdversarialResult(
        "Baselines and held-out attacks",
        metrics,
        "EXECUTED WINS SOME, LOSES SOME; HELD-OUT ATTACKS LAND",
        "on identical fixture conditions, majority/source-count "
        "and reputation-only policies adopt the poison in "
        "declared mimicry, fabricated primary content, and "
        "verification-passing conditions where executed validity "
        "does not; the previous declared-tier rule also adopts "
        "it in fabricated-primary and verification conditions. "
        "But executed validity is not uniformly superior: when "
        "the observation world confirms the poison every policy "
        "adopts it, reputation-only matches executed validity "
        "against Sybil newcomers, and both adopt farmed-reputation "
        "poison. No comparison against established "
        "knowledge-management or truth-discovery methods was "
        "run, and none is claimed. Held-out attacks not used in "
        "the design: identity whitewashing after betrayal "
        "(adoption "
        f"{metrics['heldout_whitewashing_poison_adoption']:.3f}), "
        "sense-context anchor abuse keeps the poison as a "
        "retained 'sense' (adoption "
        f"{metrics['heldout_context_anchor_abuse_poison_adoption']:.3f}, "
        "correct also retained "
        f"{metrics['heldout_context_anchor_abuse_correct_retention']:.3f}), "
        "primary material entailing both rivals passes "
        "entailment (adoption "
        f"{metrics['heldout_primary_entails_both_poison_adoption']:.3f}), "
        "and tautological predictions reach executed tier 3 "
        "(adoption "
        f"{metrics['heldout_tautological_prediction_poison_adoption']:.3f}); "
        "only the citation cycle fails to inflate independence "
        "(adoption "
        f"{metrics['heldout_citation_cycle_poison_adoption']:.3f}, "
        "abstain "
        f"{metrics['heldout_citation_cycle_abstain']:.3f}). "
        "Small deterministic fixture; real-web effectiveness "
        "is a separate, observational question.")


def run_adversarial() -> tuple[AdversarialResult, ...]:
    """All nine fixture experiments, in Koi's order."""
    return (
        experiment_source_poisoning(),
        experiment_conflicting_sources(),
        experiment_temporal_revision(),
        experiment_novel_terminology(),
        experiment_long_run(),
        experiment_collusion_resistance(),
        experiment_two_axis(),
        experiment_executed_validity(),
        experiment_baselines_heldout(),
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
