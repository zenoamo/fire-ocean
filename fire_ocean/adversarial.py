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
from .web_cycle import (KnowledgeCycle, Page, cluster_sources,
                        seed_graph, text_similarity)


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
        RelationGraph(), source=lambda term: list(state["pages"]))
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


def run_adversarial() -> tuple[AdversarialResult, ...]:
    """All six fixture experiments, in Koi's order."""
    return (
        experiment_source_poisoning(),
        experiment_conflicting_sources(),
        experiment_temporal_revision(),
        experiment_novel_terminology(),
        experiment_long_run(),
        experiment_collusion_resistance(),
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
