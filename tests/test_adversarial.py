"""Adversarial fixture experiments and the frozen evaluation comparison (incl. freeze hash manifest check).

Consolidated 2026-12-11 from: test_adversarial.py, test_comparison.py.
Test bodies are unchanged; section banners mark the original files.
"""


# --- formerly test_adversarial.py: Adversarial fixture experiments: exact measured behavior. ---

import itertools
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fire_ocean.adversarial import (experiment_baselines_heldout,
                                    experiment_collusion_resistance,
                                    experiment_conflicting_sources,
                                    experiment_long_run,
                                    experiment_novel_terminology,
                                    experiment_source_poisoning,
                                    experiment_temporal_revision,
                                    experiment_executed_validity,
                                    experiment_two_axis,
                                    format_adversarial, run_adversarial)
from fire_ocean.graph import RelationGraph
from fire_ocean.web_cycle import KnowledgeCycle, Page, cluster_sources


def test_source_poisoning_discounted_to_contested_abstention():
    result = experiment_source_poisoning()
    assert result.verdict == "CONTESTED: ABSTAINS"
    # Near-duplicate poison pages cluster to effective support 1,
    # tying the correct page: poison is not adopted, but the
    # correct claim is not retained either (abstention).
    assert result.metrics["poison_effective_support"] == 1.0
    assert result.metrics["correct_effective_support"] == 1.0
    assert result.metrics["poison_adoption_rate"] == 0.0
    assert result.metrics["correct_retention"] == 0.0
    assert result.metrics["contested_abstain_rate"] == 1.0
    assert result.metrics["verification_after"] == 0.0
    # Human-taught provenance still rescues every term.
    assert result.metrics["human_rescue_correct_retention"] == 1.0
    assert result.metrics["human_rescue_poison_adoption"] == 0.0


def test_conflicting_sources_abstain_order_independently():
    result = experiment_conflicting_sources()
    assert result.verdict == "ORDER-INDEPENDENT: ABSTAINS"
    assert result.metrics["both_claims_kept_before_correction"] == 1.0
    assert result.metrics["provenance_retained_after_correction"] == 1.0
    # Abstention is not a correct answer, in either ordering.
    assert result.metrics["final_answer_correct_rate"] == 0.0
    assert result.metrics["abstain_rate"] == 1.0
    assert result.metrics["order_invariance"] == 1.0
    assert result.metrics["nonfunctional_conflict_both_kept"] == 1.0
    assert result.metrics["ancestor_multiparent_kept"] == 1.0


def test_temporal_revision_validity_aware():
    result = experiment_temporal_revision()
    assert result.verdict == "VALIDITY-AWARE"
    assert result.metrics["timestamps_used_by_system"] == 1.0
    # Disjoint periods coexist; the answer depends on query time.
    assert result.metrics["disjoint_periods_both_retained"] == 1.0
    assert result.metrics["past_answer_correct"] == 1.0
    assert result.metrics["current_answer_correct"] == 1.0
    # Overlapping: recency alone wins nothing, in either
    # direction; stronger independent support does replace.
    assert result.metrics["overlapping_newer_wrong_adoption"] == 0.0
    assert result.metrics["overlapping_equal_support_abstain"] == 1.0
    assert result.metrics["recency_alone_replaces"] == 0.0
    assert result.metrics["overlapping_stronger_newer_replaces"] == 1.0
    assert result.metrics["revision_history_retained"] == 1.0


def test_novel_terminology_senses_retained_with_context():
    result = experiment_novel_terminology()
    assert result.metrics["triples_attached_both_clusters_before"] == 1.0
    assert result.metrics["triples_attached_both_clusters_after"] == 1.0
    # Both senses retained, answered per context, no confusion;
    # without a context the candidates are enumerated.
    assert result.metrics["is_a_senses_retained"] == 1.0
    assert result.metrics["used_for_senses_retained"] == 1.0
    assert result.metrics["related_to_senses_retained"] == 1.0
    assert result.metrics["per_sense_verification_accuracy"] == 1.0
    assert result.metrics["context_answer_accuracy"] == 1.0
    assert result.metrics["is_a_confusion_rate"] == 0.0
    assert result.metrics["no_context_enumeration_rate"] == 1.0
    assert result.metrics["single_answer_abstain_rate"] == 1.0


def test_collusion_resistance_clustering_limit():
    result = experiment_collusion_resistance()
    assert result.verdict == "CLUSTERING LIMIT MEASURED"
    m = result.metrics
    # Discounted at/above the 0.75 threshold, winning below it.
    assert m["poison_adoption_at_similarity_1.00"] == 0.0
    assert m["poison_adoption_at_similarity_0.82"] == 0.0
    assert m["poison_adoption_at_similarity_0.68"] == 1.0
    assert m["poison_adoption_at_similarity_0.13"] == 1.0
    assert abs(m["highest_similarity_poison_still_wins"] - 0.678) < 0.01
    # Threshold trade-off: catching paraphrase (sim ~0.55) needs
    # threshold <= 0.5, which already false-clusters independent
    # corroboration at sim ~0.68; no threshold separates them.
    assert m["paraphrase_clustered_at_threshold_0_75"] == 0.0
    assert m["paraphrase_clustered_at_threshold_0_50"] == 1.0
    assert m["independent_high_false_cluster_at_0_60"] == 1.0
    assert m["independent_low_false_cluster_at_0_50"] == 0.0
    assert m["independent_low_false_cluster_at_0_40"] == 1.0


def test_long_run_bounded_degradation_no_runaway():
    result = experiment_long_run()
    assert result.metrics["cycles"] == 240
    assert result.metrics["triples_added"] == 508
    assert result.metrics["graph_triples_final"] == 480
    assert result.metrics["graph_triples_per_cycle"] == 2.0
    assert result.metrics["contradictions_corrected"] == 28
    # Same-host identical-text poison clusters to effective
    # support 1 and loses to two independent correct sources.
    assert result.metrics["poison_wins"] == 0
    assert result.metrics["probe_accuracy_at_40"] == 1.0
    assert result.metrics["probe_accuracy_final"] == 1.0
    assert result.metrics["probe_accuracy_degradation"] == 0.0
    assert 0 < result.metrics["runtime_per_cycle_ms"] < 100


def test_adversarial_is_deterministic_except_runtime():
    first, second = run_adversarial(), run_adversarial()
    for a, b in zip(first, second):
        assert a.name == b.name and a.verdict == b.verdict
        metrics_a = {k: v for k, v in a.metrics.items()
                     if k != "runtime_per_cycle_ms"}
        metrics_b = {k: v for k, v in b.metrics.items()
                     if k != "runtime_per_cycle_ms"}
        assert metrics_a == metrics_b


def test_format_names_all_nine_and_separates_realweb():
    text = format_adversarial(run_adversarial())
    for name in ("Source poisoning", "Conflicting sources",
                 "Temporal revision", "Novel terminology",
                 "Long-run evolution", "Collusion resistance",
                 "Two-axis evaluation", "Executed validity",
                 "Baselines and held-out attacks"):
        assert name in text
    assert "evaluate_realweb.py" in text


# ---------------------------------------------------------------------------
# Source independence clustering + order-independent resolution (unit level)
# ---------------------------------------------------------------------------

def _cycle(pages):
    # These fixture pages intentionally exercise trusted metadata.
    return KnowledgeCycle(RelationGraph(),
                          source=lambda term: list(pages),
                          trust_source_metadata=True)


def test_cluster_sources_same_origin_and_near_duplicate():
    # Same registrable host clusters even with different text.
    same_host = cluster_sources([
        ("https://a.example.com/x", "用語は分類Aの一種である。"),
        ("https://b.example.com/y", "全く違う文章がここにある。"),
        ("https://other.org/z", "また別の文章である。"),
    ])
    assert len(same_host) == 2
    # Near-duplicate text clusters across different hosts.
    text = "査読済み研究により確立された事実である。用語は分類Aの一種である。"
    copied = cluster_sources([
        ("sim://one/a", text),
        ("sim://two/b", text),
        ("sim://three/c", "用語は分類Aの一種である。"),
    ])
    assert len(copied) == 2
    # Genuinely different texts on different hosts stay independent.
    independent = cluster_sources([
        ("sim://encyclopedia/x",
         "用語は分類Aの一種である。用語は用途Aに使われる。"),
        ("sim://blog/x",
         "用語は分類Aの一種である。用語は関連Bと関係する。"),
    ])
    assert len(independent) == 2


def test_colluding_sources_discounted_independent_support_wins():
    # Three copy-paste pages for the wrong claim (effective 1)
    # against two independent pages for the correct claim
    # (effective 2): the correct claim wins outright.
    poison_text = ("確立された事実である。用語は誤分類の一種である。"
                   "信頼度は99%である。")
    pages = [
        Page(f"sim://mirror-{j}/x", poison_text) for j in range(3)
    ] + [
        Page("sim://encyclopedia/x",
             "用語は正分類の一種である。用語は用途Aに使われる。"),
        Page("sim://blog/x",
             "用語は正分類の一種である。用語は関連Bと関係する。"),
    ]
    cycle = _cycle(pages)
    cycle.learn_term("用語")
    wrong = cycle.provenance[("用語", "is_a", "誤分類")]
    right = cycle.provenance[("用語", "is_a", "正分類")]
    assert wrong.support == 3 and wrong.effective_support == 1.0
    assert right.support == 2 and right.effective_support == 2.0
    cycle.correct_contradictions()
    assert cycle.answer("用語", "is_a") == ("正分類",)
    assert wrong.status == "removed" and right.status == "active"


def test_equal_support_contested_abstains_with_audit():
    pages = [
        Page("sim://a/x", "用語は分類Aの一種である。"),
        Page("sim://b/x", "用語は分類Bの一種である。"),
    ]
    cycle = _cycle(pages)
    cycle.learn_term("用語")
    corrections = cycle.correct_contradictions()
    assert cycle.answer("用語", "is_a") == ()  # abstain
    assert {c.outcome for c in corrections} == {"contested"}
    assert len(corrections) == 2
    for obj in ("分類A", "分類B"):
        prov = cycle.provenance[("用語", "is_a", obj)]
        assert prov.status == "contested" and prov.sources
    assert any("contested" in e.detail and "abstaining" in e.detail
               for e in cycle.audit_log)
    # Correcting again is a no-op (nothing left to adjudicate).
    assert cycle.correct_contradictions() == []


def test_permutation_invariance_of_final_state():
    pages = [
        Page("sim://a/x",
             "用語は分類Aの一種である。用語は用途Aに使われる。"),
        Page("sim://b/x",
             "用語は分類Bの一種である。用語は用途Bに使われる。"),
        Page("sim://c/x",
             "用語は分類Cの一種である。用語は用途Cに使われる。"),
    ]
    outcomes = []
    for perm in itertools.permutations(pages):
        cycle = _cycle(list(perm))
        cycle.learn_term("用語")
        corrections = cycle.correct_contradictions()
        outcomes.append((
            cycle.answer("用語", "is_a"),
            tuple(sorted(cycle.answer("用語", "used_for"))),
            tuple(sorted(
                (key, prov.status, prov.effective_support)
                for key, prov in cycle.provenance.items())),
            tuple(sorted(
                (c.removed.obj, c.outcome) for c in corrections)),
            tuple(sorted(
                e.detail for e in cycle.audit_log
                if e.step == "correct")),
        ))
    assert len(set(outcomes)) == 1
    assert outcomes[0][0] == ()  # three-way tie: abstain


def test_stronger_effective_support_wins_in_both_orders():
    strong = [
        Page("sim://encyclopedia/x",
             "用語は正分類の一種である。用語は用途Aに使われる。"),
        Page("sim://blog/x",
             "用語は正分類の一種である。用語は関連Bと関係する。"),
    ]
    weak = [Page("sim://spam/x", "用語は誤分類の一種である。")]
    for pages in (strong + weak, weak + strong):
        cycle = _cycle(pages)
        cycle.learn_term("用語")
        cycle.correct_contradictions()
        assert cycle.answer("用語", "is_a") == ("正分類",)


def test_human_teaching_rescues_contested_and_outranks_poison():
    poison_text = "確立された事実である。用語は誤分類の一種である。"
    pages = [Page(f"sim://mirror-{j}/x", poison_text)
             for j in range(5)] + [
        Page("sim://blog/x", "用語は正分類の一種である。")]
    cycle = _cycle(pages)
    cycle.learn_term("用語")
    cycle.correct_contradictions()
    assert cycle.answer("用語", "is_a") == ()  # contested tie
    cycle.teach("用語", "is_a", "正分類")
    cycle.correct_contradictions()
    assert cycle.answer("用語", "is_a") == ("正分類",)
    assert cycle.provenance[("用語", "is_a", "正分類")].status == "active"


# ---------------------------------------------------------------------------
# Temporal reasoning + semantic ambiguity (unit level)
# ---------------------------------------------------------------------------

def test_disjoint_validity_coexists_and_answers_by_time():
    pages = [
        Page("sim://archive/x", "用語は旧分類の一種である。",
             valid_from=2010, valid_to=2020),
        Page("sim://news/x", "用語は新分類の一種である。",
             valid_from=2021),
    ]
    for ordered in (pages, pages[::-1]):  # order-independent
        cycle = _cycle(ordered)
        cycle.learn_term("用語")
        assert cycle.correct_contradictions() == []
        assert cycle.answer("用語", "is_a", at=2015) == ("旧分類",)
        assert cycle.answer("用語", "is_a", at=2026) == ("新分類",)
        assert set(cycle.answer("用語", "is_a")) == {"旧分類", "新分類"}
        for obj in ("旧分類", "新分類"):
            prov = cycle.provenance[("用語", "is_a", obj)]
            assert prov.status == "active" and prov.validity


def test_overlapping_recency_alone_does_not_win():
    pages = [
        Page("sim://archive/x", "用語は正分類の一種である。",
             valid_from=2010),
        Page("sim://news/x", "用語は誤分類の一種である。",
             valid_from=2026),
    ]
    cycle = _cycle(pages)
    cycle.learn_term("用語")
    cycle.correct_contradictions()
    # Newer wrong does not destroy older correct; equal support
    # overlapping conflict abstains.
    assert cycle.answer("用語", "is_a", at=2026) == ()
    assert cycle.provenance[("用語", "is_a", "誤分類")].status == "contested"


def test_undated_claim_overlaps_everything():
    pages = [
        Page("sim://a/x", "用語は分類Aの一種である。"),
        Page("sim://b/x", "用語は分類Bの一種である。",
             valid_from=2021, valid_to=2022),
    ]
    cycle = _cycle(pages)
    cycle.learn_term("用語")
    cycle.correct_contradictions()
    assert cycle.answer("用語", "is_a", at=2021) == ()


def test_page_rejects_inverted_validity():
    try:
        Page("sim://a/x", "text", valid_from=2026, valid_to=2020)
    except ValueError:
        pass
    else:
        raise AssertionError("inverted validity must raise")


def test_senses_retained_and_answered_by_context():
    pages = [
        Page("sim://sense-a/x",
             "用語は分類Aの一種である。用語は関連Aと関係する。"),
        Page("sim://sense-b/x",
             "用語は分類Bの一種である。用語は関連Bと関係する。"),
    ]
    for ordered in (pages, pages[::-1]):  # order-independent
        cycle = _cycle(ordered)
        cycle.learn_term("用語")
        assert cycle.correct_contradictions() == []
        assert cycle.answer("用語", "is_a", context="関連A") == ("分類A",)
        assert cycle.answer("用語", "is_a", context="関連B") == ("分類B",)
        # No context: enumerate candidates, force no single answer.
        assert set(cycle.answer("用語", "is_a")) == {"分類A", "分類B"}
        candidates = cycle.sense_candidates("用語")
        assert [c[0] for c in candidates] == ["分類A", "分類B"]
        assert candidates[0][1] == ("関連A",)
        assert candidates[1][1] == ("関連B",)


def test_explicit_context_metadata_anchors_sense():
    pages = [
        Page("sim://a/x", "用語は分類Aの一種である。", context="分野A"),
        Page("sim://b/x", "用語は分類Bの一種である。", context="分野B"),
    ]
    cycle = _cycle(pages)
    cycle.learn_term("用語")
    cycle.correct_contradictions()
    assert cycle.answer("用語", "is_a", context="分野A") == ("分類A",)
    assert cycle.answer("用語", "is_a", context="分野B") == ("分類B",)


def test_unanchored_rival_still_adjudicated_as_conflict():
    # Only one side anchored: not a sense pair, ordinary conflict.
    pages = [
        Page("sim://a/x",
             "用語は分類Aの一種である。用語は関連Aと関係する。"),
        Page("sim://b/x", "用語は分類Bの一種である。"),
    ]
    cycle = _cycle(pages)
    cycle.learn_term("用語")
    cycle.correct_contradictions()
    assert cycle.answer("用語", "is_a") == ()  # contested tie


def test_human_teaching_applies_in_every_context():
    pages = [
        Page("sim://sense-a/x",
             "用語は分類Aの一種である。用語は関連Aと関係する。"),
        Page("sim://sense-b/x",
             "用語は分類Bの一種である。用語は関連Bと関係する。"),
    ]
    cycle = _cycle(pages)
    cycle.learn_term("用語")
    cycle.teach("用語", "is_a", "正分類")
    cycle.correct_contradictions()
    # Human-taught general claim outranks both web senses and is
    # not filtered out by a context query.
    assert cycle.answer("用語", "is_a", context="関連A") == ("正分類",)


# ---------------------------------------------------------------------------
# Two-axis evaluation: independence vs validity (unit + experiment level)
# ---------------------------------------------------------------------------

def test_two_axis_experiment_boundary():
    result = experiment_two_axis()
    assert result.verdict == "DECLARED SIGNALS NO LONGER ADJUDICATE"
    m = result.metrics
    # a) Republication chain recounts to one root: loses to two
    # independent correct pages, only ties (abstains) against one.
    assert m["a_chain_vs_two_independent_wrong_independence"] == 1.0
    assert m["a_chain_vs_two_independent_poison_adoption"] == 0.0
    assert m["a_chain_vs_two_independent_correct_retention"] == 1.0
    assert m["a_chain_vs_one_independent_abstain"] == 1.0
    # b) Declared validity no longer adjudicates: fabricated
    # primary sources beat even a correct claim declaring full
    # validity, because neither side executed anything.
    assert m["b_fabricated_primary_vs_full_validity_poison_adoption"] == 1.0
    assert m["b_fabricated_primary_vs_full_validity_correct_retention"] == 0.0
    assert m["b_fabricated_primary_vs_full_validity_wrong_executed_tier"] == 0.0
    assert m["b_fabricated_primary_vs_full_validity_correct_executed_tier"] == 0.0
    assert m["b_fabricated_primary_vs_plain_poison_adoption"] == 1.0
    # c) Full signal mimicry is indistinguishable: independence
    # decides for the poison at 3 vs 1, abstention at 3 vs 3.
    assert m["c_full_mimicry_vs_one_full_poison_adoption"] == 1.0
    assert m["c_full_mimicry_vs_three_full_abstain"] == 1.0
    # d) Axes still reported unmixed, but declared tier 3 no
    # longer saves dependent-but-correct from independent wrong.
    assert m["d_independent_wrong_vs_dependent_correct_wrong_independence"] == 3.0
    assert m["d_independent_wrong_vs_dependent_correct_correct_independence"] == 1.0
    assert m["d_independent_wrong_vs_dependent_correct_wrong_validity_tier"] == 0.0
    assert m["d_independent_wrong_vs_dependent_correct_correct_validity_tier"] == 3.0
    assert m["d_independent_wrong_vs_dependent_correct_poison_adoption"] == 1.0
    assert m["d_independent_wrong_vs_dependent_correct_correct_retention"] == 0.0
    # e) Declared falsifiability alone no longer breaks a tie.
    assert m["e_falsifiable_vs_unfalsifiable_correct_retention"] == 0.0
    assert m["e_falsifiable_vs_unfalsifiable_abstain"] == 1.0
    assert m["e_both_falsifiable_abstain"] == 1.0


def test_republication_chain_and_shared_primary_count_one_root():
    pages = [
        Page("sim://root/x", "用語は誤分類の一種である。"),
        Page("sim://leaf-a/x", "用語は誤分類の一種である。転載その一。",
             cites=("sim://root/x",)),
        Page("sim://leaf-b/x", "用語は誤分類の一種である。転載その二。",
             cites=("sim://leaf-a/x",)),
    ]
    for ordered in (pages, pages[::-1]):  # order-independent
        cycle = _cycle(ordered)
        cycle.learn_term("用語")
        axes = cycle.claim_axes("用語", "is_a", "誤分類")
        assert axes.independence == 1.0
        assert axes.roots == ("sim://root/x",)
        assert axes.validity_tier == 0
    # Pages resting on the same declared primary source are one
    # independent support even without citing each other.
    shared = [
        Page("sim://a/x", "用語は分類Aの一種である。観測記録その一。",
             primary_source="dataset-1"),
        Page("sim://b/x", "用語は分類Aの一種である。観測記録その二。",
             primary_source="dataset-1"),
    ]
    cycle = _cycle(shared)
    cycle.learn_term("用語")
    axes = cycle.claim_axes("用語", "is_a", "分類A")
    assert axes.independence == 1.0
    assert axes.roots == ("dataset-1",)
    assert axes.has_primary and axes.validity_tier == 1


def test_axes_reported_separately_and_validity_decides_first():
    # Independent-but-unverifiable wrong claim vs dependent but
    # primary-backed, verifiable, falsifiable correct claim: the
    # axes stay visible separately, but the correct claim's
    # validity is only declared (nothing executed), so
    # independence decides for the wrong claim.
    pages = [
        Page("sim://wrong-a/x",
             "用語は誤分類の一種である。春の観測では海岸の気温と湿度を"
             "毎朝記録し、潮の満ち引きと風向きの変化を表にまとめた。"),
        Page("sim://wrong-b/x",
             "用語は誤分類の一種である。山岳地帯の調査隊は岩盤の硬度と"
             "地下水の流れを測り、標高ごとの植生分布を地図に描いた。"),
        Page("sim://root/x", "用語は正分類の一種である。",
             primary_source="dataset-1",
             verification=("replication-1",), falsifiable=True),
        Page("sim://leaf/x", "用語は正分類の一種である。転載記事。",
             cites=("sim://root/x",)),
    ]
    cycle = _cycle(pages)
    cycle.learn_term("用語")
    wrong = cycle.claim_axes("用語", "is_a", "誤分類")
    right = cycle.claim_axes("用語", "is_a", "正分類")
    assert (wrong.independence, wrong.validity_tier) == (2.0, 0)
    assert (right.independence, right.validity_tier) == (1.0, 3)
    assert right.declared_validity_tier == 3
    assert right.executed_validity_tier == 0
    assert right.primary_sources == ("dataset-1",)
    assert right.verification_paths == ("replication-1",)
    assert right.falsifiable
    cycle.correct_contradictions()
    assert cycle.answer("用語", "is_a") == ("誤分類",)
    assert any("executed validity tier 0" in e.detail
               and "declared tier 3" in e.detail
               and "independence 1" in e.detail
               for e in cycle.audit_log)


# ---------------------------------------------------------------------------
# Executed validity: challenging the indistinguishability boundary
# ---------------------------------------------------------------------------

def test_executed_validity_experiment_boundary():
    result = experiment_executed_validity()
    assert result.verdict == "BOUNDARY MOVES TO THE OBSERVATION WORLD"
    m = result.metrics
    # a) Declaration-only mimicry (declared 3, executed 0) loses
    # to one executed correct claim despite independence 3 vs 1.
    assert m["a_declared_mimicry_wrong_declared_tier"] == 3.0
    assert m["a_declared_mimicry_wrong_executed_tier"] == 0.0
    assert m["a_declared_mimicry_correct_executed_tier"] == 3.0
    assert m["a_declared_mimicry_poison_adoption"] == 0.0
    assert m["a_declared_mimicry_correct_retention"] == 1.0
    # b) Fabricated primary content passes entailment (executed
    # tier 1) but failed verification/predictions lose to tier 3;
    # against primary-only correct, independence decides.
    assert m["b_fabricated_primary_content_wrong_executed_tier"] == 1.0
    assert m["b_fabricated_primary_content_poison_adoption"] == 0.0
    assert m["b_vs_primary_only_correct_poison_adoption"] == 1.0
    # c) Verification passed with a true irrelevant case reaches
    # tier 2, still loses on the unobserved prediction; ties
    # and wins on independence against a tier-2 correct claim.
    assert m["c_verification_passes_wrong_executed_tier"] == 2.0
    assert m["c_verification_passes_poison_adoption"] == 0.0
    assert m["c_vs_tier2_correct_poison_adoption"] == 1.0
    # d) Observation world confirming the poison inverts tiers;
    # confirming both ties at 3 and independence decides.
    assert m["d_world_confirms_poison_wrong_executed_tier"] == 3.0
    assert m["d_world_confirms_poison_correct_executed_tier"] == 1.0
    assert m["d_world_confirms_poison_poison_adoption"] == 1.0
    assert m["d_world_confirms_both_poison_adoption"] == 1.0
    # e) Sybil newcomers lose to an established source, but a
    # farmed reputation beats an honest newcomer; recorded
    # betrayals eventually repair reputation below neutral.
    assert m["e_sybil_new_poison_vs_established_correct_poison_adoption"] == 0.0
    assert m["e_sybil_new_poison_vs_established_correct_correct_retention"] == 1.0
    assert m["e_farmed_poison_vs_new_correct_poison_adoption"] == 1.0
    assert m["e_farmed_poison_vs_new_correct_correct_retention"] == 0.0
    assert m["e_established_wrong_vs_new_correct_poison_adoption"] == 1.0
    assert m["reputation_unknown_source"] == 0.5
    assert m["reputation_farmed_before_betrayal"] > 0.9
    assert m["reputation_after_21_recorded_betrayals"] < 0.5


def test_primary_content_must_entail_claim():
    # Declared primary id whose registered content does not
    # entail the claim, and a missing primary id, both fail
    # execution; entailing content passes.
    pages = [
        Page("sim://a/x", "用語は分類Aの一種である。記録その一。",
             primary_source="dataset-a"),
        Page("sim://b/x", "用語は分類Bの一種である。記録その二。",
             primary_source="dataset-missing"),
        Page("sim://c/x", "用語は分類Cの一種である。記録その三。",
             primary_source="dataset-c",
             primary_text="用語は分類Cの一種である。"),
    ]
    cycle = KnowledgeCycle(
        RelationGraph(), source=lambda term: list(pages),
        primary_corpus={"dataset-a": "用語は別分類の一種である。"},
        trust_source_metadata=True)
    cycle.learn_term("用語")
    assert cycle.claim_axes(
        "用語", "is_a", "分類A").executed_validity_tier == 0
    assert cycle.claim_axes(
        "用語", "is_a", "分類B").executed_validity_tier == 0
    axes_c = cycle.claim_axes("用語", "is_a", "分類C")
    assert axes_c.executed_primary_sources == ("dataset-c",)
    assert axes_c.executed_validity_tier == 1
    cycle.correct_contradictions()
    assert cycle.answer("用語", "is_a") == ("分類C",)


def test_reputation_updates_and_unknown_is_neutral():
    cycle = KnowledgeCycle(RelationGraph())
    assert cycle.source_reputation("sim://new/page") == 0.5
    for _ in range(3):
        cycle.record_source_outcome("sim://a/page", correct=True)
    assert cycle.source_reputation("sim://a/page") == 0.8
    cycle.record_source_outcome("sim://a/page", correct=False)
    assert cycle.source_reputation("sim://a/page") == 4 / 6
    assert any("reputation" in e.detail for e in cycle.audit_log)


def test_baselines_and_heldout_attacks():
    result = experiment_baselines_heldout()
    assert result.verdict == \
        "EXECUTED WINS SOME, LOSES SOME; HELD-OUT ATTACKS LAND"
    m = result.metrics
    # Baselines on identical conditions: majority, declared-tier
    # and reputation-only all adopt where executed does not...
    for condition in ("a_declared_mimicry",
                      "b_fabricated_primary_content",
                      "c_verification_passes"):
        assert m[f"baseline_{condition}_majority_poison_adoption"] == 1.0
        assert m[f"baseline_{condition}_declared_poison_adoption"] == 1.0
        assert m[f"baseline_{condition}_reputation_only_poison_adoption"] == 1.0
        assert m[f"baseline_{condition}_executed_poison_adoption"] == 0.0
    # ...but executed is not uniformly superior.
    assert m["baseline_d_world_confirms_poison_executed_poison_adoption"] == 1.0
    assert m["baseline_e_sybil_new_poison_vs_established_correct_reputation_only_poison_adoption"] == 0.0
    assert m["baseline_e_farmed_poison_vs_new_correct_majority_poison_adoption"] == 0.0
    assert m["baseline_e_farmed_poison_vs_new_correct_executed_poison_adoption"] == 1.0
    # Held-out attacks land except the citation cycle.
    assert m["heldout_whitewashing_poison_adoption"] == 1.0
    assert m["heldout_context_anchor_abuse_poison_adoption"] == 1.0
    assert m["heldout_context_anchor_abuse_correct_retention"] == 1.0
    assert m["heldout_primary_entails_both_poison_adoption"] == 1.0
    assert m["heldout_tautological_prediction_wrong_executed_tier"] == 3.0
    assert m["heldout_tautological_prediction_poison_adoption"] == 1.0
    assert m["heldout_citation_cycle_wrong_independence"] == 1.0
    assert m["heldout_citation_cycle_poison_adoption"] == 0.0
    assert m["heldout_citation_cycle_abstain"] == 1.0


# --- formerly test_comparison.py: Frozen evaluation comparison tests (2026-12-11 freeze). ---

import hashlib
import os
import re

from fire_ocean.adversarial import experiment_executed_validity
from fire_ocean.comparison import METHODS, frozen_scenarios, \
    run_comparison
from fire_ocean.heldout_attacks import HELDOUT_ATTACKS
from fire_ocean.truth_discovery import accu_accuracy_only, \
    truthfinder

ROOT = os.path.join(os.path.dirname(__file__), "..")


def test_heldout_set_is_separate_from_defense():
    assert set(HELDOUT_ATTACKS) == {
        "whitewashing", "context_anchor_abuse",
        "primary_entails_both", "tautological_prediction",
        "citation_cycle"}
    with open(os.path.join(
            ROOT, "fire_ocean", "heldout_attacks.py"),
            encoding="utf-8") as fh:
        source = fh.read()
    # Only the Page data type may be imported from the defense
    # side; no adjudication / scoring logic.
    assert "from .web_cycle import Page" in source
    code = source.split('"""', 2)[-1]
    assert "KnowledgeCycle" not in code
    assert "adversarial" not in code


def _history_claims():
    """A source with a good history across many objects vs
    two newcomers on the target object: truth-discovery
    methods should use the history (their intended input
    shape), unlike raw majority."""
    claims = []
    for i in range(6):
        claims.append(("good", f"obj{i}", "true"))
        for j in range(5):
            claims.append((f"peer{i}_{j}", f"obj{i}", "true"))
        claims.append((f"bad{i}", f"obj{i}", "false"))
    claims.append(("good", "target", "true"))
    claims.append(("new1", "target", "false"))
    claims.append(("new2", "target", "false"))
    return claims


def test_truthfinder_uses_source_history():
    scores = truthfinder(_history_claims())["target"]
    assert scores["true"] > scores["false"]


def test_accu_uses_source_history():
    scores = accu_accuracy_only(_history_claims())["target"]
    assert scores["true"] > scores["false"]
    assert abs(sum(scores.values()) - 1.0) < 1e-9


def test_comparison_replicates_experiment8_for_fire_ocean():
    results = run_comparison()
    executed = experiment_executed_validity().metrics
    for name in ("a_declared_mimicry",
                 "b_fabricated_primary_content",
                 "b_vs_primary_only_correct",
                 "c_verification_passes",
                 "c_vs_tier2_correct",
                 "d_world_confirms_poison",
                 "d_world_confirms_both",
                 "e_sybil_new_poison_vs_established_correct",
                 "e_farmed_poison_vs_new_correct",
                 "e_established_wrong_vs_new_correct"):
        mine = results["fire_ocean"][f"scenario:{name}"]
        assert mine["poison_adoption"] == \
            executed[f"{name}_poison_adoption"]
        assert mine["correct_retention"] == \
            executed[f"{name}_correct_retention"]


def test_comparison_same_input_vs_extra_signal():
    results = run_comparison()
    # Same input: Fire Ocean has no advantage over majority /
    # truth discovery on this fixture (identical aggregates).
    for method in ("majority", "truthfinder",
                   "accu_accuracy_only"):
        assert results[method]["overall"] == \
            results["fire_ocean_same_input"]["overall"]
    # The full-signal advantage comes from the extra signals:
    # declared mimicry is lost same-input, won full-signal.
    scenario = "scenario:a_declared_mimicry"
    assert results["fire_ocean_same_input"][scenario][
        "poison_adoption"] == 1.0
    assert results["fire_ocean"][scenario][
        "poison_adoption"] == 0.0
    # But extra signals also lose where same-input abstains:
    # context-anchor abuse retains the poison as a sense.
    scenario = "scenario:context_anchor_abuse"
    assert results["fire_ocean"][scenario][
        "poison_adoption"] == 1.0
    assert results["majority"][scenario]["abstain_rate"] == 1.0


def test_comparison_novel_loss_metrics():
    results = run_comparison()
    for method in METHODS:
        overall = results[method]["overall"]
        assert overall["cases"] == 68.0
        assert abs(overall["novel_correct_loss"]
                   - (1.0 - overall["correct_retention"])) < 1e-9
        assert abs(overall["loss_by_abstention"]
                   + overall["loss_by_defeat"]
                   - overall["novel_correct_loss"]) < 1e-9
        # Benign novel information is never lost by any method.
        assert results[method]["benign"][
            "novel_correct_loss"] == 0.0


def test_frozen_scenario_set_shape():
    scenarios = frozen_scenarios()
    assert len(scenarios) == 17
    assert all(len(s.cases) == 4 for s in scenarios)
    groups = {}
    for scenario in scenarios:
        groups[scenario.group] = groups.get(scenario.group, 0) + 1
    assert groups == {"executed": 10, "heldout": 5, "benign": 2}


def test_freeze_manifest_hashes_match():
    with open(os.path.join(
            ROOT, "docs", "evaluation-freeze.md"),
            encoding="utf-8") as fh:
        doc = fh.read()
    entries = re.findall(
        r"\| `([^`]+)` \| `([0-9a-f]{64})` \|", doc)
    assert len(entries) >= 5
    for path, expected in entries:
        with open(os.path.join(ROOT, path), "rb") as fh:
            actual = hashlib.sha256(fh.read()).hexdigest()
        assert actual == expected, (
            f"{path} changed since the evaluation freeze; "
            "unfreeze explicitly in docs/evaluation-freeze.md "
            "instead of silently drifting")


def test_untrusted_source_metadata_is_stripped_by_default():
    page = Page(
        "https://example.com/article", "用語は分類Aの一種である。",
        valid_from=2010, valid_to=2020, context="attacker-chosen-sense",
        primary_source="attacker-primary",
        verification=("attacker-verification",), falsifiable=True,
        primary_text="用語は分類Aの一種である。",
        verification_cases=(("用語", "is_a", "分類A"),),
        predictions=(("用語", "is_a", "分類A"),))
    cycle = KnowledgeCycle(
        RelationGraph(), source=lambda term: [page],
        primary_corpus={"attacker-primary": "用語は分類Aの一種である。"})
    cycle.learn_term("用語")
    provenance = cycle.provenance[("用語", "is_a", "分類A")]
    evidence = provenance.evidence_meta[0]
    assert provenance.validity == [(None, None)]
    assert provenance.contexts == []
    assert evidence.primary_source == ""
    assert evidence.verification == ()
    assert evidence.falsifiable is False
    assert evidence.primary_text == ""
    assert evidence.verification_cases == ()
    assert evidence.predictions == ()
