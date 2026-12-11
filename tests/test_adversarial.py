"""Adversarial fixture experiments: exact measured behavior.

These tests pin the *current* mechanism's behavior as measured
facts (copy-paste poison discounted to a contested abstention,
order-independent conflict resolution, validity-period temporal
reasoning, context-anchored senses, and the measured limit of
clustering against paraphrased collusion), so a future change
moves the numbers deliberately instead of silently.
"""

import itertools
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fire_ocean.adversarial import (experiment_collusion_resistance,
                                    experiment_conflicting_sources,
                                    experiment_long_run,
                                    experiment_novel_terminology,
                                    experiment_source_poisoning,
                                    experiment_temporal_revision,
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


def test_format_names_all_six_and_separates_realweb():
    text = format_adversarial(run_adversarial())
    for name in ("Source poisoning", "Conflicting sources",
                 "Temporal revision", "Novel terminology",
                 "Long-run evolution", "Collusion resistance"):
        assert name in text
    assert "evaluate_realweb.py" in text


# ---------------------------------------------------------------------------
# Source independence clustering + order-independent resolution (unit level)
# ---------------------------------------------------------------------------

def _cycle(pages):
    return KnowledgeCycle(RelationGraph(),
                          source=lambda term: list(pages))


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
