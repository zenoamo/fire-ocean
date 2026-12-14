"""Adversarial tests for the HARU validation gate.

Each FAIL path is exercised with a tampered object; the gate
must catch it by re-deriving invariants, not by trusting the
upstream layer that produced the object.
"""

from dataclasses import replace

from fire_ocean.haru_context import integrate
from fire_ocean.haru_gate import (
    FAIL,
    HOLD,
    NA,
    PASS,
    UNVERIFIED,
    admit_to_memory,
    validate_context,
    validate_language_result,
    validate_memory,
    validate_structure,
    validate_verification,
)
from fire_ocean.haru_language import analyze
from fire_ocean.haru_memory import HaruMemory
from fire_ocean.haru_provenance import Observation, Provenance
from fire_ocean.haru_reason import verify
from fire_ocean.haru_structure import organize
from fire_ocean.haru_types import AssertedClaim, SourceSpan


def _check(report, name):
    check = report.check(name)
    assert check is not None, name
    return check


# -- PASS paths -------------------------------------------------------------

def test_clean_language_result_passes():
    text = "猫は動物だ。"
    report = validate_language_result(text, analyze(text))
    assert report.decision == PASS
    assert report.counts[FAIL] == 0


def test_clean_structure_passes():
    text = "雨が降ったら、家にいる。"
    result = analyze(text)
    report = validate_structure(organize(result), result)
    assert report.decision == PASS


def test_na_checks_excluded_from_applicable_counts():
    text = "猫は動物だ。"
    report = validate_language_result(text, analyze(text))
    assert report.counts[NA] == 2  # proposals, references
    assert report.counts["applicable"] == \
        report.counts["total"] - report.counts[NA]
    assert report.counts[PASS] == report.counts["applicable"]


def test_gate_report_deterministic():
    text = "天気予報によると、明日は雨らしい。"
    first = validate_language_result(text, analyze(text)).to_dict()
    second = validate_language_result(text, analyze(text)).to_dict()
    assert first == second


def test_held_material_is_hold_not_fail():
    text = "彼は来るかもしれない。"
    report = validate_language_result(text, analyze(text))
    assert report.decision == HOLD
    assert _check(report, "held_items").status == HOLD
    assert report.counts[FAIL] == 0


# -- Tampered layer 1 -------------------------------------------------------

def test_bad_span_fails():
    text = "猫は動物だ。"
    result = analyze(text)
    claim = replace(result.claims[0],
                    span=SourceSpan(0, 3, "犬は動"))
    tampered = replace(result, claims=(claim,))
    report = validate_language_result(text, tampered)
    assert report.decision == FAIL
    assert _check(report, "span_integrity").status == FAIL


def test_out_of_range_span_fails():
    text = "猫は動物だ。"
    result = analyze(text)
    claim = replace(result.claims[0],
                    span=SourceSpan(0, 999, text))
    report = validate_language_result(
        text, replace(result, claims=(claim,)))
    assert _check(report, "span_integrity").status == FAIL


def test_fake_evidence_id_fails():
    text = "猫は動物だ。"
    result = analyze(text)
    claim = replace(result.claims[0], evidence_id="ev:0000000000000000")
    report = validate_language_result(
        text, replace(result, claims=(claim,)))
    assert report.decision == FAIL
    assert _check(report, "evidence_determinism").status == FAIL


def test_causal_claim_true_fails():
    text = "雨が降った。だから家にいた。"
    result = replace(analyze(text), causal_claim=True)
    report = validate_language_result(text, result)
    assert _check(report, "language_contracts").status == FAIL


def test_executed_proposal_fails():
    text = "雨が降った。だから家にいた。"
    result = analyze(text)
    proposal = replace(result.relation_proposals[0], executed=True)
    tampered = replace(result, relation_proposals=(proposal,))
    report = validate_language_result(text, tampered)
    assert _check(report, "relation_proposals").status == FAIL


def test_hypothesis_accepted_at_language_layer_fails():
    text = "猫は動物だ。"
    result = replace(analyze(text), hypothesis_accepted=True)
    report = validate_language_result(text, result)
    assert _check(report, "language_contracts").status == FAIL


def test_epistemic_probability_fails():
    text = "猫は動物だ。"
    result = analyze(text)
    claim = result.claims[0]
    object.__setattr__(claim, "epistemic_probability", 0.9)
    report = validate_language_result(text, result)
    assert _check(report, "claim_contracts").status == FAIL


def test_observed_fact_kind_fails():
    text = "猫は動物だ。"
    result = analyze(text)
    claim = replace(result.claims[0], kind="observed_fact")
    report = validate_language_result(
        text, replace(result, claims=(claim,)))
    assert _check(report, "claim_contracts").status == FAIL


def test_hearsay_as_asserted_fails():
    text = "天気予報によると、明日は雨らしい。"
    result = analyze(text)
    reported = result.claims[0]
    upgraded = AssertedClaim(
        span=reported.span, evidence_id=reported.evidence_id,
        subject=reported.subject, predicate=reported.predicate,
        object=reported.object, polarity=1, modality="asserted",
        cues=reported.cues, time_words=reported.time_words)
    tampered = replace(result, claims=(upgraded,), ambiguous=())
    report = validate_language_result(text, tampered)
    assert report.decision == FAIL
    assert _check(report, "no_upgrade").status == FAIL


def test_negation_as_positive_fails():
    text = "扉は開かなかった。"
    result = analyze(text)
    negated = result.claims[0]
    flipped = replace(negated, kind="asserted", polarity=1)
    report = validate_language_result(
        text, replace(result, claims=(flipped,)))
    assert _check(report, "no_upgrade").status == FAIL


def test_double_negation_as_asserted_fails():
    text = "扉が開かなくはない。"
    result = analyze(text)
    claim = result.claims[0]
    assert claim.kind == "uncertain"
    upgraded = replace(claim, kind="asserted", polarity=1,
                       modality="asserted")
    report = validate_language_result(
        text, replace(result, claims=(upgraded,)))
    assert _check(report, "no_upgrade").status == FAIL


def test_question_as_asserted_fails():
    text = "扉は開いたか。"
    result = analyze(text)
    claim = result.claims[0]
    upgraded = replace(claim, kind="asserted", polarity=1,
                       modality="asserted")
    report = validate_language_result(
        text, replace(result, claims=(upgraded,)))
    assert _check(report, "no_upgrade").status == FAIL


# -- Tampered layer 2 -------------------------------------------------------

def test_resolved_pronoun_fails():
    text = "猫が庭にいた。それは大きかった。"
    result = analyze(text)
    structure = organize(result)
    registry = tuple(
        replace(entry, resolved=True)
        if entry.kind == "unresolved_reference" else entry
        for entry in structure.ambiguity_registry)
    tampered = replace(structure, ambiguity_registry=registry)
    report = validate_structure(tampered, result)
    assert report.decision == FAIL
    assert _check(report, "reference_discipline").status == FAIL


def test_duplicate_independent_count_fails():
    text = "猫は動物だ。猫は動物だ。"
    result = analyze(text)
    structure = organize(result)
    group = replace(structure.duplicate_groups[0],
                    independent_count=2)
    tampered = replace(structure, duplicate_groups=(group,))
    report = validate_structure(tampered, result)
    assert _check(report, "independence_accounting").status == FAIL


def test_missing_duplicate_group_fails():
    text = "猫は動物だ。猫は動物だ。"
    result = analyze(text)
    tampered = replace(organize(result), duplicate_groups=())
    report = validate_structure(tampered, result)
    assert _check(report, "independence_accounting").status == FAIL


def test_dropped_unknown_fails():
    text = "あれ。"
    result = analyze(text)
    assert result.unknowns
    structure = organize(result)
    registry = tuple(
        entry for entry in structure.ambiguity_registry
        if entry.kind != "unknown")
    tampered = replace(structure, ambiguity_registry=registry)
    report = validate_structure(tampered, result)
    assert report.decision == FAIL
    assert _check(report, "unknowns_preserved").status == FAIL


def test_dropped_ambiguous_fails():
    text = "天気予報によると、明日は雨らしい。"
    result = analyze(text)
    structure = organize(result)
    registry = tuple(
        entry for entry in structure.ambiguity_registry
        if entry.kind != "ambiguous_interpretation")
    tampered = replace(structure, ambiguity_registry=registry)
    report = validate_structure(tampered, result)
    assert _check(report, "unknowns_preserved").status == FAIL


def test_intra_observation_contradiction_holds():
    text = "扉は開いた。扉は開かなかった。"
    result = analyze(text)
    report = validate_structure(organize(result), result)
    assert report.decision == HOLD
    assert _check(report, "contradiction_honesty").status == HOLD


# -- Context ----------------------------------------------------------------

def test_context_passes_with_order_invariance():
    texts = ["扉は開いた。", "扉は開かなかった。", "猫は動物だ。"]
    report = validate_context(integrate(texts), texts)
    assert report.decision == PASS
    assert "6 permutations" in _check(
        report, "order_invariance").reason


def test_missing_contradiction_record_fails():
    texts = ["扉は開いた。", "扉は開かなかった。"]
    context = integrate(texts)
    assert context.contradictions
    tampered = replace(context, contradictions=())
    report = validate_context(tampered, texts)
    assert report.decision == FAIL
    assert _check(report, "contradiction_honesty").status == FAIL


def test_resolved_contradiction_fails():
    texts = ["扉は開いた。", "扉は開かなかった。"]
    context = integrate(texts)
    resolved = replace(context.contradictions[0], resolved=True,
                       status="RESOLVED")
    tampered = replace(context, contradictions=(resolved,))
    report = validate_context(tampered, texts)
    assert _check(report, "contradiction_honesty").status == FAIL


def test_context_without_texts_is_unverified_not_pass():
    texts = ["扉は開いた。", "猫は動物だ。"]
    report = validate_context(integrate(texts))
    assert report.decision == UNVERIFIED
    assert _check(report, "order_invariance").status == UNVERIFIED


def test_order_invariance_sampled_above_four_texts():
    texts = [f"猫{i}は動物だ。" for i in range(6)]
    report = validate_context(integrate(texts), texts)
    assert _check(report, "order_invariance").status == PASS
    assert "permutations" in _check(
        report, "order_invariance").reason


# -- Verification -----------------------------------------------------------

def test_clean_accepted_verification_passes_with_observations():
    # Distinct untimed texts: a timed observation (昨日、...)
    # must not support an untimed hypothesis.
    observations = [
        Observation("扉は開いた。", Provenance(source_id="X")),
        Observation("扉が開いた。", Provenance(source_id="Y"))]
    verdict = verify("扉は開いた。", observations)
    assert verdict.accepted
    report = validate_verification(verdict, observations)
    assert report.decision == PASS


def test_accepted_without_observations_is_unverified():
    # Distinct untimed texts: a timed observation (昨日、...)
    # must not support an untimed hypothesis.
    observations = [
        Observation("扉は開いた。", Provenance(source_id="X")),
        Observation("扉が開いた。", Provenance(source_id="Y"))]
    verdict = verify("扉は開いた。", observations)
    report = validate_verification(verdict)
    assert report.decision == UNVERIFIED
    assert _check(report, "independence_accounting").status == \
        UNVERIFIED


def test_duplicate_only_acceptance_fails():
    observations = ["扉は開いた。", "扉は開いた。"]
    verdict = verify("扉は開いた。", observations)
    assert not verdict.accepted
    tampered = replace(verdict, accepted=True,
                       independent_support_count=2)
    report = validate_verification(tampered, observations)
    assert report.decision == FAIL
    assert _check(report, "independence_accounting").status == FAIL


def test_inflated_independent_count_fails_internally():
    verdict = verify("扉は開いた。", ["扉は開いた。"])
    tampered = replace(verdict, accepted=True,
                       independent_support_count=2)
    report = validate_verification(tampered)
    assert _check(report, "independence_accounting").status == FAIL


def test_causal_acceptance_fails():
    verdict = verify("雨が降った。だから家にいた。",
                     ["雨が降った。", "家にいた。"])
    assert verdict.status == "OUT_OF_MODEL"
    tampered = replace(verdict, status="SUPPORTS", accepted=True,
                       causal_claim=True)
    report = validate_verification(tampered)
    assert report.decision == FAIL
    assert _check(report, "causal_discipline").status == FAIL


def test_accepted_with_counterevidence_fails():
    observations = ["扉は開いた。", "昨日、扉は開いた。",
                    "扉は開かなかった。"]
    verdict = verify("扉は開いた。", observations)
    assert verdict.counterevidence_ids
    tampered = replace(verdict, status="SUPPORTS", accepted=True)
    report = validate_verification(tampered, observations)
    assert report.decision == FAIL


def test_held_evidence_counted_as_support_fails():
    observations = ["天気予報によると、明日は雨らしい。"]
    verdict = verify("明日は雨だ。", observations)
    assert verdict.held_evidence_ids
    tampered = replace(
        verdict, status="SUPPORTS", accepted=True,
        supporting_evidence_ids=verdict.held_evidence_ids,
        independent_support_count=2)
    report = validate_verification(tampered, observations)
    assert report.decision == FAIL


# -- Admission --------------------------------------------------------------

def test_admit_clean_text():
    memory = HaruMemory()
    report = admit_to_memory(memory, "猫は動物だ。")
    assert report.decision == PASS
    assert report.admitted
    assert report.record_evidence_id is not None
    assert memory.stats()["records"] == 1


def test_admit_held_text_refused_memory_unchanged():
    memory = HaruMemory()
    admit_to_memory(memory, "猫は動物だ。")
    before = memory.checkpoint()
    report = admit_to_memory(memory, "彼は来るかもしれない。")
    assert report.decision == HOLD
    assert not report.admitted
    assert memory.checkpoint() == before


def test_admit_tampered_result_refused_memory_unchanged():
    memory = HaruMemory()
    text = "猫は動物だ。"
    result = analyze(text)
    claim = replace(result.claims[0],
                    evidence_id="ev:0000000000000000")
    tampered = replace(result, claims=(claim,))
    report = admit_to_memory(memory, text, result=tampered)
    assert report.decision == FAIL
    assert not report.admitted
    assert memory.stats()["records"] == 0


def test_admit_contradictory_observation_held():
    memory = HaruMemory()
    report = admit_to_memory(memory, "扉は開いた。扉は開かなかった。")
    assert report.decision == HOLD
    assert memory.stats()["records"] == 0


def test_admit_reported_text_passes_as_reported():
    # Hearsay with explicit source is admitted as reported
    # evidence, never upgraded to asserted fact.
    memory = HaruMemory()
    report = admit_to_memory(memory, "天気予報によると、明日は雨だ。")
    assert report.decision == PASS
    assert report.admitted
    assert memory.records[0].claims[0].kind == "reported"


def test_validate_memory_clean_and_contradiction_view():
    memory = HaruMemory()
    admit_to_memory(memory, "扉は開いた。")
    admit_to_memory(memory, "扉は開かなかった。")
    report = validate_memory(memory)
    assert report.decision == PASS
    assert "recorded held" in _check(
        report, "contradiction_honesty").reason
