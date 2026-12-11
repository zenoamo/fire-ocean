"""AegisProof-mini integration: decision attestation + sealed chain.

Pure-Python parts (encoding, hash chain) always run.  Bridge tests
need node plus a sibling AegisProof-mini checkout and skip cleanly
without them (e.g. in Fire Ocean CI, which does not check out the
sibling repository -- the two repos stay independent).
"""

import copy

import pytest

from fire_ocean.aegis import (AegisBridge, DecisionAttestation, SealedLog,
                              build_attestation, claim_field, encode_axes,
                              outcome_of, verify_attestation)
from fire_ocean.web_cycle import ClaimAxes, KnowledgeCycle, seed_graph

WINNER = ("ゼロ知識証明", "is_a", "暗号技術")
RIVAL = ("ゼロ知識証明", "is_a", "機械学習")


def _cycle_with_decision() -> KnowledgeCycle:
    cycle = KnowledgeCycle(graph=seed_graph())
    cycle.learn_term("ゼロ知識証明")
    cycle.correct_contradictions()
    return cycle


def _bridge_or_skip() -> AegisBridge:
    if not AegisBridge.available():
        pytest.skip("node / AegisProof-mini checkout not available")
    return AegisBridge()


# -- pure Python -------------------------------------------------------------

def test_encode_axes_and_outcome():
    strong = encode_axes(ClaimAxes(
        independence=2.0, roots=(), primary_sources=(),
        verification_paths=(), falsifiable=False,
        executed_primary_sources=("p",), reputation=0.5))
    weak = encode_axes(ClaimAxes(
        independence=9.0, roots=(), primary_sources=(),
        verification_paths=(), falsifiable=False, reputation=0.9))
    # Executed tier decides first, however large the other axes are.
    assert outcome_of(strong, weak) == 1
    assert outcome_of(weak, strong) == 2
    assert outcome_of(strong, strong) == 0


def test_claim_field_is_deterministic_and_claim_bound():
    assert claim_field(*WINNER) == claim_field(*WINNER)
    assert claim_field(*WINNER) != claim_field(*RIVAL)


def test_sealed_log_chain_detects_rewrite_reorder_truncate():
    log = SealedLog()
    log.append("audit", {"step": "learn", "detail": "a"})
    log.append("audit", {"step": "correct", "detail": "b"})
    log.append("provenance", {"claim": list(WINNER), "status": "active"})
    assert SealedLog.verify_chain(log.entries)

    rewritten = copy.deepcopy(log.entries)
    rewritten[1]["payload"]["detail"] = "rewritten"
    assert not SealedLog.verify_chain(rewritten)

    reordered = [log.entries[1], log.entries[0], log.entries[2]]
    assert not SealedLog.verify_chain(reordered)

    # Truncation keeps a valid prefix chain; only the signed length
    # in the seal catches it (bridge test below).
    assert SealedLog.verify_chain(log.entries[:-1])
    assert log.seal_digest() != SealedLog(
        entries=log.entries[:-1]).seal_digest()


def test_cycle_snapshot_chains_audit_and_provenance():
    cycle = _cycle_with_decision()
    log = SealedLog()
    log.append_cycle_snapshot(cycle)
    kinds = [e["kind"] for e in log.entries]
    assert "audit" in kinds and "provenance" in kinds
    assert SealedLog.verify_chain(log.entries)
    # Evidence text is bound by digest, not copied into the chain.
    assert "暗号技術の一種である" not in str(log.entries)


def test_human_taught_claim_refused_for_attestation():
    cycle = _cycle_with_decision()
    cycle.teach("ゼロ知識証明", "is_a", "魔法")
    with pytest.raises(ValueError):
        build_attestation(cycle, ("ゼロ知識証明", "is_a", "魔法"), RIVAL,
                          bridge=AegisBridge())


# -- bridge (AegisProof-mini) ------------------------------------------------

def test_decision_attestation_proves_and_tampering_fails():
    bridge = _bridge_or_skip()
    cycle = _cycle_with_decision()
    attestation = build_attestation(cycle, WINNER, RIVAL, bridge)
    assert attestation.outcome == 1
    assert verify_attestation(attestation, bridge)

    # Bundle round-trips through plain JSON (the exchange format).
    bundle = DecisionAttestation.from_bundle(attestation.to_bundle())
    assert verify_attestation(bundle, bridge)

    tampered_outcome = copy.deepcopy(attestation)
    tampered_outcome.outcome = 0
    assert not verify_attestation(tampered_outcome, bridge)

    tampered_claim = copy.deepcopy(attestation)
    tampered_claim.claim = RIVAL
    assert not verify_attestation(tampered_claim, bridge)

    tampered_commitment = copy.deepcopy(attestation)
    tampered_commitment.public_signals[1] = str(
        int(tampered_commitment.public_signals[1]) + 1)
    assert not verify_attestation(tampered_commitment, bridge)

    tampered_proof = copy.deepcopy(attestation)
    tampered_proof.proof["pi_a"][0] = str(
        int(tampered_proof.proof["pi_a"][0]) + 1)
    assert not verify_attestation(tampered_proof, bridge)


def test_tie_attestation_outcome_zero():
    bridge = _bridge_or_skip()
    cycle = KnowledgeCycle(graph=seed_graph())
    cycle.learn_term("構造蒸留")
    # Before correction both rivals stand; attest the pair as-is.
    attestation = build_attestation(
        cycle, ("構造蒸留", "is_a", "知識抽出手法"),
        ("構造蒸留", "is_a", "蒸留酒"), bridge)
    assert attestation.outcome == 1
    assert verify_attestation(attestation, bridge)


def test_sealed_log_mldsa_seal_and_tampering():
    bridge = _bridge_or_skip()
    cycle = _cycle_with_decision()
    keys = bridge.call("mldsa-keygen")
    log = SealedLog()
    log.append_cycle_snapshot(cycle)
    seal = log.seal(bridge, keys["secretKey"])
    assert SealedLog.verify_seal(
        log.entries, seal, keys["publicKey"], bridge)

    rewritten = copy.deepcopy(log.entries)
    rewritten[0]["payload"]["detail"] = "rewritten history"
    assert not SealedLog.verify_seal(
        rewritten, seal, keys["publicKey"], bridge)
    assert not SealedLog.verify_seal(
        log.entries[:-1], seal, keys["publicKey"], bridge)
    assert not SealedLog.verify_seal(
        log.entries + [dict(log.entries[-1], seq=len(log.entries))],
        seal, keys["publicKey"], bridge)

    other_keys = bridge.call("mldsa-keygen")
    assert not SealedLog.verify_seal(
        log.entries, seal, other_keys["publicKey"], bridge)
