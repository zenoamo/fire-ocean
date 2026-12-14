"""Hardening wiring: provenance strengthening + signed restore.

Provenance: ``verify`` / ``validate_verification`` independence
accounting uses ``analyze_independence`` verified roots over
the observation texts, so a near-duplicate republication
under a different ``source_id`` cannot satisfy the >=2
independent-roots acceptance bar.  Signed memory:
``HaruMemory.restore_signed`` verifies the ``haru_signed``
envelope before restore (atomic rejection; unsigned legacy
only under explicit ``allow_legacy=True`` with a warning).
All texts/sources/keys below are invented fixtures.
"""

import copy
import json
from dataclasses import replace

import pytest

from fire_ocean.haru_gate import (
    FAIL,
    PASS,
    UNVERIFIED,
    validate_verification,
)
from fire_ocean.haru_memory import HaruMemory
from fire_ocean.haru_provenance import Observation, Provenance
from fire_ocean.haru_reason import SUPPORTS, verify
from fire_ocean.haru_signed import (
    SIGNED_OK,
    UNSIGNED_LEGACY,
    SignedMemoryError,
    TamperedCheckpointError,
    sign_checkpoint,
)
from fire_ocean.haru_types import evidence_id_for

# Invented near-duplicate pair (one word differs), both
# supporting the hypothesis claim 扉は開いた.
TEXT_A = ("扉は開いた。市内の図書館では来月から新しい展示が"
          "始まり、地域の歴史を紹介する資料が多数公開される"
          "予定だと担当者が発表した。")
TEXT_B = ("扉は開いた。市内の図書館では来月から新しい展示が"
          "始まり、地域の歴史を紹介する資料が多数公開される"
          "予定だと関係者が発表した。")
HYPOTHESIS = "扉は開いた。"
KEY = b"wiring-test-key-0123456789abcdef"  # 32 bytes, fixture


def _check(report, name):
    return next(c for c in report.checks if c.name == name)


def _obs(text, source=None, derived_from=()):
    return Observation(text, Provenance(
        source_id=source, derived_from=tuple(derived_from)))


# -- Provenance -> acceptance ----------------------------------------------


def test_near_duplicate_copy_under_fresh_source_not_accepted():
    observations = [_obs(TEXT_A, "X"), _obs(TEXT_B, "Y")]
    verdict = verify(HYPOTHESIS, observations)
    assert verdict.status == SUPPORTS
    # Suspicious pair: ZERO verified roots, never >=2.
    assert verdict.accepted is False
    assert verdict.independent_support_count == 0
    assert verdict.support_roots == ()
    assert set(verdict.unverified_support_ids) == {
        evidence_id_for(TEXT_A, 0, len(TEXT_A)),
        evidence_id_for(TEXT_B, 0, len(TEXT_B))}
    assert "near-duplicate" in verdict.acceptance_reason
    # Honest verdict: gate independence is UNVERIFIED, not PASS.
    report = validate_verification(verdict, observations)
    assert report.decision == UNVERIFIED
    assert _check(report, "independence_accounting").status \
        == UNVERIFIED


def test_identical_short_text_under_two_sources_accepted():
    # Short common observations can be written identically by
    # independent observers; fingerprint too weak to suspect.
    observations = [_obs("扉は開いた。", "X"),
                    _obs("扉は開いた。", "Y")]
    verdict = verify(HYPOTHESIS, observations)
    assert verdict.accepted is True
    assert verdict.independent_support_count == 2


def test_identical_long_text_under_two_sources_not_accepted():
    observations = [_obs(TEXT_A, "X"), _obs(TEXT_A, "Y")]
    verdict = verify(HYPOTHESIS, observations)
    assert verdict.accepted is False
    assert verdict.independent_support_count == 0
    assert verdict.support_roots == ()


def test_forged_acceptance_on_suspicious_pair_fails_gate():
    observations = [_obs(TEXT_A, "X"), _obs(TEXT_B, "Y")]
    verdict = verify(HYPOTHESIS, observations)
    forged = replace(
        verdict, accepted=True, independent_support_count=2,
        support_roots=("source:X", "source:Y"),
        unverified_support_ids=())
    report = validate_verification(forged, observations)
    assert report.decision == FAIL
    assert _check(report, "independence_accounting").status \
        == FAIL


def test_distinct_texts_distinct_sources_still_accepted():
    observations = [_obs("扉は開いた。", "X"),
                    _obs("扉が開いた。", "Y")]
    verdict = verify(HYPOTHESIS, observations)
    assert verdict.status == SUPPORTS
    assert verdict.accepted is True
    assert verdict.independent_support_count == 2
    assert set(verdict.support_roots) == {"source:X", "source:Y"}
    assert verdict.unverified_support_ids == ()
    report = validate_verification(verdict, observations)
    assert report.decision == PASS


def test_honest_derived_from_still_one_verified_root():
    # Y near-duplicates X but honestly declares derivation:
    # one verified root, no suspicion, honesty not punished.
    observations = [
        _obs(TEXT_A, "X"),
        _obs(TEXT_B, "Y",
             derived_from=(evidence_id_for(
                 TEXT_A, 0, len(TEXT_A)),))]
    verdict = verify(HYPOTHESIS, observations)
    assert verdict.status == SUPPORTS
    assert verdict.accepted is False  # only one root
    assert verdict.independent_support_count == 1
    assert verdict.support_roots == ("source:X",)
    assert verdict.unverified_support_ids == ()
    report = validate_verification(verdict, observations)
    assert _check(report, "independence_accounting").status \
        == PASS


def test_unspecified_provenance_still_unverified():
    observations = [_obs("扉は開いた。", "X"),
                    _obs("扉が開いた。")]  # unspecified
    verdict = verify(HYPOTHESIS, observations)
    assert verdict.accepted is False
    assert verdict.independent_support_count == 1
    assert verdict.unverified_support_ids
    report = validate_verification(verdict, observations)
    assert report.decision == UNVERIFIED
    assert _check(report, "independence_accounting").status \
        == UNVERIFIED


def test_suspicious_pair_plus_distinct_third_counts_one():
    # The suspicious cluster contributes zero; only the
    # genuinely distinct third source verifies, so the >=2
    # bar still cannot be met.
    observations = [_obs(TEXT_A, "X"), _obs(TEXT_B, "Y"),
                    _obs("扉が開いた。", "Z")]
    verdict = verify(HYPOTHESIS, observations)
    assert verdict.accepted is False
    assert verdict.independent_support_count == 1
    assert verdict.support_roots == ("source:Z",)


# -- Signed -> restore ------------------------------------------------------


def _memory():
    memory = HaruMemory()
    memory.add("扉は開いた。", source_id="X")
    memory.add("猫は動物だ。", source_id="Y")
    return memory


def test_signed_round_trip():
    memory = _memory()
    envelope = memory.checkpoint_signed(KEY)
    assert set(envelope) == {
        "checkpoint", "chain", "signature", "alg"}
    assert KEY.decode() not in json.dumps(envelope)
    result = HaruMemory.restore_signed(envelope, KEY)
    assert result.status == SIGNED_OK
    assert result.warning is None
    assert result.memory.checkpoint() == memory.checkpoint()
    # An envelope signed via haru_signed directly also restores.
    external = sign_checkpoint(memory.checkpoint(), KEY)
    again = HaruMemory.restore_signed(external, KEY)
    assert again.memory.checkpoint() == memory.checkpoint()


def test_tampered_envelope_rejected_atomically():
    memory = _memory()
    envelope = memory.checkpoint_signed(KEY)
    existing = HaruMemory()
    existing.add("雨は降った。", source_id="X")
    before = existing.checkpoint()

    tampered = copy.deepcopy(envelope)
    tampered["checkpoint"]["records"][0]["source_text"] = \
        "猫は動物だ。"
    with pytest.raises(TamperedCheckpointError):
        existing.restore_signed(tampered, KEY)
    # Atomic: the existing memory is untouched.
    assert existing.checkpoint() == before

    # Wrong key, no key, and allow_legacy never rescue a
    # signed-looking envelope.
    with pytest.raises(TamperedCheckpointError):
        HaruMemory.restore_signed(envelope, b"z" * 32)
    with pytest.raises(TamperedCheckpointError):
        HaruMemory.restore_signed(envelope)
    with pytest.raises(TamperedCheckpointError):
        HaruMemory.restore_signed(
            tampered, KEY, allow_legacy=True)
    assert existing.checkpoint() == before


def test_legacy_unsigned_refused_by_default_accepted_with_flag():
    memory = _memory()
    legacy = memory.checkpoint()
    with pytest.raises(SignedMemoryError):
        HaruMemory.restore_signed(legacy, KEY)
    with pytest.raises(SignedMemoryError):
        HaruMemory.restore_signed(legacy)
    result = HaruMemory.restore_signed(
        legacy, KEY, allow_legacy=True)
    assert result.status == UNSIGNED_LEGACY
    assert result.warning is not None
    assert "WARNING" in result.warning
    assert result.memory.checkpoint() == legacy


def test_plain_restore_unchanged_and_rejects_envelope():
    memory = _memory()
    # Compatibility: unsigned restore(checkpoint) still works.
    restored = HaruMemory.restore(memory.checkpoint())
    assert restored.checkpoint() == memory.checkpoint()
    # A signed envelope must go through restore_signed.
    with pytest.raises(ValueError, match="restore_signed"):
        HaruMemory.restore(memory.checkpoint_signed(KEY))
