"""HARU signed memory (history authenticity).

Invented sentences only.  Checks the hash chain, HMAC
checkpoint signing, legacy/tampered restore policy, key
files, and round-trip with a real HaruMemory checkpoint.
"""

import copy
import hashlib
import json
import os
import stat

import pytest

from fire_ocean.haru_memory import HaruMemory
from fire_ocean.haru_signed import (
    ALG,
    GENESIS_HASH,
    KEY_BYTES,
    SIGNED_OK,
    TAMPERED,
    UNSIGNED_LEGACY,
    SignedMemoryError,
    TamperedCheckpointError,
    build_chain,
    canonical_json,
    chain_head,
    classify_checkpoint,
    generate_key_file,
    key_fingerprint,
    load_key_file,
    sign_checkpoint,
    unwrap_checkpoint,
    verify_chain,
    verify_signed,
)

KEY = bytes(range(32))
WRONG_KEY = bytes(range(32, 64))


def make_memory():
    m = HaruMemory()
    old = m.add("扉は開いた。")
    m.add("猫が庭にいた。")
    m.add_correction(old.evidence_id, "扉は開かなかった。")
    return m


def make_signed():
    checkpoint = make_memory().checkpoint()
    return checkpoint, sign_checkpoint(checkpoint, KEY)


# -- canonical JSON ----------------------------------------------------------


def test_canonical_json_is_fixed_form():
    assert canonical_json({"b": 1, "a": "扉"}) == \
        '{"a":"扉","b":1}'
    # Key order in the input does not matter.
    assert canonical_json({"a": 1, "b": 2}) == \
        canonical_json({"b": 2, "a": 1})
    # Distinct JSON values stay distinct.
    assert canonical_json(1) != canonical_json(1.0)
    assert canonical_json(1) != canonical_json(True)


@pytest.mark.parametrize("value", [
    {"a": float("nan")},
    {"a": float("inf")},
    {1: "int key would coerce to string"},
    {"a": (1, 2)},          # tuple would coerce to array
    {"a": {1, 2}},
    {"a": b"bytes"},
    {"a": object()},
])
def test_canonical_json_rejects_non_json_shaped(value):
    with pytest.raises(ValueError):
        canonical_json(value)


# -- hash chain --------------------------------------------------------------


def test_chain_empty_and_genesis():
    assert build_chain([]) == []
    assert chain_head([]) == GENESIS_HASH
    assert GENESIS_HASH == hashlib.sha256(
        b"haru-signed-memory-v1\x00genesis").hexdigest()
    assert verify_chain([], []).ok


def test_chain_formula_and_position_binding():
    records = [{"sequence": 0, "source_text": "扉は開いた。"},
               {"sequence": 0, "source_text": "扉は開いた。"}]
    chain = build_chain(records)
    expected0 = hashlib.sha256(
        GENESIS_HASH.encode("ascii")
        + canonical_json(records[0]).encode("utf-8")).hexdigest()
    assert chain[0] == expected0
    # Identical records at different positions differ.
    assert chain[0] != chain[1]
    assert chain_head(chain) == chain[-1]
    result = verify_chain(records, chain)
    assert result.ok and result.first_bad_index is None
    assert bool(result)


def test_chain_detects_tampered_content():
    checkpoint, signed = make_signed()
    records = copy.deepcopy(checkpoint["records"])
    records[1]["source_text"] = "猫はいなかった。"
    result = verify_chain(records, signed["chain"])
    assert not result.ok
    assert result.first_bad_index == 1


def test_chain_detects_reorder():
    checkpoint, signed = make_signed()
    records = copy.deepcopy(checkpoint["records"])
    records[0], records[1] = records[1], records[0]
    result = verify_chain(records, signed["chain"])
    assert not result.ok
    assert result.first_bad_index == 0


def test_chain_detects_delete_middle():
    checkpoint, signed = make_signed()
    records = copy.deepcopy(checkpoint["records"])
    del records[1]
    result = verify_chain(records, signed["chain"])
    assert not result.ok
    assert result.first_bad_index == 1


def test_chain_detects_append_and_truncate():
    checkpoint, signed = make_signed()
    records = copy.deepcopy(checkpoint["records"])
    appended = records + [{"sequence": 3,
                           "source_text": "窓は閉まった。"}]
    result = verify_chain(appended, signed["chain"])
    assert not result.ok
    assert result.first_bad_index == len(records)
    result = verify_chain(records, signed["chain"][:-1])
    assert not result.ok
    assert result.first_bad_index == len(records) - 1


def test_chain_rejects_malformed_entries():
    result = verify_chain([{"a": 1}], ["not-hex"])
    assert not result.ok and result.first_bad_index == 0
    result = verify_chain([{"a": 1}], "not-a-list")
    assert not result.ok


# -- signing / verification ----------------------------------------------------


def test_sign_verify_round_trip_envelope_shape():
    checkpoint, signed = make_signed()
    assert set(signed) == {"checkpoint", "chain",
                           "signature", "alg"}
    assert signed["alg"] == ALG
    assert signed["checkpoint"] == checkpoint
    assert len(signed["chain"]) == len(checkpoint["records"])
    # Key material never appears in the envelope.
    blob = json.dumps(signed, ensure_ascii=False)
    assert KEY.hex() not in blob
    result = verify_signed(signed, KEY)
    assert result.status == SIGNED_OK
    assert result.accepted and result.warning is None
    assert result.checkpoint == checkpoint
    # Envelope survives JSON round-trip (as on disk).
    reloaded = json.loads(blob)
    assert verify_signed(reloaded, KEY).status == SIGNED_OK


def test_sign_deep_copies_checkpoint():
    checkpoint, signed = make_signed()
    checkpoint["records"][0]["source_text"] = "書き換えた。"
    assert verify_signed(signed, KEY).status == SIGNED_OK


def test_sign_rejects_non_checkpoint_and_bad_key():
    with pytest.raises(ValueError):
        sign_checkpoint({"format": "nope", "records": []}, KEY)
    with pytest.raises(ValueError):
        sign_checkpoint({"format": "haru-memory-v1"}, KEY)
    with pytest.raises(ValueError):
        sign_checkpoint({"format": "haru-memory-v1",
                         "records": [], "extra": 1}, KEY)
    checkpoint, _ = make_signed()
    with pytest.raises(ValueError):
        sign_checkpoint(checkpoint, b"short")
    with pytest.raises(ValueError):
        sign_checkpoint(checkpoint, "string-key-not-bytes-0000")


def test_verify_detects_tampered_record():
    _, signed = make_signed()
    signed["checkpoint"]["records"][1]["source_text"] = \
        "猫はいなかった。"
    result = verify_signed(signed, KEY)
    assert result.status == TAMPERED
    assert not result.accepted
    assert result.first_bad_index == 1
    assert result.checkpoint is None      # no partial history


def test_verify_detects_reorder_and_delete_middle():
    _, signed = make_signed()
    reordered = copy.deepcopy(signed)
    records = reordered["checkpoint"]["records"]
    records[0], records[1] = records[1], records[0]
    assert verify_signed(reordered, KEY).status == TAMPERED

    deleted = copy.deepcopy(signed)
    del deleted["checkpoint"]["records"][1]
    result = verify_signed(deleted, KEY)
    assert result.status == TAMPERED
    assert result.first_bad_index == 1


def test_verify_detects_recomputed_chain_over_forgery():
    # Attacker without the key rewrites history AND
    # recomputes a self-consistent chain: signature fails.
    _, signed = make_signed()
    forged = copy.deepcopy(signed)
    forged["checkpoint"]["records"][0]["source_text"] = \
        "扉は最初から閉まっていた。"
    forged["chain"] = build_chain(
        forged["checkpoint"]["records"])
    assert verify_chain(forged["checkpoint"]["records"],
                        forged["chain"]).ok
    assert verify_signed(forged, KEY).status == TAMPERED


def test_verify_forged_signature_and_wrong_key():
    _, signed = make_signed()
    forged = copy.deepcopy(signed)
    forged["signature"] = "0" * 64
    assert verify_signed(forged, KEY).status == TAMPERED
    # Genuine envelope, wrong key: indistinguishable from
    # forgery, and reported the same way.
    assert verify_signed(signed, WRONG_KEY).status == TAMPERED
    # Signed by a wrong/attacker key over forged history.
    checkpoint, _ = make_signed()
    attacker = sign_checkpoint(checkpoint, WRONG_KEY)
    assert verify_signed(attacker, KEY).status == TAMPERED


def test_verify_rejects_envelope_tampering():
    _, signed = make_signed()
    for mutate in (
            lambda e: e.update(extra="smuggled"),
            lambda e: e.pop("signature"),
            lambda e: e.pop("chain"),
            lambda e: e.update(alg="none"),
            lambda e: e.update(signature="zz"),
            lambda e: e.update(chain=["0" * 64] * 3),
    ):
        envelope = copy.deepcopy(signed)
        mutate(envelope)
        result = verify_signed(envelope, KEY)
        assert result.status == TAMPERED, envelope
        assert result.checkpoint is None


def test_verify_signed_legacy_is_not_accepted():
    checkpoint, _ = make_signed()
    result = verify_signed(checkpoint, KEY)
    assert result.status == UNSIGNED_LEGACY
    assert not result.accepted
    assert result.checkpoint is None


# -- classify / restore policy -------------------------------------------------


def test_classify_signed_ok():
    checkpoint, signed = make_signed()
    result = classify_checkpoint(signed, key=KEY)
    assert result.status == SIGNED_OK
    assert result.accepted and bool(result)
    assert result.checkpoint == checkpoint
    # Returned checkpoint is a copy, not the envelope's.
    result.checkpoint["records"].clear()
    assert signed["checkpoint"]["records"]


def test_classify_signed_without_key_is_refused():
    _, signed = make_signed()
    result = classify_checkpoint(signed)          # no key
    assert result.status == TAMPERED
    assert not result.accepted
    assert result.checkpoint is None
    # allow_legacy never rescues a signed envelope.
    result = classify_checkpoint(signed, allow_legacy=True)
    assert result.status == TAMPERED
    assert not result.accepted


def test_classify_legacy_requires_explicit_allow():
    checkpoint, _ = make_signed()
    refused = classify_checkpoint(checkpoint, key=KEY)
    assert refused.status == UNSIGNED_LEGACY
    assert not refused.accepted
    assert refused.checkpoint is None
    assert refused.warning and "NOT verified" in refused.warning

    allowed = classify_checkpoint(checkpoint,
                                  allow_legacy=True)
    assert allowed.status == UNSIGNED_LEGACY
    assert allowed.accepted
    assert allowed.checkpoint == checkpoint
    assert allowed.warning and "WARNING" in allowed.warning


def test_classify_garbage_is_tampered_not_legacy():
    for data in (None, "text", [], {},
                 {"format": "other", "records": []},
                 {"format": "haru-memory-v1", "records": "x"},
                 {"format": "haru-memory-v1", "records": [],
                  "signature": "0" * 64}):
        result = classify_checkpoint(data, key=KEY,
                                     allow_legacy=True)
        assert result.status == TAMPERED, data
        assert not result.accepted
        assert result.checkpoint is None


def test_unwrap_is_atomic_gate():
    checkpoint, signed = make_signed()
    assert unwrap_checkpoint(signed, key=KEY) == checkpoint
    assert unwrap_checkpoint(checkpoint,
                             allow_legacy=True) == checkpoint
    with pytest.raises(SignedMemoryError):
        unwrap_checkpoint(checkpoint)             # legacy, no allow
    tampered = copy.deepcopy(signed)
    del tampered["checkpoint"]["records"][1]     # delete middle
    with pytest.raises(TamperedCheckpointError):
        unwrap_checkpoint(tampered, key=KEY)
    # Both are ValueErrors for existing restore handling.
    with pytest.raises(ValueError):
        unwrap_checkpoint(tampered, key=WRONG_KEY)


# -- key files -----------------------------------------------------------------


def test_key_file_generation_and_load(tmp_path):
    path = tmp_path / "haru.key"
    key = generate_key_file(path)
    assert len(key) == KEY_BYTES
    assert load_key_file(path) == key
    assert load_key_file(path, require_private=True) == key
    if os.name == "posix":
        mode = stat.S_IMODE(path.stat().st_mode)
        assert mode == 0o600
    # Generated keys are actually random.
    other = generate_key_file(tmp_path / "other.key")
    assert other != key
    # Fingerprint identifies without revealing.
    assert key_fingerprint(key) == \
        hashlib.sha256(key).hexdigest()[:16]
    assert key.hex() not in key_fingerprint(key)


def test_key_file_refuses_overwrite_by_default(tmp_path):
    path = tmp_path / "haru.key"
    first = generate_key_file(path)
    with pytest.raises(FileExistsError):
        generate_key_file(path)
    assert load_key_file(path) == first   # untouched
    second = generate_key_file(path, overwrite=True)
    assert second != first
    assert load_key_file(path) == second
    if os.name == "posix":
        assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_key_file_load_hex_and_rejects_short(tmp_path):
    hex_path = tmp_path / "hex.key"
    hex_path.write_text(KEY.hex() + "\n", encoding="ascii")
    assert load_key_file(hex_path) == KEY
    short_path = tmp_path / "short.key"
    short_path.write_bytes(b"tiny")
    with pytest.raises(ValueError):
        load_key_file(short_path)


@pytest.mark.skipif(os.name != "posix",
                    reason="POSIX permission bits only")
def test_key_file_require_private_rejects_open_perms(tmp_path):
    path = tmp_path / "haru.key"
    generate_key_file(path)
    os.chmod(path, 0o644)
    assert load_key_file(path)                    # default: loads
    with pytest.raises(SignedMemoryError):
        load_key_file(path, require_private=True)


def test_key_file_signs_and_verifies(tmp_path):
    key = load_key_file(
        _write_key(tmp_path), require_private=True)
    checkpoint = make_memory().checkpoint()
    signed = sign_checkpoint(checkpoint, key)
    assert classify_checkpoint(signed, key=key).status \
        == SIGNED_OK


def _write_key(tmp_path):
    path = tmp_path / "haru.key"
    generate_key_file(path)
    return path


# -- real HaruMemory round-trip --------------------------------------------------


def test_real_memory_signed_restore_round_trip():
    memory = make_memory()
    signed = sign_checkpoint(memory.checkpoint(), KEY)
    on_disk = json.loads(json.dumps(signed, ensure_ascii=False))
    result = classify_checkpoint(on_disk, key=KEY)
    assert result.status == SIGNED_OK
    restored = HaruMemory.restore(result.checkpoint)
    assert restored.checkpoint() == memory.checkpoint()
    assert restored.history() == memory.history()


def test_real_memory_empty_checkpoint_round_trip():
    memory = HaruMemory()
    signed = sign_checkpoint(memory.checkpoint(), KEY)
    assert signed["chain"] == []
    result = classify_checkpoint(signed, key=KEY)
    assert result.status == SIGNED_OK
    assert HaruMemory.restore(result.checkpoint).checkpoint() \
        == memory.checkpoint()


def test_real_memory_tampered_history_never_restores():
    memory = make_memory()
    signed = sign_checkpoint(memory.checkpoint(), KEY)
    # Rewrite the correction away: history forgery attempt.
    signed["checkpoint"]["records"] = \
        signed["checkpoint"]["records"][:2]
    with pytest.raises(TamperedCheckpointError):
        HaruMemory.restore(unwrap_checkpoint(signed, key=KEY))


def test_real_memory_legacy_checkpoint_policy():
    memory = make_memory()
    legacy = json.loads(memory.checkpoint_json())
    assert classify_checkpoint(legacy, key=KEY).status \
        == UNSIGNED_LEGACY
    allowed = classify_checkpoint(legacy, allow_legacy=True)
    assert allowed.accepted and allowed.warning
    restored = HaruMemory.restore(allowed.checkpoint)
    assert restored.checkpoint() == memory.checkpoint()
    # Migration path: re-sign after trusted legacy restore.
    resigned = sign_checkpoint(restored.checkpoint(), KEY)
    assert classify_checkpoint(resigned, key=KEY).status \
        == SIGNED_OK
