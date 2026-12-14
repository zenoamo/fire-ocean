"""HARU signed memory: history authenticity for checkpoints.

New implementation, started 2026-12-14; see
``docs/signed-memory.md`` for the threat model, key
management, and honest limits.  Version 0.1.0.

This is a standalone layer.  It operates only on the plain
dicts / record lists exported by ``HaruMemory.checkpoint()``
(``{"format": "haru-memory-v1", "records": [...]}``); it
does not import or modify ``haru_memory`` / ``haru_gate``.
Integration wiring (verify-then-restore) is the caller's:

    result = classify_checkpoint(data, key=key)
    if not result.accepted:
        raise ...            # nothing was restored
    memory = HaruMemory.restore(result.checkpoint)

or equivalently ``HaruMemory.restore(unwrap_checkpoint(...))``.
Verification always covers the whole envelope before any
checkpoint is handed back: on failure ``result.checkpoint``
is ``None`` and ``unwrap_checkpoint`` raises, so a tampered
or unverifiable history can never be partially restored
through this layer.  (``HaruMemory.restore`` itself is also
atomic and re-runs its strict validation and gate checks;
signing adds *authenticity*, it does not replace them.)

Two mechanisms, with different strengths:

- Hash chain (tamper evidence relative to a trusted chain):
  ``chain_hash[i] = sha256(chain_hash[i-1] +
  canonical_json(record[i]))`` as hex, with
  ``chain_hash[-1]`` defined as the ``GENESIS_HASH``
  constant.  Editing, reordering, inserting, or deleting a
  record breaks every chain entry from that point on.  But a
  chain alone proves nothing against an attacker who can
  rewrite the whole file: they can recompute a fresh chain
  over a forged history.  The chain only bites when the
  chain (or its head) is itself trusted -- here, because the
  signature covers it.

- Checkpoint signature (authenticity): HMAC-SHA256 over the
  canonical JSON of ``{"alg": ALG, "chain": chain,
  "checkpoint": checkpoint}`` with a domain-separation
  prefix, keyed by a secret the caller loads from a key
  file (see ``generate_key_file`` / ``load_key_file``).  The
  key never appears in the signed envelope.  Anyone who can
  modify the checkpoint file but does not hold the key
  cannot forge a signature, including by recomputing the
  chain over a rewritten history.

HMAC is symmetric: every verifier holds the same secret as
the signer and can therefore forge.  This layer proves "a
holder of this key signed this history", never *who*, and
gives no non-repudiation, no confidentiality (records stay
plaintext), and no freshness/rollback protection (an older
validly signed checkpoint still verifies; detecting
rollback needs an externally anchored head/counter).
Asymmetric signatures (e.g. Ed25519, public-key verify) are
future work; see the doc.

Canonical JSON (the bytes that are hashed/signed) is fixed:
``json.dumps(value, sort_keys=True, ensure_ascii=False,
separators=(",", ":"), allow_nan=False)`` encoded as UTF-8.
Input must be JSON-shaped exactly as ``checkpoint()`` /
``json.loads`` produce it: dicts with string keys, lists,
strings, finite numbers, booleans, ``None``.  Tuples, sets,
bytes, non-string keys, and NaN/Infinity are rejected
rather than silently coerced, because coercions such as
tuple->array or int-key->string-key would make distinct
inputs collide onto the same canonical bytes.  No Unicode
normalization is applied: canonically-equivalent but
differently-encoded text (NFC vs NFD) hashes differently,
which is what tamper detection wants.
"""

from __future__ import annotations

import contextlib
import hashlib
import hmac
import json
import math
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

__all__ = [
    "ALG",
    "GENESIS_HASH",
    "KEY_BYTES",
    "MIN_KEY_BYTES",
    "SIGNED_OK",
    "TAMPERED",
    "UNSIGNED_LEGACY",
    "SignedMemoryError",
    "TamperedCheckpointError",
    "ChainVerification",
    "VerificationResult",
    "CheckpointClassification",
    "canonical_json",
    "canonical_bytes",
    "build_chain",
    "verify_chain",
    "chain_head",
    "generate_key_file",
    "load_key_file",
    "key_fingerprint",
    "sign_checkpoint",
    "verify_signed",
    "classify_checkpoint",
    "unwrap_checkpoint",
]

VERSION = "0.1.0"

#: Algorithm identifier stored in the signed envelope.  It
#: carries the envelope version: any change to the chain
#: formula, canonical JSON, or signature payload requires a
#: new alg string, and verifiers reject unknown algs rather
#: than guessing (no downgrade fallback).
ALG = "haru-signed-memory-v1/hmac-sha256"

#: chain_hash[-1]: domain-separated genesis constant,
#: sha256(b"haru-signed-memory-v1\\x00genesis") as hex.
GENESIS_HASH = hashlib.sha256(
    b"haru-signed-memory-v1\x00genesis").hexdigest()

_SIGNATURE_DOMAIN = b"haru-signed-memory-v1\x00signature\x00"

_CHECKPOINT_FORMAT = "haru-memory-v1"
_ENVELOPE_KEYS = {"checkpoint", "chain", "signature", "alg"}
_SIGNED_MARKERS = {"checkpoint", "chain", "signature", "alg"}
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_MAX_DEPTH = 100

#: Generated key length.  32 random bytes for HMAC-SHA256.
KEY_BYTES = 32
#: Shortest key this layer will sign/verify with.  Shorter
#: keys are a caller bug, not a policy choice.
MIN_KEY_BYTES = 16

# Classification statuses.  Exactly three, fail-closed:
# anything that is not a verified signed envelope and not a
# structurally valid unsigned legacy checkpoint is TAMPERED
# (including malformed input and signed-but-unverifiable,
# e.g. no key supplied; ``reason`` distinguishes these).
SIGNED_OK = "SIGNED_OK"
TAMPERED = "TAMPERED"
UNSIGNED_LEGACY = "UNSIGNED_LEGACY"


class SignedMemoryError(ValueError):
    """Signed-memory policy refusal (e.g. legacy not allowed).

    Subclasses ``ValueError`` so existing checkpoint-restore
    error handling catches it.
    """


class TamperedCheckpointError(SignedMemoryError):
    """Checkpoint failed authenticity verification."""


@dataclass(frozen=True)
class ChainVerification:
    """Result of ``verify_chain``.

    ``first_bad_index`` is the index of the first chain
    entry that does not match recomputation over the given
    records, or the first missing/extra index when the chain
    and record list differ in length.  ``None`` when ``ok``.
    """

    ok: bool
    first_bad_index: int | None
    reason: str

    def __bool__(self) -> bool:
        return self.ok


@dataclass(frozen=True)
class VerificationResult:
    """Result of ``verify_signed`` / ``classify_checkpoint``.

    ``status`` is one of ``SIGNED_OK`` / ``TAMPERED`` /
    ``UNSIGNED_LEGACY``.  ``accepted`` is the restore-policy
    decision: true only for ``SIGNED_OK``, or for
    ``UNSIGNED_LEGACY`` when the caller explicitly passed
    ``allow_legacy=True`` (then ``warning`` is set).
    ``checkpoint`` is a deep copy of the inner checkpoint
    dict, populated **only** when ``accepted`` -- a rejected
    history exposes no partial checkpoint to restore.
    ``first_bad_index`` mirrors ``ChainVerification`` when
    the failure is positional, else ``None``.
    """

    status: str
    accepted: bool
    reason: str
    warning: str | None = None
    first_bad_index: int | None = None
    checkpoint: dict[str, Any] | None = None

    def __bool__(self) -> bool:
        return self.accepted


#: Alias: classify_checkpoint returns the same result type.
CheckpointClassification = VerificationResult


# -- canonical JSON ----------------------------------------------------------


def _validate_json_shaped(value: Any, path: str, depth: int) -> None:
    if depth > _MAX_DEPTH:
        raise ValueError(
            f"{path}: nesting deeper than {_MAX_DEPTH}; "
            f"refusing to canonicalize")
    if value is None or isinstance(value, (bool, str)):
        return
    if isinstance(value, int):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(
                f"{path}: non-finite number {value!r} has no "
                f"canonical JSON form")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _validate_json_shaped(item, f"{path}[{index}]",
                                  depth + 1)
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError(
                    f"{path}: non-string key {key!r}; JSON "
                    f"object keys must be strings (coercing "
                    f"would collide distinct inputs)")
            _validate_json_shaped(item, f"{path}.{key}",
                                  depth + 1)
        return
    raise ValueError(
        f"{path}: {type(value).__name__} is not JSON-shaped; "
        f"canonical input must be dict/list/str/number/bool/"
        f"None as produced by checkpoint() / json.loads "
        f"(tuples, sets and bytes are rejected, not coerced)")


def canonical_json(value: Any) -> str:
    """The fixed canonical JSON form that is hashed/signed.

    ``sort_keys=True``, ``ensure_ascii=False``,
    ``separators=(",", ":")``, ``allow_nan=False``.  Raises
    ``ValueError`` on anything not JSON-shaped (see module
    docstring) or on strings that cannot encode as UTF-8
    (lone surrogates).
    """
    _validate_json_shaped(value, "$", 0)
    try:
        text = json.dumps(value, sort_keys=True,
                          ensure_ascii=False,
                          separators=(",", ":"),
                          allow_nan=False)
        text.encode("utf-8")  # reject lone surrogates here
    except (ValueError, UnicodeEncodeError) as exc:
        raise ValueError(
            f"value has no canonical JSON form: {exc}") from exc
    return text


def canonical_bytes(value: Any) -> bytes:
    """UTF-8 bytes of ``canonical_json(value)``."""
    return canonical_json(value).encode("utf-8")


def _deep_copy(value: Any) -> Any:
    """JSON round-trip copy; also proves canonicalizability."""
    return json.loads(canonical_json(value))


# -- hash chain --------------------------------------------------------------


def _validate_records(records: Any) -> list[dict[str, Any]]:
    if isinstance(records, (str, bytes)) or not isinstance(
            records, (list, tuple)):
        raise ValueError(
            "records must be a list of record dicts as "
            "exported by HaruMemory.checkpoint()")
    rows = list(records)
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(
                f"record {index}: must be a dict, got "
                f"{type(row).__name__}")
    return rows


def build_chain(records: Sequence[dict[str, Any]]) -> list[str]:
    """Hash-chain a record list, in order.

    ``chain[i] = sha256(chain[i-1] + canonical_json(
    records[i]))`` (hex; ``chain[-1]`` is ``GENESIS_HASH``).
    The previous hash is a fixed 64-char hex string, so the
    concatenation boundary is unambiguous.  Identical
    records at different positions get different chain
    entries: position is bound into every link.  An empty
    record list yields an empty chain (head = genesis).
    """
    rows = _validate_records(records)
    chain: list[str] = []
    previous = GENESIS_HASH
    for index, row in enumerate(rows):
        try:
            payload = canonical_bytes(row)
        except ValueError as exc:
            raise ValueError(f"record {index}: {exc}") from exc
        previous = hashlib.sha256(
            previous.encode("ascii") + payload).hexdigest()
        chain.append(previous)
    return chain


def chain_head(chain: Sequence[str]) -> str:
    """Head hash of a chain (``GENESIS_HASH`` when empty).

    Anchoring this one value somewhere trusted (signed,
    logged, stored separately) is what makes the whole
    chain tamper-evident.
    """
    if not chain:
        return GENESIS_HASH
    return chain[-1]


def verify_chain(records: Sequence[dict[str, Any]],
                 chain: Any) -> ChainVerification:
    """Recompute the chain over ``records`` and compare.

    Detects content edits, reordering, insertion, and
    deletion (including delete-middle) relative to the
    supplied chain, reporting the first bad index.  This
    does not by itself prove authenticity: an attacker who
    can rewrite both records and chain can recompute a
    matching chain.  Use ``verify_signed`` /
    ``classify_checkpoint`` for authenticity.
    """
    try:
        rows = _validate_records(records)
    except ValueError as exc:
        return ChainVerification(False, None, str(exc))
    if isinstance(chain, (str, bytes)) or not isinstance(
            chain, (list, tuple)):
        return ChainVerification(
            False, None, "chain must be a list of hex hashes")
    entries = list(chain)
    for index, entry in enumerate(entries):
        if not isinstance(entry, str) or not _HEX64.match(entry):
            return ChainVerification(
                False, index,
                f"chain[{index}] is not a 64-char lowercase "
                f"hex sha256 hash")
    try:
        expected = build_chain(rows)
    except ValueError as exc:
        return ChainVerification(False, None, str(exc))
    shared = min(len(expected), len(entries))
    for index in range(shared):
        if not hmac.compare_digest(expected[index],
                                   entries[index]):
            return ChainVerification(
                False, index,
                f"chain[{index}] does not match recomputation "
                f"over the records (record edited, reordered, "
                f"inserted, or deleted at or before here)")
    if len(entries) < len(expected):
        return ChainVerification(
            False, len(entries),
            f"chain has {len(entries)} entries for "
            f"{len(expected)} records: first missing index "
            f"{len(entries)}")
    if len(entries) > len(expected):
        return ChainVerification(
            False, len(expected),
            f"chain has {len(entries)} entries for "
            f"{len(expected)} records: first extra index "
            f"{len(expected)} (record deleted or chain "
            f"extended)")
    return ChainVerification(True, None, "chain matches records")


# -- keys --------------------------------------------------------------------


def _validate_key(key: Any) -> bytes:
    if isinstance(key, (bytearray, memoryview)):
        key = bytes(key)
    if not isinstance(key, bytes):
        raise ValueError(
            "key must be bytes (load it with load_key_file); "
            f"got {type(key).__name__}.  Strings are rejected "
            "because their encoding would be ambiguous.")
    if len(key) < MIN_KEY_BYTES:
        raise ValueError(
            f"key is {len(key)} bytes; at least "
            f"{MIN_KEY_BYTES} required ({KEY_BYTES} "
            "recommended, see generate_key_file)")
    return key


def generate_key_file(path: str | Path,
                      overwrite: bool = False) -> bytes:
    """Generate a fresh random key and write it to ``path``.

    ``os.urandom(KEY_BYTES)`` written as raw bytes with
    ``0600`` permissions (set at creation, then ``fchmod``
    where the platform supports it), refusing to overwrite
    an existing file unless ``overwrite=True`` -- silently
    replacing a key would orphan every checkpoint signed
    with the old one.  The parent directory must already
    exist; keep it private (``0700``) and outside any
    repository or checkpoint directory.  Returns the key
    bytes.  The key is never written anywhere else by this
    layer, and never inside a checkpoint/envelope.
    """
    destination = Path(path)
    key = os.urandom(KEY_BYTES)
    flags = os.O_WRONLY | os.O_CREAT
    if overwrite:
        flags |= os.O_TRUNC
    else:
        flags |= os.O_EXCL
    # Refuse to follow a symlink planted at the key path.
    flags |= getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(destination, flags, 0o600)
    try:
        # Best effort where unsupported (e.g. Windows).
        with contextlib.suppress(AttributeError, OSError):
            os.fchmod(fd, 0o600)
        view = memoryview(key)
        while view:
            written = os.write(fd, view)
            view = view[written:]
        os.fsync(fd)
    finally:
        os.close(fd)
    return key


def load_key_file(path: str | Path,
                  require_private: bool = False) -> bytes:
    """Load a key written by ``generate_key_file``.

    Raw bytes are used as-is.  As a convenience for keys
    provisioned by other tooling, a file containing only
    hex digits (plus surrounding whitespace) of at least
    ``2 * MIN_KEY_BYTES`` characters is hex-decoded; a
    generated raw key is ``KEY_BYTES`` long, so it can
    never be mistaken for that form.  With
    ``require_private=True`` (recommended on POSIX), a key
    file readable by group/other is refused.
    """
    source = Path(path)
    if require_private and os.name == "posix":
        mode = source.stat().st_mode & 0o777
        if mode & 0o077:
            raise SignedMemoryError(
                f"key file {source} has permissions "
                f"{mode:04o}; group/other access to a signing "
                "key defeats it -- chmod 600 it or pass "
                "require_private=False explicitly")
    data = source.read_bytes()
    stripped = data.strip()
    if len(stripped) >= 2 * MIN_KEY_BYTES and len(stripped) % 2 == 0 \
            and re.fullmatch(rb"[0-9a-fA-F]+", stripped):
        key = bytes.fromhex(stripped.decode("ascii"))
    else:
        key = data
    return _validate_key(key)


def key_fingerprint(key: bytes) -> str:
    """Short identifier for a key, for operator logs/rotation.

    First 16 hex chars of ``sha256(key)``.  Safe to log for
    a full-entropy generated key (it does not reveal the
    key), and lets operators tell *which* key signed or
    failed to verify without handling key material.  It is
    deliberately not stored in the envelope in v1.
    """
    return hashlib.sha256(_validate_key(key)).hexdigest()[:16]


# -- signing -----------------------------------------------------------------


def _validate_checkpoint(checkpoint: Any) -> dict[str, Any]:
    """Structural check shared by sign/classify.

    Mirrors ``HaruMemory.restore`` strictness (exact keys,
    exact format) without importing it: this layer signs
    HARU checkpoints, not arbitrary dicts, so signing the
    wrong thing fails loudly.  A future checkpoint format
    needs a new ``ALG``.
    """
    if not isinstance(checkpoint, dict):
        raise ValueError("checkpoint must be a dict")
    unknown = set(checkpoint) - {"format", "records"}
    if unknown:
        raise ValueError(
            f"unknown checkpoint keys: {sorted(unknown)}")
    if checkpoint.get("format") != _CHECKPOINT_FORMAT:
        raise ValueError(
            f"checkpoint format must be "
            f"{_CHECKPOINT_FORMAT!r}, got "
            f"{checkpoint.get('format')!r}")
    if "records" not in checkpoint:
        raise ValueError("checkpoint missing required key "
                         "'records'")
    _validate_records(checkpoint["records"])
    return checkpoint


def _signature(checkpoint: dict[str, Any], chain: list[str],
               key: bytes) -> str:
    payload = _SIGNATURE_DOMAIN + canonical_bytes({
        "alg": ALG,
        "chain": chain,
        "checkpoint": checkpoint,
    })
    return hmac.new(key, payload, hashlib.sha256).hexdigest()


def sign_checkpoint(checkpoint: dict[str, Any],
                    key: bytes) -> dict[str, Any]:
    """Sign a ``HaruMemory.checkpoint()`` dict.

    Returns the envelope ``{"checkpoint", "chain",
    "signature", "alg"}`` -- exactly those keys.  The
    checkpoint is deep-copied through canonical JSON, so
    mutating the caller's dict afterwards cannot change
    what was signed, and non-JSON-shaped content is
    rejected.  The key is used only as the HMAC key; it
    never appears in the envelope.
    """
    secret = _validate_key(key)
    _validate_checkpoint(checkpoint)
    copied = _deep_copy(checkpoint)
    chain = build_chain(copied["records"])
    return {
        "checkpoint": copied,
        "chain": chain,
        "signature": _signature(copied, chain, secret),
        "alg": ALG,
    }


def _tampered(reason: str,
              first_bad_index: int | None = None
              ) -> VerificationResult:
    return VerificationResult(
        status=TAMPERED, accepted=False, reason=reason,
        first_bad_index=first_bad_index)


def _verify_envelope(data: dict[str, Any],
                     key: bytes | None) -> VerificationResult:
    """Verify a signed-looking envelope; fail closed."""
    if set(data) != _ENVELOPE_KEYS:
        return _tampered(
            "signed envelope must have exactly the keys "
            f"{sorted(_ENVELOPE_KEYS)}, got {sorted(data)}")
    if data["alg"] != ALG:
        return _tampered(
            f"unsupported alg {data['alg']!r}; expected "
            f"{ALG!r} (no fallback to other algorithms)")
    try:
        checkpoint = _validate_checkpoint(data["checkpoint"])
    except ValueError as exc:
        return _tampered(f"envelope checkpoint invalid: {exc}")
    signature = data["signature"]
    if not isinstance(signature, str) \
            or not _HEX64.match(signature):
        return _tampered(
            "signature is not a 64-char lowercase hex "
            "HMAC-SHA256 value")
    chain_result = verify_chain(checkpoint["records"],
                                data["chain"])
    if not chain_result.ok:
        return _tampered(
            f"hash chain verification failed: "
            f"{chain_result.reason}",
            first_bad_index=chain_result.first_bad_index)
    if key is None:
        return _tampered(
            "signed checkpoint but no key supplied: "
            "authenticity cannot be verified, refusing "
            "(unverifiable is treated as tampered)")
    expected = _signature(checkpoint, list(data["chain"]), key)
    if not hmac.compare_digest(expected, signature):
        return _tampered(
            "signature mismatch: checkpoint, chain, or alg "
            "was modified after signing, or the wrong key "
            "was supplied")
    return VerificationResult(
        status=SIGNED_OK, accepted=True,
        reason="signature and hash chain verified",
        checkpoint=_deep_copy(checkpoint))


def verify_signed(signed: Any, key: bytes) -> VerificationResult:
    """Verify a signed envelope against ``key``.

    Returns a ``VerificationResult``: ``SIGNED_OK`` only if
    the envelope structure, alg, hash chain, and HMAC
    signature all verify (constant-time comparison).
    Tampered content, reordering, delete-middle, a
    recomputed chain over a forged history, and a forged
    signature under a wrong key are all ``TAMPERED``.  A
    plain unsigned checkpoint is ``UNSIGNED_LEGACY`` with
    ``accepted=False`` (this function never accepts
    legacy; see ``classify_checkpoint``).  An invalid key
    argument raises ``ValueError`` (caller bug), while
    untrusted envelope content is reported, not raised.
    """
    secret = _validate_key(key)
    if not isinstance(signed, dict):
        return _tampered(
            f"signed checkpoint must be a dict, got "
            f"{type(signed).__name__}")
    if not (_SIGNED_MARKERS & set(signed)):
        return classify_checkpoint(signed, key=secret)
    return _verify_envelope(signed, secret)


# -- restore policy ------------------------------------------------------------


def classify_checkpoint(data: Any,
                        key: bytes | None = None,
                        allow_legacy: bool = False
                        ) -> VerificationResult:
    """Classify checkpoint data and decide restore policy.

    - Signed envelope + correct key -> ``SIGNED_OK``,
      accepted, ``checkpoint`` populated.
    - Signed envelope with any modification (record
      content, order, delete-middle, chain, signature,
      alg), a wrong key, or no key -> ``TAMPERED``, never
      accepted.  ``allow_legacy`` does not rescue a
      tampered signed envelope: stripping the signature to
      downgrade to legacy is exactly the attack, so a
      signed-looking envelope is judged as signed.
    - Plain unsigned ``haru-memory-v1`` checkpoint ->
      ``UNSIGNED_LEGACY``.  Accepted only with explicit
      ``allow_legacy=True``, and then with a ``warning``
      the caller must surface; authenticity is unverified
      in that mode.  Supplying a key does not upgrade a
      legacy checkpoint.
    - Anything else (non-dict, unknown format/keys,
      malformed records) -> ``TAMPERED``, never accepted.

    Atomicity: on any non-accepted result ``checkpoint``
    is ``None``; there is no partial history to restore.
    An invalid ``key`` argument raises ``ValueError``.
    """
    secret = _validate_key(key) if key is not None else None
    if not isinstance(data, dict):
        return _tampered(
            f"checkpoint data must be a dict, got "
            f"{type(data).__name__}")
    if _SIGNED_MARKERS & set(data):
        return _verify_envelope(data, secret)
    try:
        checkpoint = _validate_checkpoint(data)
        copied = _deep_copy(checkpoint)
    except ValueError as exc:
        return _tampered(
            f"not a signed envelope and not a valid legacy "
            f"checkpoint: {exc}")
    warning = (
        "WARNING: unsigned legacy checkpoint: history "
        "authenticity is NOT verified (anyone could have "
        "written or rewritten it).  Accepting only because "
        "allow_legacy=True was passed explicitly; re-sign "
        "with sign_checkpoint after a trusted restore.")
    if not allow_legacy:
        return VerificationResult(
            status=UNSIGNED_LEGACY, accepted=False,
            reason="unsigned legacy checkpoint refused: pass "
                   "allow_legacy=True explicitly to accept "
                   "it without authenticity verification",
            warning=warning)
    return VerificationResult(
        status=UNSIGNED_LEGACY, accepted=True,
        reason="unsigned legacy checkpoint accepted under "
               "explicit allow_legacy=True",
        warning=warning, checkpoint=copied)


def unwrap_checkpoint(data: Any,
                      key: bytes | None = None,
                      allow_legacy: bool = False
                      ) -> dict[str, Any]:
    """Return the inner checkpoint dict, or raise.

    The atomic restore-policy gate for coordinators:
    ``HaruMemory.restore(unwrap_checkpoint(data, key))``
    either restores a fully verified (or explicitly
    legacy-accepted) history or raises
    ``TamperedCheckpointError`` / ``SignedMemoryError``
    before restore is attempted -- never a partial
    history.  Callers accepting legacy must still surface
    the warning from ``classify_checkpoint``; prefer
    calling that directly when the warning matters.
    """
    result = classify_checkpoint(data, key=key,
                                 allow_legacy=allow_legacy)
    if result.accepted and result.checkpoint is not None:
        return result.checkpoint
    if result.status == TAMPERED:
        raise TamperedCheckpointError(result.reason)
    raise SignedMemoryError(result.reason)
