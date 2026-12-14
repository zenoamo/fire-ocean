# HARU Signed Memory — history authenticity

Status: standalone layer plus restore wiring, 2026-12-14,
version 0.1.0. Implementation: `fire_ocean/haru_signed.py`,
wired into `fire_ocean/haru_memory.py`
(`checkpoint_signed` / `restore_signed`). Tests:
`tests/test_haru_signed.py`,
`tests/test_haru_hardening_wiring.py`.

`HaruMemory.restore` verifies that a checkpoint is internally
consistent and passes the validation gate. It has never verified
*who produced the checkpoint*: anyone who can write the checkpoint
file can rewrite history (delete a correction, reorder records,
edit `source_text` and recompute the content-derived ids) and
restore will accept the result as long as it is self-consistent.
This layer closes that gap. It operates on the plain dicts
exported by `HaruMemory.checkpoint()`; signing does not replace
restore's strict validation or gate checks — it runs before them.
Plain `restore(checkpoint)` is unchanged for compatibility and
remains **unsigned** (documented as such); passing it a signed
envelope now raises `ValueError` pointing at `restore_signed`
instead of a bare unknown-keys error.

## Format

Signing a checkpoint produces an envelope with exactly four keys:

```json
{
  "checkpoint": {"format": "haru-memory-v1", "records": [ ... ]},
  "chain": ["<hex sha256>", "..."],
  "signature": "<hex HMAC-SHA256>",
  "alg": "haru-signed-memory-v1/hmac-sha256"
}
```

- **Hash chain.** `chain[i] = sha256(chain[i-1] +
  canonical_json(records[i]))` as lowercase hex, where `chain[-1]`
  is the genesis constant `GENESIS_HASH =
  sha256(b"haru-signed-memory-v1\x00genesis")`. The previous hash is
  a fixed 64-char hex string, so the concatenation boundary is
  unambiguous. Identical records at different positions get
  different links: position is bound into every entry. Editing,
  reordering, inserting, or deleting a record (including
  delete-middle) breaks the chain from that point on;
  `verify_chain(records, chain)` reports `ok` and
  `first_bad_index` (first mismatching entry, or first
  missing/extra index on length mismatch).

  A chain alone is only tamper-*evidence* relative to a trusted
  chain: an attacker who can rewrite the whole file can recompute
  a fresh chain over a forged history. The chain bites here
  because the signature covers it. `chain_head(chain)` (genesis
  for an empty history) is the single value to anchor externally
  if a deployment wants an additional trusted reference.

- **Signature.** HMAC-SHA256 over
  `b"haru-signed-memory-v1\x00signature\x00" +
  canonical_json({"alg": alg, "chain": chain, "checkpoint":
  checkpoint})`, hex-encoded, compared with
  `hmac.compare_digest`. Covering `alg` and `chain` alongside the
  checkpoint prevents algorithm downgrade and chain substitution.
  The key never appears in the envelope.

- **Canonical JSON** is fixed and versioned by `alg`:
  `json.dumps(value, sort_keys=True, ensure_ascii=False,
  separators=(",", ":"), allow_nan=False)` encoded as UTF-8.
  Input must be JSON-shaped exactly as `checkpoint()` /
  `json.loads` produce it (dicts with string keys, lists, strings,
  finite numbers, booleans, `None`). Tuples, sets, bytes,
  non-string keys, and NaN/Infinity are rejected rather than
  coerced, because coercions (tuple→array, int-key→string-key)
  would make distinct inputs collide onto the same signed bytes.
  No Unicode normalization is applied: NFC and NFD forms of the
  same text hash differently, which is what tamper detection
  wants. Any change to the chain formula, canonical form, or
  signature payload requires a new `alg` string; verifiers reject
  unknown algs instead of falling back.

## Restore policy

`classify_checkpoint(data, key=None, allow_legacy=False)` returns
a `VerificationResult` with one of three statuses, fail-closed:

| Input | Status | Accepted |
|---|---|---|
| Signed envelope, chain + signature verify under `key` | `SIGNED_OK` | yes |
| Signed envelope modified in any way (record content, order, delete-middle, chain, signature, alg, extra/missing envelope keys), wrong key, or **no key supplied** | `TAMPERED` | never |
| Plain unsigned `haru-memory-v1` checkpoint | `UNSIGNED_LEGACY` | only with explicit `allow_legacy=True`, with a `warning` the caller must surface |
| Anything else (non-dict, unknown format/keys, malformed records) | `TAMPERED` | never |

Rules that matter:

- **No downgrade.** Anything that looks like a signed envelope
  (contains any of `checkpoint`/`chain`/`signature`/`alg`) is
  judged as signed. `allow_legacy=True` never rescues a tampered
  or unverifiable signed envelope — stripping the signature to
  fall back to legacy is exactly the attack this prevents.
  Signed-but-no-key is reported `TAMPERED` (reason says
  "unverifiable") rather than accepted on faith.
- **Atomic.** Verification covers the whole envelope before
  anything is handed back. On any non-accepted result,
  `result.checkpoint` is `None`: there is no partial history to
  restore. `unwrap_checkpoint(data, key, allow_legacy=False)`
  packages this as a gate that returns the inner checkpoint dict
  or raises `TamperedCheckpointError` / `SignedMemoryError`
  (both `ValueError` subclasses) before restore is attempted.
- **Legacy is explicit and loud.** Unsigned checkpoints predate
  this layer, so they are not silently rejected forever — but
  accepting one means accepting a history anyone could have
  written. That requires `allow_legacy=True` at the call site,
  and the result carries a `WARNING` string to surface to the
  operator. Supplying a key does not upgrade a legacy checkpoint;
  re-sign it after a trusted restore to migrate.

Wired integration (`haru_memory`):

```python
from fire_ocean.haru_memory import HaruMemory
from fire_ocean.haru_signed import load_key_file

key = load_key_file(key_path, require_private=True)
envelope = memory.checkpoint_signed(key)   # sign_checkpoint(checkpoint())

result = HaruMemory.restore_signed(envelope, key)
memory = result.memory          # status == "SIGNED_OK", warning is None

# Unsigned legacy checkpoints: refused by default; explicit
# opt-in only, and the warning must be surfaced.
result = HaruMemory.restore_signed(
    legacy_checkpoint, key, allow_legacy=True)
log_warning(result.warning)     # status == "UNSIGNED_LEGACY"
memory = result.memory
```

`restore_signed(data, key=None, allow_legacy=False)` classifies
via `classify_checkpoint` before restoring anything: tampered /
wrong-key / signed-but-no-key envelopes raise
`TamperedCheckpointError`, legacy-without-flag raises
`SignedMemoryError` (both `ValueError` subclasses), and no
memory is built or mutated on rejection (atomic). On success it
returns a frozen `SignedRestoreResult(memory, status, warning,
reason)`; the inner checkpoint still goes through the full
strict `restore` validation and gate checks.

## Key management

- Generate once per deployment: `generate_key_file(path)` writes
  32 bytes from `os.urandom` as raw bytes with `0600` permissions
  (set at creation, `fchmod` where supported, symlink at the path
  not followed). It refuses to overwrite an existing key unless
  `overwrite=True` — silently replacing a key orphans every
  checkpoint signed with the old one. The parent directory must
  already exist; keep it `0700`, outside any repository, backup
  set, or checkpoint directory. **Never commit a key file, never
  store it next to the checkpoints it protects, and never put key
  material in a checkpoint or envelope** (this layer never does).
- Load with `load_key_file(path, require_private=True)` on POSIX:
  a group/other-readable key file is refused, because a readable
  signing key is no longer a signing key. Keys shorter than 16
  bytes are rejected everywhere; strings are rejected as keys
  (ambiguous encoding) — pass bytes. A hex-encoded key file
  (≥32 hex chars, e.g. from other tooling) is also accepted by
  `load_key_file`; generated raw keys are 32 bytes and cannot be
  mistaken for that form.
- `key_fingerprint(key)` (first 16 hex chars of `sha256(key)`) is
  safe to log for a full-entropy generated key and identifies
  *which* key signed or failed to verify during rotation, without
  handling key material. It is deliberately not stored in the
  envelope in v1.
- **Backup and loss.** Back the key up through whatever secret
  storage the deployment already trusts, separately from
  checkpoint backups. If the key is lost, signed checkpoints
  cannot be verified — and falling back to `allow_legacy` on
  signature-stripped copies would defeat the whole layer, so
  treat key loss as loss of verifiability, not as a reason to
  bypass.
- **Rotation / compromise.** Generate a new key, restore from a
  checkpoint verified under the old key (or another trusted
  source), re-sign under the new key, then retire the old key.
  If a key is compromised, every envelope it could have signed is
  suspect: re-signing a history that was only ever protected by
  the compromised key proves nothing about that history. Rotate
  on suspicion, not on proof.

## Limits — what this does not prove

- **HMAC is symmetric: the verifier can forge.** Every holder of
  the key can sign arbitrary histories, including a fully
  rewritten one with a recomputed chain. This layer proves "a
  holder of this key signed this history", never *who*, and gives
  no non-repudiation. It protects against an attacker who can
  modify checkpoint files but does not hold the key — not against
  key holders, process-memory readers, or a compromised signer.
- **No freshness / rollback protection.** An older, validly
  signed checkpoint still verifies. Replacing today's checkpoint
  with last month's signed one (or deleting the file entirely) is
  undetectable by this layer alone; detecting rollback needs an
  externally anchored chain head or monotonic counter that the
  file attacker cannot also roll back.
- **No confidentiality.** Records stay plaintext in the envelope.
  Signing is authenticity, not encryption.
- **Authenticity ≠ truth.** A verified signature says the history
  is the one that was signed; it says nothing about whether the
  records were true, well-sourced, or gate-worthy. Provenance and
  gate checks remain separate axes, exactly as before.
- **Future work:** asymmetric signatures (e.g. Ed25519) so
  verifiers hold only a public key and cannot forge, a `key_id`
  field in a v2 envelope for multi-key verification, and external
  anchoring of `chain_head` (append-only log / transparency
  record) for rollback detection. Each requires a new `alg`
  version; v1 envelopes must keep verifying under v1 rules or be
  explicitly migrated, never silently reinterpreted.
