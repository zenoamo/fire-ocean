"""AegisProof-mini as Fire Ocean's external security foundation.

The two projects stay independent repositories.  Nothing from
AegisProof-mini is copied here; this module talks to it through a
small JSON bridge (``security/aegis_bridge.mjs``) that loads a
sibling AegisProof-mini checkout (or ``$AEGISPROOF_MINI_PATH``) for
Poseidon commitments, Groth16 proving, and ML-DSA-87 signatures.
The third-party exchange format is the attestation bundle below,
so a verifier needs only the bundle and the verification key whose
SHA-256 the bundle pins -- not Fire Ocean internals.

Two integrations:

1. **Decision attestation.**  For an adjudicated pair of rival
   claims, produce a Groth16 proof (circuit:
   ``security/circuit/decision.circom``) that the public outcome
   (winner strictly stronger / tie-abstain / rival stronger) is
   exactly what Fire Ocean's predeclared adjudication rule
   (executed validity tier, then reputation, then independence)
   yields on axes that are bound, together with the evidence-set
   digest and the claim, into a public Poseidon commitment.  The
   evidence text and the axes themselves stay private.

2. **Sealed audit chain.**  Audit events and provenance snapshots
   are hash-chained (SHA-256) and the chain head (with its length)
   is signed with ML-DSA-87 via AegisProof-mini.  Rewriting,
   reordering, inserting, or truncating entries after sealing is
   detected against the signed head.

Honest boundaries (full version in ``docs/aegis-integration.md``):
the circuit proves outcome-consistency with the *committed* axes
and evidence digest.  It does not prove the digest really came
from the real evidence, that the axes were computed correctly from
it, or that the commitment was made at decision time -- the sealed
chain anchors *when* a commitment entered the log, and only if the
signing key and the published head are trustworthy.  The ceremony
is a development single-contributor setup.  Human-taught claims
outrank the axes rule by fiat and are refused here rather than
dressed up as axis decisions.
"""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

from .graph import Triple
from .web_cycle import ClaimAxes, KnowledgeCycle, Provenance

RULE_VERSION = 1
BUNDLE_SCHEMA = "fire-ocean/decision-attestation-v1"
SEAL_SCHEMA = "fire-ocean/sealed-audit-chain-v1"
FIELD_MODULUS = (
    21888242871839275222246405745257275088548364400416034343698204186575808495617)
MAX_INDEPENDENCE_MILLI = 64_000

_BRIDGE = Path(__file__).resolve().parent.parent / "security" / "aegis_bridge.mjs"


class AegisUnavailable(RuntimeError):
    """Node or the AegisProof-mini checkout is not available."""


class AegisError(RuntimeError):
    """The bridge reported an error or returned malformed output."""


# ---------------------------------------------------------------------------
# Canonical encoding helpers (pure Python; no bridge needed)
# ---------------------------------------------------------------------------

def canonical_json(value: Any) -> str:
    """Deterministic JSON: sorted keys, no insignificant space."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"))


def sha256_hex(value: Any) -> str:
    if isinstance(value, (bytes, bytearray)):
        data = bytes(value)
    elif isinstance(value, str):
        data = value.encode("utf-8")
    else:
        data = canonical_json(value).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def field_from_digest(digest_hex: str) -> int:
    """Map a SHA-256 hex digest into the BN254 scalar field."""
    return int(digest_hex, 16) % FIELD_MODULUS


def claim_field(subject: str, relation: str, obj: str) -> int:
    return field_from_digest(sha256_hex(
        {"subject": subject, "relation": relation, "object": obj}))


def _evidence_payload(prov: Provenance) -> list[dict[str, Any]]:
    entries = []
    for meta in prov.evidence_meta:
        entries.append({
            "source": meta.source,
            "text": meta.text,
            "cites": sorted(meta.cites),
            "depends_on": sorted(meta.depends_on),
            "primary_source": meta.primary_source,
            "verification": sorted(meta.verification),
            "falsifiable": meta.falsifiable,
            "primary_text": meta.primary_text,
            "verification_cases": [list(c) for c in meta.verification_cases],
            "predictions": [list(p) for p in meta.predictions],
        })
    if not entries:
        entries = [{"source": s, "text": t} for s, t in prov.evidence]
    return sorted(entries, key=canonical_json)


def evidence_field(winner: Provenance, rival: Provenance) -> int:
    """Digest of both claims' full evidence sets, as a field element.

    Computed off-circuit; the circuit only binds this value into
    the commitment (see module docstring for what that does and
    does not prove).
    """
    return field_from_digest(sha256_hex({
        "winner": _evidence_payload(winner),
        "rival": _evidence_payload(rival),
    }))


@dataclass(frozen=True)
class EncodedAxes:
    tier: int
    reputation_milli: int
    independence_milli: int

    @property
    def key(self) -> tuple[int, int, int]:
        return (self.tier, self.reputation_milli, self.independence_milli)


def encode_axes(axes: ClaimAxes) -> EncodedAxes:
    tier = axes.executed_validity_tier
    reputation_milli = round(axes.reputation * 1000)
    independence_milli = round(axes.independence * 1000)
    if not 0 <= tier <= 3:
        raise ValueError(f"executed validity tier out of range: {tier}")
    if not 0 <= reputation_milli <= 1000:
        raise ValueError(f"reputation out of range: {axes.reputation}")
    if not 0 <= independence_milli <= MAX_INDEPENDENCE_MILLI:
        raise ValueError(
            f"independence too large to attest: {axes.independence}")
    return EncodedAxes(tier, reputation_milli, independence_milli)


def outcome_of(winner: EncodedAxes, rival: EncodedAxes) -> int:
    """1 = winner stronger, 0 = tie (abstain), 2 = rival stronger."""
    if winner.key > rival.key:
        return 1
    if winner.key < rival.key:
        return 2
    return 0


# ---------------------------------------------------------------------------
# Bridge to AegisProof-mini
# ---------------------------------------------------------------------------

class AegisBridge:
    """JSON-over-stdio adapter to the external AegisProof-mini.

    The subprocess argv is fixed (node + bridge script); request
    data travels on stdin only, never through a shell.
    """

    def __init__(self, node: str | None = None,
                 bridge_path: Path | None = None,
                 timeout: float = 180.0) -> None:
        self.node = node or shutil.which("node")
        self.bridge_path = bridge_path or _BRIDGE
        self.timeout = timeout

    @classmethod
    def available(cls) -> bool:
        bridge = cls()
        if not bridge.node or not bridge.bridge_path.exists():
            return False
        try:
            bridge.call("info")
            return True
        except (AegisUnavailable, AegisError):
            return False

    def call(self, command: str, **payload: Any) -> dict[str, Any]:
        if not self.node:
            raise AegisUnavailable("node executable not found")
        if not self.bridge_path.exists():
            raise AegisUnavailable(f"bridge not found: {self.bridge_path}")
        request = json.dumps({"command": command, **payload})
        try:
            proc = subprocess.run(
                [self.node, str(self.bridge_path)],
                input=request, capture_output=True, text=True,
                timeout=self.timeout, check=False)
        except subprocess.TimeoutExpired as exc:
            raise AegisError(f"bridge command timed out: {command}") from exc
        if len(proc.stdout) > 4 * 1024 * 1024:
            raise AegisError("bridge output too large")
        try:
            result = json.loads(proc.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError) as exc:
            raise AegisError(
                f"bridge returned non-JSON for {command}: "
                f"{proc.stdout[-200:]!r} {proc.stderr[-200:]!r}") from exc
        if not result.get("ok"):
            raise AegisError(
                f"bridge {command} failed: {result.get('error', result)}")
        return result


# ---------------------------------------------------------------------------
# 1. Decision attestation
# ---------------------------------------------------------------------------

@dataclass
class DecisionAttestation:
    """A verifiable bundle: claim + outcome + proof, no evidence."""

    claim: tuple[str, str, str]
    rival_claim: tuple[str, str, str]
    outcome: int
    public_signals: list[str]
    proof: dict[str, Any]
    vkey_sha256: str
    rule_version: int = RULE_VERSION
    schema: str = BUNDLE_SCHEMA

    @property
    def commitment(self) -> str:
        return self.public_signals[1]

    def to_bundle(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "rule_version": self.rule_version,
            "claim": list(self.claim),
            "rival_claim": list(self.rival_claim),
            "outcome": self.outcome,
            "public_signals": list(self.public_signals),
            "proof": self.proof,
            "vkey_sha256": self.vkey_sha256,
        }

    @classmethod
    def from_bundle(cls, bundle: dict[str, Any]) -> "DecisionAttestation":
        if bundle.get("schema") != BUNDLE_SCHEMA:
            raise ValueError(f"unknown bundle schema: {bundle.get('schema')}")
        return cls(
            claim=tuple(bundle["claim"]),
            rival_claim=tuple(bundle["rival_claim"]),
            outcome=int(bundle["outcome"]),
            public_signals=[str(s) for s in bundle["public_signals"]],
            proof=bundle["proof"],
            vkey_sha256=str(bundle["vkey_sha256"]),
            rule_version=int(bundle["rule_version"]),
        )


def build_attestation(cycle: KnowledgeCycle,
                      winner: tuple[str, str, str],
                      rival: tuple[str, str, str],
                      bridge: AegisBridge | None = None,
                      salt: int | None = None) -> DecisionAttestation:
    """Prove the adjudication outcome for a rival pair of claims.

    Both claims must be provenance-tracked web claims (human-taught
    claims outrank the axes by fiat and are refused).  The axes are
    quantized to milli-units for the circuit; if quantization would
    change the outcome versus the float adjudication key, this
    refuses rather than attesting a different decision.
    """
    bridge = bridge or AegisBridge()
    winner_prov = cycle.provenance.get(winner)
    rival_prov = cycle.provenance.get(rival)
    if winner_prov is None or rival_prov is None:
        raise ValueError("both claims must be provenance-tracked")
    for label, prov in (("winner", winner_prov), ("rival", rival_prov)):
        if "human" in prov.contributors:
            raise ValueError(
                f"{label} claim is human-taught; it outranks the axes "
                "rule by fiat and cannot be attested as an axis decision")
    winner_axes = cycle.claim_axes(*winner)
    rival_axes = cycle.claim_axes(*rival)
    assert winner_axes is not None and rival_axes is not None
    encoded_winner = encode_axes(winner_axes)
    encoded_rival = encode_axes(rival_axes)
    outcome = outcome_of(encoded_winner, encoded_rival)
    float_outcome = (
        1 if winner_axes.adjudication_key > rival_axes.adjudication_key
        else 2 if winner_axes.adjudication_key < rival_axes.adjudication_key
        else 0)
    if outcome != float_outcome:
        raise ValueError(
            "axes are too close to attest at milli-unit precision; "
            "quantization would change the outcome")

    claim = claim_field(*winner)
    evidence = evidence_field(winner_prov, rival_prov)
    salt = secrets.randbelow(FIELD_MODULUS) if salt is None else salt
    commitment = bridge.call("poseidon", inputs=[
        str(claim), str(evidence),
        str(encoded_winner.tier), str(encoded_winner.reputation_milli),
        str(encoded_winner.independence_milli),
        str(encoded_rival.tier), str(encoded_rival.reputation_milli),
        str(encoded_rival.independence_milli),
        str(salt),
    ])["hash"]
    result = bridge.call("prove", witness={
        "claimField": str(claim),
        "commitment": str(commitment),
        "outcome": str(outcome),
        "ruleVersion": str(RULE_VERSION),
        "evidenceField": str(evidence),
        "salt": str(salt),
        "tierW": str(encoded_winner.tier),
        "repW": str(encoded_winner.reputation_milli),
        "indW": str(encoded_winner.independence_milli),
        "tierL": str(encoded_rival.tier),
        "repL": str(encoded_rival.reputation_milli),
        "indL": str(encoded_rival.independence_milli),
    })
    public_signals = [str(s) for s in result["publicSignals"]]
    expected = [str(claim), str(commitment), str(outcome),
                str(RULE_VERSION)]
    if public_signals != expected:
        raise AegisError(
            f"public signals mismatch: {public_signals} != {expected}")
    return DecisionAttestation(
        claim=winner, rival_claim=rival, outcome=outcome,
        public_signals=public_signals, proof=result["proof"],
        vkey_sha256=result["vkeySha256"])


def verify_attestation(attestation: DecisionAttestation,
                       bridge: AegisBridge | None = None) -> bool:
    """Verify a bundle: local consistency, then the Groth16 proof.

    Local checks bind the bundle's plaintext claim/outcome/rule to
    the proof's public signals, so swapping the claimed outcome or
    the claim after proving fails even before cryptography runs.
    """
    bridge = bridge or AegisBridge()
    if attestation.rule_version != RULE_VERSION:
        return False
    if len(attestation.public_signals) != 4:
        return False
    expected = [
        str(claim_field(*attestation.claim)),
        attestation.public_signals[1],
        str(attestation.outcome),
        str(RULE_VERSION),
    ]
    if attestation.public_signals != expected:
        return False
    result = bridge.call(
        "verify", proof=attestation.proof,
        publicSignals=attestation.public_signals,
        vkeySha256=attestation.vkey_sha256)
    return result.get("verified") is True


# ---------------------------------------------------------------------------
# 2. Sealed audit chain
# ---------------------------------------------------------------------------

@dataclass
class SealedLog:
    """Hash-chained log entries; seal the head with ML-DSA-87."""

    entries: list[dict[str, Any]] = field(default_factory=list)

    @property
    def head(self) -> str:
        return self.entries[-1]["hash"] if self.entries else "0" * 64

    def append(self, kind: str, payload: Any) -> dict[str, Any]:
        entry = {
            "seq": len(self.entries),
            "kind": kind,
            "payload": payload,
            "prev": self.head,
        }
        entry["hash"] = sha256_hex(entry)
        self.entries.append(entry)
        return entry

    def append_cycle_snapshot(self, cycle: KnowledgeCycle) -> None:
        """Chain the audit log and a provenance snapshot of a cycle.

        Evidence text is bound by digest, not copied into the chain.
        """
        for event in cycle.audit_log:
            self.append("audit", {"step": event.step,
                                  "detail": event.detail})
        for key in sorted(cycle.provenance):
            prov = cycle.provenance[key]
            axes = cycle.claim_axes(*key)
            self.append("provenance", {
                "claim": list(key),
                "status": prov.status,
                "sources": sorted(prov.sources),
                "contributors": sorted(prov.contributors),
                "evidence_digest": sha256_hex(_evidence_payload(prov)),
                "executed_validity_tier":
                    axes.executed_validity_tier if axes else None,
                "reputation": axes.reputation if axes else None,
                "independence": axes.independence if axes else None,
            })

    def append_attestation(self, attestation: DecisionAttestation) -> None:
        """Anchor a decision commitment in the chain at seal time."""
        self.append("decision-attestation", {
            "claim": list(attestation.claim),
            "rival_claim": list(attestation.rival_claim),
            "outcome": attestation.outcome,
            "commitment": attestation.commitment,
            "vkey_sha256": attestation.vkey_sha256,
        })

    @staticmethod
    def verify_chain(entries: Sequence[dict[str, Any]]) -> bool:
        prev = "0" * 64
        for seq, entry in enumerate(entries):
            if entry.get("seq") != seq or entry.get("prev") != prev:
                return False
            body = {k: entry[k] for k in ("seq", "kind", "payload", "prev")
                    if k in entry}
            if set(body) != {"seq", "kind", "payload", "prev"}:
                return False
            if sha256_hex(body) != entry.get("hash"):
                return False
            prev = entry["hash"]
        return True

    def seal_digest(self) -> str:
        return sha256_hex({"schema": SEAL_SCHEMA,
                           "length": len(self.entries),
                           "head": self.head})

    def seal(self, bridge: AegisBridge, secret_key_hex: str) -> dict[str, Any]:
        """Sign (length, head) with ML-DSA-87 via AegisProof-mini.

        The secret key is the caller's; this module never stores it.
        Whoever holds it can seal a rewritten chain, so key custody
        is the trust boundary (see docs/aegis-integration.md).
        """
        if not self.verify_chain(self.entries):
            raise ValueError("refusing to seal a broken chain")
        result = bridge.call("mldsa-sign", secretKey=secret_key_hex,
                             digest=self.seal_digest())
        return {"schema": SEAL_SCHEMA, "length": len(self.entries),
                "head": self.head, "signature": result["signature"]}

    @staticmethod
    def verify_seal(entries: Sequence[dict[str, Any]],
                    seal: dict[str, Any], public_key_hex: str,
                    bridge: AegisBridge) -> bool:
        """Chain recomputation + length/head match + ML-DSA verify.

        Truncation and extension are caught by the signed length;
        rewriting any entry breaks the chain or moves the head.
        """
        if seal.get("schema") != SEAL_SCHEMA:
            return False
        if seal.get("length") != len(entries):
            return False
        if not SealedLog.verify_chain(entries):
            return False
        head = entries[-1]["hash"] if entries else "0" * 64
        if seal.get("head") != head:
            return False
        digest = sha256_hex({"schema": SEAL_SCHEMA,
                             "length": len(entries), "head": head})
        result = bridge.call("mldsa-verify", publicKey=public_key_hex,
                             signature=seal.get("signature", ""),
                             digest=digest)
        return result.get("verified") is True
