# AegisProof-mini integration (independent repositories)

Fire Ocean and [AegisProof-mini](https://github.com/zenoamo/AegisProof-mini)
remain **independent repositories**.  Neither absorbs the other and
no code is copied across.  AegisProof-mini is used as an external
security foundation -- Poseidon commitments, Groth16 proving,
ML-DSA-87 authenticity, and its pinned circom toolchain -- through
a narrow interface owned by Fire Ocean:

- `fire_ocean/aegis.py` -- Python API (attestation, sealed chain).
- `security/aegis_bridge.mjs` -- JSON-over-stdio adapter.  It loads
  AegisProof-mini from a sibling checkout or `$AEGISPROOF_MINI_PATH`
  and exposes fixed commands (`info`, `setup`, `prove`, `verify`,
  `poseidon`, `mldsa-keygen/sign/verify`).  Request data travels on
  stdin only; the subprocess argv is fixed and shell-free.
- `security/circuit/decision.circom` -- Fire Ocean's own statement
  (the adjudication rule), compiled with circomlib from the
  AegisProof-mini checkout.  Build artifacts and the development
  ceremony cache live in `security/build/` (gitignored).
- The **attestation bundle** (`fire-ocean/decision-attestation-v1`,
  plain JSON) is the third-party exchange format.  A verifier
  needs the bundle plus the verification key whose SHA-256 the
  bundle pins; no Fire Ocean internals are required to check the
  proof itself.

Because the interface is the bundle format plus the bridge
protocol, either repository can evolve independently: AegisProof-mini
does not know Fire Ocean exists, and Fire Ocean degrades to
"bridge unavailable" (tests skip) when the sibling checkout or
node is absent -- which is the case in Fire Ocean's own CI.

## Architecture

```
KnowledgeCycle (frozen adjudication: executed tier -> reputation
                -> independence, ties abstain)
   |  claim_axes(winner), claim_axes(rival), provenance evidence
   v
fire_ocean/aegis.py
   |-- build_attestation() -- witness (axes, evidence digest, salt)
   |                          stays local, never in the bundle
   |-- SealedLog ---------- hash chain over audit + provenance
   |                          snapshot + decision commitments
   v  JSON on stdin (fixed argv, no shell)
security/aegis_bridge.mjs
   |-- loads AegisProof-mini (sibling / $AEGISPROOF_MINI_PATH)
   |     Poseidon, ML-DSA-87, pinned circom, snarkjs
   |-- decision.circom -> Groth16 proof
   v
attestation bundle (JSON)          sealed head (ML-DSA-87 signature)
claim, rival claim, outcome,       length + head hash, signed;
public signals, proof,             rewriting / reordering /
vkey SHA-256                       truncating entries is detected
```

## Integration 1: decision attestation

For a rival pair of provenance-tracked web claims, the circuit
proves, with the evidence and axes hidden:

> There exist adjudication axes for both claims and an
> evidence-set digest, bound with the public claim digest into the
> public Poseidon commitment
> `Poseidon(claimField, evidenceField, tierW, repW, indW, tierL,
> repL, indL, salt)`, such that Fire Ocean's predeclared rule
> (rule version 1: executed validity tier, then reputation, then
> independence, lexicographic) applied to those axes yields
> exactly the public outcome (1 winner stronger, 0 tie/abstain,
> 2 rival stronger).

Axes are quantized to milli-units (reputation 0..1000,
independence 0..64000); if quantization would change the outcome
versus the float adjudication key, attestation refuses instead of
attesting a different decision.  Human-taught claims outrank the
axes by fiat, so they are refused rather than dressed up as axis
decisions.  The claim and rival claim are public in the bundle
(the decision is *about* them); evidence text, sources, and axes
are not.

### What is proved / not proved

Proved (assuming Groth16 soundness and an honest ceremony):

- The public outcome is the rule-version-1 result on *some* axes
  and evidence digest bound into the public commitment.
- The commitment cannot later be opened to different axes or a
  different evidence digest (Poseidon binding, salted).

Not proved:

- That `evidenceField` really is the digest of the real evidence
  set.  It is computed off-circuit by Fire Ocean's canonical
  encoding; the circuit binds the value, not its derivation.
- That the axes were computed correctly from that evidence
  (independence clustering, executed checks, reputation).  That
  computation is the frozen `web_cycle.py` logic, outside the
  circuit.  Circuitizing it is future work, not claimed here.
- That the commitment was created at decision time, or by an
  honest party.  Anyone can commit fabricated axes and prove a
  consistent outcome.  Anchoring is integration 2's job: a
  commitment entered into the sealed chain and covered by a
  published signed head existed by seal time -- no stronger
  statement is made.
- Anything about whether the winning claim is *true*.  This
  attests the decision procedure, not the world.

## Integration 2: sealed audit chain

`SealedLog` hash-chains (SHA-256 over canonical JSON) audit
events, a provenance snapshot (status, sources, contributors,
evidence digest -- text itself is not copied in), and decision
commitments.  `seal()` signs `(length, head)` with ML-DSA-87 via
AegisProof-mini.  Against a published seal, rewriting, reordering,
inserting, truncating, or extending entries is detected
(`verify_seal`).  A bare prefix chain is internally valid, which
is exactly why the signed length matters.

Trust boundary: whoever holds the ML-DSA secret key can seal a
rewritten chain.  The module never stores the key; custody,
rotation, and head publication (where a third party can pin it)
are operational responsibilities, not solved here.  The key
transits the local bridge process on stdin/stdout in hex form;
run it only on a trusted machine.

## Ceremony, keys, performance

- The Groth16 setup is a **development ceremony**:
  single contributor, fixed entropy labels, cached in
  `security/build/` keyed by the r1cs hash.  It is not a
  production trusted setup; a real deployment needs a multi-party
  ceremony and published verification-key provenance.  The bundle
  pins the vkey SHA-256 so a verifier can detect key substitution
  relative to a key they trust.
- First `prove` compiles the circuit and runs the ceremony
  (minutes on this machine); later proofs reuse the cache.
  Measured timings are reported with the integration results, not
  promised here.
- The bridge requires node and the AegisProof-mini checkout with
  its `node_modules` installed.  Fire Ocean's core stays
  Python-only; this is an optional security layer, and the frozen
  evaluation files are untouched by it.

## Remaining work

- Circuitize axes derivation from evidence (or a Merkle-style
  evidence opening) so the proof covers computation, not just
  consistency with committed values.
- Real ceremony + vkey publication; ML-DSA key custody/rotation
  and head anchoring to an external medium.
- Attest abstentions and temporal/sense coexistence decisions,
  not only pairwise winner/rival outcomes.
- A standalone verifier that needs neither repository, only the
  bundle, the pinned vkey, and a Groth16 implementation.
