# HARU Hardening Program — Final Report (2026-12-14)

Local only. No commit/push/PR/publication in this program.
Version 0.1.0 and haru-language-v1 unchanged.
Baseline 677 tests -> **933 passed** (full suite, 118s).

## 1. Independent Checker
`fire_ocean/haru_independent.py` (~870 lines), 96 tests.
Does not import haru_language/haru_structure (AST test enforces).
Own cue grammar from spec; wired into gate as
`independent_checker` check in validate_language_result, so
admission inherits it. Demonstrated common-cause catch:
との噂だ asserted by main grammar, recomputation PASS,
independent checker FAIL, admission refused, memory unchanged.
Limit: shared-spec blind spots remain; PASS != truth.

## 2. Provenance strengthening
SourceRegistry, 3-gram shingle Jaccard fingerprinting
(threshold 0.8), timing/republication flags, downgrade-only.
Wired into verify()/validate_verification: near-duplicate
republication under a fresh source_id yields 0 verified roots
and no acceptance. Design decision during integration:
identical short texts (<20 normalized chars) are exempt —
two observers can independently write 「扉は開いた。」;
identical/near-duplicate longer texts are suspicious.
29 + 11 wiring tests. Limit: paraphrase evades; similarity
is not proof of derivation; identity/timestamps self-declared.

## 3. Signed Memory
`fire_ocean/haru_signed.py` (729 lines), 38 tests.
Hash-chained records, HMAC-SHA256 checkpoint envelope,
key file outside repo (0600), classify SIGNED_OK/TAMPERED/
UNSIGNED_LEGACY, legacy only with explicit allow_legacy +
warning, tamper/reorder/delete-middle/forge rejected
atomically. Wired: HaruMemory.checkpoint_signed() /
restore_signed(). Limit: HMAC symmetric (verifier can forge),
no freshness/rollback protection, no confidentiality.

## 4. External evaluation preparation
`fire_ocean/haru_eval.py`, 26 tests, 37-case same-author dev
set (NOT independent). Dev metrics: recovery 15/15,
false-acceptance 0.108 (4 cases), hold 0.216, rejection 0,
coverage 0.595. Forbidden hits: という話だ, ば-condition,
場合は, 出典不明の話では. Sealed set not run (budget kept).

## 5. Fire Ocean integration
`fire_ocean/haru_graph_adapter.py` (755 lines), 26 tests.
Only asserted + gate-PASS + complete S/P/O + non-causal
claims become graph facts; everything else annotated
non-fact with reason; no causal edges; provenance/evidence
preserved; round-trip for facts. Limit: graph.Triple has no
attribute slots, adapter AnnotatedTriple is provenance
source of truth, native conversion is lossy boundary.

## 6. Performance
validate_context(50): ~704ms -> ~115ms warm (analyze calls
2850 -> 150) via bounded per-text/claim caches; contradiction
detection linearized with equivalence fuzz tests;
check_order_invariance sampled (cap 12, exhaustive=False
reported honestly). integrity_check(500): ~2388ms ->
~1400-1540ms; ~98% is gate/memory re-gating (diagnosed).
add superlinearity diagnosed (O(n) scans per add in
haru_memory) with incremental-index fix proposed, NOT yet
implemented. 29 tests. Load noise noted; operation counts
are primary evidence.

## 7. Static analysis / type checking
ruff 0.17.7 + mypy 2.4.1 config in pyproject.toml.
Owned new modules: ruff 113 -> 0, mypy strict 35 -> 0.
Real bug fixed: ultra_seal.load_manifest AttributeError on
non-dict JSON. Remaining scoped: ruff 229 (mostly UP
autofixable), mypy 76 in pre-existing modules, queued in
docs/static-analysis.md.

## Remaining risks
- Independent evaluation still not done; dev set same-author.
- Shared-spec blind spots (checker + main grammar).
- Paraphrase republication evades fingerprinting.
- HMAC symmetric; no rollback/freshness protection.
- add() O(n) scans; integrity_check re-gating cost.
- Ruff/mypy backlog in pre-existing modules.
- Adjacent Fire Ocean systems integrated only via adapter.
