# HARU Complete Stack — Test Report

Test record for the HARU stack in this working tree (2026-12-14,
version `0.1.0`, `haru-language-v1`). Status labels follow
`docs/architecture/COMPLETE_STACK_AUDIT.md`: everything here is
**contract-tested** or **integration-tested** by same-author tests on
invented inputs. Nothing is independently evaluated. Passing tests
assert contract/rule behaviour; they are not natural-language accuracy
evidence (see `docs/testing/EXTERNAL_EVALUATION_PROTOCOL.md`).

## Environment

- Python 3.12.3, pytest 9.2.0, run from a `/tmp` virtual environment.
- **Static/type checking was not run.** `mypy`, `ruff`, `flake8`, and
  `pyright` are absent from the environment; no type-check or lint
  result is claimed anywhere in these documents.

## Baseline (pre-mission)

522 tests collected before this mission's new layers:

| Group | Collected |
|---|---:|
| HARU (incl. 33 failure-category tests) | 305 |
| Ultra Seal | 15 |
| Other Fire Ocean | 202 |
| **Total** | **522** |

Numbers from other trees describe other states and must not be mixed
with these: 472 (completion-mission final), 507 (PR #12 branch).

## New tests in this mission

155 new tests, all passing:

| File | Collected | Covers |
|---|---:|---|
| `tests/test_haru_knowledge_backward.py` | 37 | L7 knowledge views/admission, stage-5 backward explanation |
| `tests/test_haru_learning_planning.py` | 31 | L8 proposal lifecycle/ledger, L9 plan state machine |
| `tests/test_haru_external_api_ops.py` | 31 | L10 external ingestion/quarantine, L11 facade, L12 ops |
| `tests/test_haru_complete_stack.py` | 56 | Cross-layer integration + adversarial (25 test functions, parametrized to 56 cases) |
| **Total new** | **155** | |

## Full suite result

**677 passed, 0 failures, in 92.50 s** (522 baseline + 99 new layer
tests + 56 integration/adversarial). Collection re-verified for this
report: 677 tests collected.

## Breakdown by file (collected counts)

HARU and Ultra Seal test files, collected with
`pytest --collect-only`:

| File | Collected |
|---|---:|
| `tests/test_haru_audit_fixes_gate.py` | 89 |
| `tests/test_haru_audit_fixes_layers.py` | 43 |
| `tests/test_haru_complete_stack.py` | 56 |
| `tests/test_haru_context_reason.py` | 16 |
| `tests/test_haru_external_api_ops.py` | 31 |
| `tests/test_haru_failure_categories.py` | 33 |
| `tests/test_haru_gate.py` | 41 |
| `tests/test_haru_knowledge_backward.py` | 37 |
| `tests/test_haru_language.py` | 23 |
| `tests/test_haru_learning_planning.py` | 31 |
| `tests/test_haru_memory.py` | 9 |
| `tests/test_haru_provenance.py` | 21 |
| `tests/test_haru_record_identity.py` | 20 |
| `tests/test_haru_structure.py` | 10 |
| **HARU subtotal** | **460** |
| `tests/test_ultra_seal.py` | 15 |
| Other Fire Ocean test files | 202 |
| **Total** | **677** |

Arithmetic check: 460 = 305 baseline HARU + 155 new; 460 + 15 + 202 =
677.

## Integration / adversarial coverage

`tests/test_haru_complete_stack.py` (56 cases) exercises layers
together through public entry points and attacks the cross-layer
invariants. Coverage, by theme:

- **End-to-end pipeline:** language → structure/context/reason →
  gated memory → knowledge/backward → facade API in one flow.
- **No upgrade of held/unverified material:** unverified-provenance
  and held (reported/conditional/uncertain) material never becomes
  support at any layer; a gate HOLD never becomes PASS downstream.
- **Counterevidence and provenance survival:** counterevidence and
  dependency-root accounting preserved end to end; counterevidence
  omission across layers is caught.
- **Tamper resistance:** parametrized claim mutation (omission, kind
  renaming, span/cue trimming, fabricated fields) never admitted;
  structure/verdict dict tampering between layers rejected; forged
  L8 learning-ledger and L9 planning checkpoints rejected on restore.
- **Root inflation attacks:** same-source plus derived republication
  counts as one root; `derived_from` cycles collapse to a single
  unverified root end to end.
- **Checkpoint/backup atomicity:** bad `supersedes` references and
  parametrized checkpoint corruption refuse restore atomically
  (memory unchanged) through the facade; provenance-tampered backups
  refused.
- **Order invariance:** input-order permutations invariant across
  layers (entity set, claim multiset, contradiction set).
- **Duplicate and partial-failure handling:** duplicate registration
  across layers stays non-independent; batch ingestion partial
  failure leaves admitted items admitted and refused items out, with
  no rollback and no smuggling.
- **Correction isolation:** correcting one record does not delete or
  alter another; supersedes chains stay single.
- **Inference vs observation:** inferred/proposed material remains
  distinguishable from observed claims throughout.
- **Learning non-mutation:** L8 `apply()` never rewrites records or
  cue tables (proposal-only contract).
- **External injection:** EN/JA prompt-injection texts quarantined
  through the facade (never admitted, never support); malicious
  external input sanitized, reliability label never upgraded to
  trust. This suite includes the regression tests for this mission's
  one P1 finding: injection-pattern gaps in `haru_external.py`
  (e.g. adverb insertion between pattern words evading the screen),
  fixed with tests.
- **Planning from verdicts:** insufficient-evidence verdict generates
  investigation tasks ending in re-verify, as data only.

## Findings during this mission

- **P0: none new.** The prior completion mission's 5 P0s remain fixed
  with regression tests (see security audit).
- **P1: 1 found and fixed** — injection-pattern gaps in
  `haru_external.py` (adverb insertion etc. evading the conservative
  pattern screen); patterns tightened and regression tests added.
  The screen remains a pattern list: novel phrasings can still evade
  and benign discussion of prompt injection still quarantines;
  error rates are unmeasured.
- **P1/P2 structural residuals** (gate sharing L1/L2 cue code,
  self-declared provenance, unsigned checkpoints/ledger, and the P2
  list) are documented in
  `docs/security/COMPLETE_STACK_SECURITY_AUDIT.md`; they are design
  residuals, not test failures, and no test here closes them.

## Sealed held-out and independent evaluation

- The sealed held-out extraction set was evaluated **once before this
  mission** (expected-fact recovery 16/24, forbidden assertions 3,
  confident error in 2 cases). It was **not re-run** in this mission;
  no case content appears in any test or document. Ultra Seal budget:
  **9/10 remaining** at the default budget.
- **Independent evaluation: not done.** No external annotators, no
  evaluator-controlled dataset, no inter-annotator agreement.
  `docs/testing/EXTERNAL_EVALUATION_PROTOCOL.md` defines how that gap
  could be closed; until it is executed, HARU's evaluation status is
  contract-tested plus one sealed aggregate run.

## Not covered / unverified

- Natural-text extraction accuracy beyond the single sealed aggregate.
- Static/type correctness (tooling absent, not run).
- Injection-screen false-positive/false-negative rates on real text.
- Behaviour under concurrent/multi-writer use (in-process, single
  writer by design).
- Long-term knowledge quality under real-web volume; comparison
  against existing knowledge-management / truth-discovery baselines.
