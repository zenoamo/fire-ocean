# HARU Complete Stack — Final Report

Final report for the HARU Complete Stack mission in this working tree
(2026-12-14, version `0.1.0`, `haru-language-v1`). Companion
documents: `docs/architecture/COMPLETE_STACK_AUDIT.md` (audit and
status vocabulary), `docs/architecture/COMPLETE_STACK_DESIGN.md`
(per-layer design), `docs/architecture/COMPLETE_STACK_DEPENDENCIES.md`
(import graph), `docs/security/COMPLETE_STACK_SECURITY_AUDIT.md`
(threat model and findings register),
`docs/testing/COMPLETE_STACK_TEST_REPORT.md` (test record),
`docs/testing/EXTERNAL_EVALUATION_PROTOCOL.md` (how independent
evaluation would be done), and
`docs/performance/COMPLETE_STACK_BENCHMARK.md` (measured performance).
Status labels follow the audit doc; nothing in HARU is independently
evaluated.

## Verdict: COMPLETE WITH LIMITATIONS

All twelve mission layers exist as implemented, testable cores with
cross-layer integration tests, adversarial tests, and documentation.
That is what "complete" means here — and the limitations are real and
listed, not footnotes:

- **No independent evaluation.** All tests are same-author contract
  tests on invented inputs. The only measurement against data the
  implementer did not tune on is one sealed held-out run from before
  this mission (recovery 16/24, forbidden assertions 3, confident
  error in 2 cases). Natural-text accuracy is unverified.
- **Closed cue grammar.** L1 classifies by surface cue lists; it does
  not understand Japanese and does not generalize to free syntax.
- **Self-declared provenance.** Independence is counted by dependency
  roots computed from declared `source_id`/`derived_from`; collusion
  and source-id minting are undetectable from declarations.
- **Unsigned checkpoints, backups, and ledger.** Restore verifies
  internal consistency, not authenticity; a fabricated self-consistent
  history restores cleanly. The Ultra Seal budget is caller-supplied.
- **No executor, no live fetch, no CLI/HTTP.** L8 learning is
  proposal-only, L9 planning is data-only, L10 ingestion is offline,
  L11 is an in-process facade with no `__init__` export.
- **Adjacent Fire Ocean systems are not integrated** (page-dict
  adapter only; no Claim↔Triple conversion).
- **Static/type tooling absent.** `mypy`/`ruff`/`flake8`/`pyright`
  are not in the environment; static and type checks were not run.

## Layer status

Mission numbering 1–12; code labels differ for 3 (3a/3b), 5 ("stage
5"), and 6 (gate/provenance unnumbered in code) — see the audit doc's
mapping table. Modules are named alongside numbers everywhere.

| Mission layer | Module(s) | Status | Limits stated plainly |
|---|---|---|---|
| L1 Language | `haru_types.py`, `haru_language.py` | implemented, contract-tested | Closed cue grammar; no Japanese understanding; accuracy unverified beyond one sealed aggregate |
| L2 Structure | `haru_structure.py` | implemented, contract-tested | Exact matching; no synonym/paraphrase merging; predicate-core heuristic can over-merge |
| L3 Context + Reasoning | `haru_context.py` (3a), `haru_reason.py` (3b) | implemented, contract-tested | Exact-name/exact-object/exact-time; single-claim, non-causal; multi-hop unimplemented |
| L4 Memory | `haru_memory.py` | implemented, contract-tested | Append-only, gated admission; in-process; unsigned checkpoints; linear scans |
| L5 Backward reasoning | `haru_backward.py` ("stage 5") | implemented, contract-tested | Conclusion → premises over `verify`'s rules; invents no premise or evidence; categorical status, no probability |
| L6 Gate + Provenance | `haru_gate.py`, `haru_provenance.py` (unnumbered in code) | implemented, contract-tested | Recomputing gate, PASS ≠ true; shares L1/L2 cue code, so systematic grammar error passes both sides |
| L7 Knowledge | `haru_knowledge.py` | implemented, contract/integration-tested | View + admission layer over L4; held claims admissible as held, never support |
| L8 Learning | `haru_learning.py` | implemented, contract-tested | Proposal-only; `apply()` records a human-landed change, no automatic self-modification; unsigned ledger |
| L9 Planning | `haru_planning.py` | implemented, contract-tested | Plans as data; no executor, scheduler, or side effect |
| L10 External ingestion | `haru_external.py` | implemented, contract/integration-tested | Offline interface, no live fetch; sanitize + injection quarantine; pattern-list screen, error rates unmeasured |
| L11 API facade | `haru_api.py` | implemented, integration-tested | `HaruSystem` in-process facade; no CLI/HTTP; no `__init__` export; does not import L7/stage-5 |
| L12 Operations | `haru_ops.py` | implemented, contract/integration-tested | Limits/integrity/atomic backup/logging hooks; backup hash is integrity, not a signature; limits opt-in by entry point |
| — Ultra Seal (sibling) | `ultra_seal.py` | Lv1+Lv3 implemented, contract-tested | Lv2 encryption and Lv4 custody unimplemented; unsigned hash-chained ledger; caller-supplied budget |

L1–L6 are the pre-existing contract stack; L5 (backward), L7–L12, and
Ultra Seal are new in this working tree. Adjacent Fire Ocean systems
(browser, sources, evidence book, truth discovery, relation graph,
continual/autonomy, prose extraction, Ultra Manager) are **not
integrated**: the sole adapter is the L10 page-dict shape
(`external_document_from_page`), and Claim↔Triple conversion does not
exist.

## New implementation (this mission)

| File | Lines |
|---|---:|
| `fire_ocean/haru_knowledge.py` | 702 |
| `fire_ocean/haru_backward.py` | 445 |
| `fire_ocean/haru_learning.py` | 1,301 |
| `fire_ocean/haru_planning.py` | 796 |
| `fire_ocean/haru_external.py` | 576 |
| `fire_ocean/haru_api.py` | 463 |
| `fire_ocean/haru_ops.py` | 364 |
| **Total new implementation** | **4,647** |

New tests: `test_haru_knowledge_backward.py` 37,
`test_haru_learning_planning.py` 31,
`test_haru_external_api_ops.py` 31,
`test_haru_complete_stack.py` 56 (integration/adversarial) — **155
new tests** total.

## New / changed files (working tree, verified via `git status`)

Modified (tracked):

- `docs/haru.md`
- `fire_ocean/haru_gate.py`
- `fire_ocean/haru_language.py`

Untracked (new):

- Implementation: `fire_ocean/haru_api.py`,
  `fire_ocean/haru_backward.py`, `fire_ocean/haru_external.py`,
  `fire_ocean/haru_knowledge.py`, `fire_ocean/haru_learning.py`,
  `fire_ocean/haru_ops.py`, `fire_ocean/haru_planning.py`,
  `fire_ocean/ultra_seal.py`
- Tests: `tests/test_haru_complete_stack.py`,
  `tests/test_haru_external_api_ops.py`,
  `tests/test_haru_failure_categories.py`,
  `tests/test_haru_knowledge_backward.py`,
  `tests/test_haru_learning_planning.py`, `tests/test_ultra_seal.py`
- Docs: `docs/architecture/COMPLETE_STACK_AUDIT.md`,
  `docs/architecture/COMPLETE_STACK_DEPENDENCIES.md`,
  `docs/architecture/COMPLETE_STACK_DESIGN.md`,
  `docs/security/COMPLETE_STACK_SECURITY_AUDIT.md`,
  `docs/testing/EXTERNAL_EVALUATION_PROTOCOL.md`,
  `docs/testing/COMPLETE_STACK_TEST_REPORT.md`,
  `docs/performance/COMPLETE_STACK_BENCHMARK.md`,
  `docs/COMPLETE_STACK_FINAL_REPORT.md` (this file),
  `docs/haru-sealed-heldout-eval.md`, `docs/ultra-seal.md`,
  `docs/ultra-seal-ledger.jsonl`, `docs/ultra-seal-manifest.json`
- Example: `examples/ultra_seal_demo.py`

The working tree is **uncommitted**. This mission made **no commit,
no push, no PR, and no publication**. PR #12 remains open and
unmerged; PR #11 previously merged the original L1–L4/gate/provenance
stack to `main`.

## Test totals

- Baseline pre-mission: **522 collected** (305 HARU incl. 33
  failure-category + 15 Ultra Seal + 202 other Fire Ocean), Python
  3.12.3, pytest 9.2.0 in a `/tmp` venv.
- New: **155** (37 + 31 + 31 + 56).
- Full suite: **677 passed, 0 failures, in 92.50 s** (522 + 99 + 56).
  HARU subtotal 460 = 305 + 155; 460 + 15 Ultra Seal + 202 other =
  677. Per-file breakdown in the test report.
- **Static/type check not run:** `mypy`, `ruff`, `flake8`, and
  `pyright` are absent from the environment.

## Findings: P0 / P1 / P2

- **This mission: 1 P1 found and fixed, no new P0.** Injection-pattern
  gaps in `haru_external.py` (e.g. adverb insertion evading the
  pattern screen) were found, fixed, and covered by regression tests.
  The screen remains a conservative pattern list — benign discussion
  of prompt injection quarantines, novel phrasings can evade, error
  rates unmeasured.
- **Prior completion mission: 5 P0, all fixed** with regression tests
  (object missing from match key; hearsay/speculation cue gaps
  reaching acceptance; gate not recomputing; counterevidence
  omission; `derived_from` root inflation), plus 13 P1 groups fixed
  and 9 P2 groups fixed or accepted as documented limits. Details in
  `docs/haru-completion-report.md` and the security audit.
- **Residual structural risks** (design residuals, per the security
  audit):
  - **P1:** gate shares L1/L2 cue code — systematic grammar error
    passes extractor and gate identically (the sealed run's forbidden
    assertions show this channel is live); independent checker
    unimplemented.
  - **P1:** provenance mimicry — independence rests on self-declared
    `source_id`; collusion/minting undetectable.
  - **P1:** unsigned checkpoints/backups/ledger — fabricated
    self-consistent history restores cleanly; whole-chain ledger
    rewrite verifies; Ultra Seal budget caller-supplied.
  - **P2:** duck-typed memory trust in `admit_to_memory`; resource
    limits only via L11/L12 entry points; injection-screen error
    rates unmeasured; subdomain/host multiplicity counts as
    independence; `validate_context` cost at large n; linear-scan
    memory (superlinear admission by 10,000 records); 64-bit
    evidence-id truncation; version strings duplicated as literals
    (`fire_ocean/version.py` absent) risking drift; layer-numbering
    mismatch (3a/3b, stage 5, no code-level 6).

## Performance summary

Measured on Python 3.12.3, Linux x86_64, 4 CPUs; full tables in
`docs/performance/COMPLETE_STACK_BENCHMARK.md`. All figures measured,
none estimated (including the 10,000-record run).

- Admission: 0.88 / 0.86 / 0.89 / 1.00 ms per record at 10 / 100 /
  500 / 1,000 records; 10,000 records measured at 25.68 s total
  (2.57 ms/record, superlinear). Knowledge-base ingest similar.
- Checkpoint size: 132,111 bytes (UTF-8) at 500 records; 264,511
  bytes at 1,000 — linear.
- At 500 records: query 3.1 ms, verify 48.1 ms, explain 64.4 ms,
  integrity_check 1,048 ms (ok).
- `validate_context` at 50 texts: 471 ms median, PASS.
- No regression against the pre-mission baseline. Hotspots:
  `validate_context` permutations, `integrity_check`, and admission
  superlinearity at 10,000 records.

## Unimplemented

Japanese understanding / free-syntax generalization; paraphrase and
synonym merging; pronoun/discourse resolution; causal inference;
multi-claim and multi-hop reasoning; numeric epistemic probabilities;
automatic self-modification (L8 is proposal-only); task
execution/scheduling (L9 is data-only); live web fetching in HARU
(L10 is an offline interface); CLI/HTTP surface and `__init__` exports
(L11 is an in-process facade); checkpoint signing and provenance
verification; concurrent/multi-writer memory; Fire Ocean graph and
adjacent-system integration (no Claim↔Triple); Ultra Seal Lv2
encryption and Lv4 third-party custody; `fire_ocean/version.py`
(version strings are duplicated literals); an independent
non-cue-sharing checker; rate limiting / per-source quotas.

## Unverified

Independent evaluation (not done — no external annotators, dataset, or
agreement measurement); natural-text extraction accuracy beyond the
single pre-mission sealed aggregate; whether L8 proposals actually
improve extraction; injection-screen false-positive/false-negative
rates; systematic ReDoS review of remaining cue patterns beyond the
fixed case; behaviour beyond 10,000 records; long-term knowledge
quality under real-web volume; comparison against existing
knowledge-management / truth-discovery baselines; static/type
correctness (tooling absent, not run).

## Sealed held-out

Evaluated **once before this mission**: expected-fact recovery 16/24,
forbidden assertions 3, confident error in 2 cases. **Not re-run** in
this mission; no sealed content appears in any document or test.
Ultra Seal budget: **9/10 remaining** at the default budget. The
manifest postdates run #1, so it constrains subsequent runs only.

## Version and publication

- Version **0.1.0, unchanged**. Language identifier
  `haru-language-v1`, unchanged. `fire_ocean/version.py` does not
  exist and was not invented.
- **Commit / push / PR / publication in this mission: none.** Working
  tree uncommitted; PR #12 still open and unmerged.

## Closing statement

HARU is a deterministic, abstention-first knowledge-structuring stack
whose invariants — held material never upgraded to support, no causal
claims, independence by dependency roots, gated admission,
append-only history, proposals instead of self-modification, plans
instead of execution, quarantined external text — are implemented and
adversarially regression-tested across all twelve layers. It should
be described as implemented and contract-tested with one sealed
aggregate run — not as accurate, secure, or production-ready — until
independent evaluation per
`docs/testing/EXTERNAL_EVALUATION_PROTOCOL.md` exists.

**Verdict: COMPLETE WITH LIMITATIONS.**
