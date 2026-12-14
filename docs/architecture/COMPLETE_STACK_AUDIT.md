# HARU Complete Stack — Audit

Local audit record, 2026-12-14. Scope: the HARU modules in
`fire_ocean/haru_*.py`, `fire_ocean/ultra_seal.py`, their tests, and
their boundary with the rest of Fire Ocean. This document records what
was verified by reading code and docs in this working tree; it is not
an independent evaluation.

## Status vocabulary (used in all five Complete Stack documents)

- **implemented** — code exists in this working tree.
- **contract-tested** — same-author tests assert the documented
  contract/rule behaviour on invented inputs.
- **integration-tested** — same-author tests exercise two or more
  layers together through a public entry point.
- **independently-evaluated** — measured by annotators/evaluators who
  did not write the implementation, on data they controlled.
  **Nothing in HARU has this status.**
- **unverified** — claimed or plausible, but not measured here.
- **unimplemented** — does not exist; named only as a boundary or plan.

## Baseline and provenance of this tree

- Package version `0.1.0` (`pyproject.toml`). Language identifier
  `haru-language-v1` (`HARU_LANGUAGE_ID`, `fire_ocean/haru_language.py:71`).
- **`fire_ocean/version.py` does not exist.** The mission text assumed
  it; that assumption is wrong and no such file was invented. Version
  strings are duplicated as literals (`VERSION = "0.1.0"` in
  `haru_api.py` and `haru_ops.py`, `LAYER_VERSIONS` in `haru_api.py`).
  Status: discrepancy recorded, **unimplemented** as a module.
- Pre-mission baseline: **522 tests collected** (305 HARU + 15 Ultra
  Seal + 202 other Fire Ocean). This is a collected count from the
  mission baseline, not re-measured for this document.
- PR #11 merged the original HARU stack (layers 1–4, gate, provenance)
  to `main` at `c27dbd2`. PR #12 (failure-category fixes) is open,
  green, and unmerged, with 507 tests on that branch. This working
  tree contains those failure-category fixes **plus** Ultra Seal and
  the new layers 5/7–12 modules, all uncommitted. Numbers from
  different trees must not be mixed: 472 (completion-mission final,
  `docs/haru-completion-report.md`), 507 (PR #12 branch), and 522
  (pre-mission collection in this tree) describe different states.
- The sealed held-out extraction set **has been evaluated once**
  (run #1). Mission text saying it was "not run" is stale — that was
  true at completion-report time and is no longer true. Aggregate
  only: expected-fact recovery 16/24, forbidden assertions 3.
  Ultra Seal budget: 9/10 runs remaining. No case content is recorded
  here or anywhere in these documents.
- HARU is a new implementation started 2026-12-14, guided by handover
  design contracts. The layers that handover described did not exist
  in this repository and were not restored (`docs/haru.md`).
- `fire_ocean/__init__.py` exports no HARU names; modules are imported
  directly. HARU modules are stdlib-only except `haru_external.py`,
  which imports `fire_ocean/sanitize.py` (also stdlib-only); importing
  through the `fire_ocean` package still pulls numpy via `__init__.py`.

## Layer numbering: mission 1–12 vs code docstrings

The mission numbers layers 1–12. Code docstrings use a related but
not identical scheme. This table is the mapping; where they disagree,
the code label is what a reader of the source will see.

| Mission | Code label | Module(s) | Status |
|---|---|---|---|
| 1 | layer 1 | `haru_types.py`, `haru_language.py` | implemented, contract-tested |
| 2 | layer 2 | `haru_structure.py` | implemented, contract-tested |
| 3 | layer 3a + 3b | `haru_context.py` (3a), `haru_reason.py` (3b) | implemented, contract-tested |
| 4 | layer 4 | `haru_memory.py` | implemented, contract-tested |
| 5 | "stage 5" | `haru_backward.py` | implemented, contract-tested |
| 6 | *(no module claims 6)* | `haru_gate.py` + `haru_provenance.py` are cross-cutting, unnumbered in code | implemented, contract-tested |
| 7 | layer 7 | `haru_knowledge.py` | implemented, contract/integration-tested |
| 8 | layer 8 | `haru_learning.py` | implemented, contract-tested |
| 9 | layer 9 | `haru_planning.py` | implemented, contract-tested |
| 10 | layer 10 | `haru_external.py` | implemented, contract/integration-tested |
| 11 | layer 11 | `haru_api.py` | implemented, integration-tested |
| 12 | layer 12 | `haru_ops.py` | implemented, contract/integration-tested |
| — | sibling, unnumbered | `ultra_seal.py` | Lv1+Lv3 implemented, contract-tested; Lv2/Lv4 unimplemented |

Audit finding: the mismatch itself (3a/3b split, "stage 5", missing 6,
gate/provenance unnumbered) is cosmetic but real. Any external
reference to "HARU layer N" is ambiguous for N ∈ {3, 5, 6} unless it
names the module. These documents name modules alongside numbers.

## Findings: layers 1–6 (the original contract stack)

### What it is

An implemented, contract-tested stack: cue-based Japanese claim
extraction (L1), structural organization without resolution (L2),
exact-name integration and single-claim hypothesis verification (L3),
append-only gated memory (L4), backward explanation over the same
verification rules (stage 5), and a recomputing validation gate plus
dependency-root provenance model (unnumbered). The completion mission
(`docs/haru-completion-report.md`) found and fixed 5 reproduced P0s
(object missing from match key; hearsay/speculation cue gaps reaching
acceptance; gate not recomputing, so tampered claims passed;
counterevidence omission; `derived_from` root inflation) plus P1s,
with regression tests. That history is evidence the contracts are
enforced, not evidence of natural-language accuracy.

### Structural limits (by design or by omission — stated plainly)

1. **Closed cue grammar.** L1 classifies by surface cue lists
   (hearsay, modality, negation, condition, wish, figurative, fiction
   framing, …). It does not understand Japanese and does not
   generalize to free syntax; constructions outside the cue lists are
   misclassified or held. Unmarked copula metaphor is asserted
   literally; conditional discovery scenes stay conditional; に-phrase
   roles are not extracted (`docs/haru.md`, known limits).
   Status: implemented as designed; accuracy on natural text
   **unverified** beyond the single sealed run's aggregates.
2. **Exact-name matching.** Entity merging (L3a), duplicate detection
   (L2), contradiction detection (L3a), and hypothesis matching (L3b)
   are exact on subject / predicate core / object / time words.
   No synonym or paraphrase merging; unspecified object matches only
   unspecified object (never a wildcard). Predicate-core normalization
   is a suffix-stripping heuristic that can over-merge same-stem
   words. Paraphrase handling: **unimplemented**.
3. **Single-claim, non-causal reasoning.** `verify` (L3b) and
   `explain` (stage 5) evaluate one claim. Multi-claim or held
   conclusions are `OUT_OF_MODEL`; causal hypotheses are
   `OUT_OF_MODEL` and `causal_claim` is always `False`. Temporal
   order and co-occurrence are never treated as causation. There is
   no multi-hop inference, no causal model, and no invented premise.
   Acceptance requires SUPPORTS + no counterevidence + ≥2 verified
   dependency roots + no unverified support; acceptance means "meets
   this layer's evidence bar", not "true".
4. **In-process, unsigned memory.** L4 is an in-memory append-only
   store; persistence is checkpoint JSON. Checkpoints carry no
   authenticity or signature — restore verifies internal consistency
   and gate contracts, not who produced the checkpoint. No indexing
   beyond linear scans; no concurrent-writer story.
5. **Self-declared provenance.** Independence is counted by dependency
   roots computed from declared `source_id` / `derived_from`. The
   model computes what follows *if* declarations are honest; it
   cannot detect two declared sources secretly colluding or one
   operator minting many source ids (mimicry boundary). Unspecified
   provenance is unverified and counts zero toward acceptance — that
   part is enforced.
6. **Gate recomputes with the same L1/L2 code.** The gate re-runs
   `analyze`/`organize`/`verify`-matching and requires exact
   agreement, which catches tampering, omission, kind renaming, span
   trimming, and counterevidence omission. But it shares cue
   definitions with the language layer, so a *systematic* cue-grammar
   error (a missing hearsay cue, a wrong scope rule) passes both
   sides identically. Recomputation mitigates inconsistency; it does
   not create an independent check of the grammar. The gate checks
   invariants, not truth: PASS means internally consistent under the
   closed cue grammar.
7. **Held-claim admission ambiguity — resolved by design decision.**
   The audit found it ambiguous whether reported/conditional/
   uncertain claims may enter memory at all. `haru_knowledge.py` (L7)
   resolves it: held claims are admissible **as held records** when
   the gate passes them (gate refusals of uncheckable held material,
   e.g. ambiguous hearsay, are preserved), are visible via
   `held_claims()`/`quarantine()`, and are **never support**
   (`support_eligible` is `False`; independence reports count them on
   neither side; backward reasoning inherits `verify`'s no-upgrade
   rule). Admissible-to-store ≠ admissible-as-support; only the
   first is granted. Status: implemented, contract-tested.

## Findings: layers 7–12 (new in this tree)

- **L7 `haru_knowledge.py`** — was partial/absent; now a view and
  admission layer over `HaruMemory` (`KnowledgeBase`). Adds no storage
  and no truth rule; admission always goes through the gated
  `HaruMemory.add`/`add_correction`. `ingest` returns structured
  `IngestResult` instead of raising; batch ingestion is partial-failure
  by design (no rollback). Views are live-only (non-duplicate,
  non-superseded) unless named otherwise; staleness is sequence-based
  only (no wall clock is invented). Implemented, contract- and
  integration-tested (`tests/test_haru_knowledge_backward.py`).
- **L8 `haru_learning.py`** — failure capture and improvement
  *proposals* only. **No automatic self-modification**: creating,
  evaluating, approving, or "applying" a proposal never mutates cue
  tables or any module at runtime; `apply()` records that a human
  landed the change plus a version tag, `rollback()` records the
  revert. Lifecycle `PROPOSED → EVALUATED → APPROVED/REJECTED →
  APPLIED → ROLLED_BACK`, no self-approval when `proposed_by` is
  recorded, regression evaluation over a caller-named **non-sealed**
  set (`sealed=True` refused outright). Append-only ledger;
  checkpoint/restore validates that status is backed by event history.
  Implemented, contract-tested (`tests/test_haru_learning_planning.py`).
  Whether proposals actually improve extraction: **unverified**.
- **L9 `haru_planning.py`** — task plans as data. **No executor**: no
  scheduler, no worker, no side effect beyond plan state; start/
  complete/fail record transitions a caller made.
  `tasks_from_verdict`/`tasks_from_contradiction` generate
  investigation tasks as data; nothing is fetched or checked.
  Implemented, contract-tested.
- **L10 `haru_external.py`** — offline external ingestion. **No live
  fetch**: no network, file, or browser access; the caller supplies
  text plus a caller-supplied `fetched_at`. Text is sanitized
  (`sanitize.sanitize_untrusted_text`); injection-suspected content is
  **quarantined** (not admitted, returned as `held_material`);
  non-quarantined text still goes through gated `HaruMemory.add`.
  Source identity is canonicalized to `source_id = ext:<host>`
  (scheme ignored, `www.` stripped, host lowercased/IDNA; same host =
  same root regardless of path). `reliability` is a label only, never
  auto-trusted. Implemented, contract/integration-tested
  (`tests/test_haru_external_api_ops.py`). Injection detection is a
  conservative pattern list: false positives and evasions both exist
  (see security audit).
- **L11 `haru_api.py`** — `HaruSystem` facade over gated memory,
  `verify`, external ingestion, and ops. Deliberately does **not**
  import the knowledge/backward layers; its `explain` is verify-based,
  not backward-chaining. All returns JSON-serializable; limits enforced
  before admission; gate refusal on `ingest` raises `AdmissionRefused`,
  external ingestion returns an outcome dict instead. Implemented,
  integration-tested.
- **L12 `haru_ops.py`** — `HaruConfig` limits (defaults
  `max_input_chars=20000`, `max_records=10000`,
  `max_claims_per_text=200`), integrity check, atomic backup /
  verified restore (`haru-backup-v1` envelope; SHA-256 detects
  corruption, is **not** a signature), structured event-logging hooks
  (no global logging config; logger exceptions swallowed).
  Implemented, contract/integration-tested.

## Adjacent Fire Ocean systems: not integrated

Stated plainly: **HARU is not integrated with the rest of Fire Ocean.**
Verified by import search: no HARU module imports, and no non-HARU
Fire Ocean module imports HARU (only `examples/haru_*_demo.py` do).

| Adjacent system | Boundary / adapter status |
|---|---|
| `browser.py`, `web_cycle.py` | No integration. The only adapter is dict-based: `haru_external.external_document_from_page(page: dict)` accepts a Page-*like* dict (`url`/`text`/optional fields) precisely so no fetching module is imported. Whoever produced the dict did the fetching. |
| `sources.py` | No integration. HARU source identity (`ext:<host>`) is its own canonicalization, independent of `sources.canonical_source_identity`; the two have not been reconciled. |
| `evidence_book.py`, `truth_discovery.py` | No integration. HARU dependency-root independence and Fire Ocean truth-discovery are separate models; no code converts between them. |
| `graph.py` (`Triple`, `RelationGraph`) | **Claim↔Triple conversion does not exist.** HARU claims never enter the relation graph; the gate report is the admission prerequisite for a graph writer that has not been built. |
| `ultra_manager/` | No integration. Ultra Seal is a sibling by analogy ("Ultra Manager controls how a system runs; Ultra Seal controls how a sealed set may be touched"), not by code. |
| `continual.py`, `autonomy.py`, `autonomy2.py` | No integration. L8 proposals and L9 plans do not feed continual learning or autonomy loops. |
| `prose_extract.py`, `extraction.py` | No integration. Two separate extraction paths exist in one repo; HARU does not consume prose-extractor output. |

Consequence: claims about "Fire Ocean + HARU" as a combined system
are **unverified/unimplemented**. What exists is a self-contained
HARU stack inside the Fire Ocean repository.

## Ultra Seal

- **Lv1 (hash commitment) implemented**: per-file SHA-256 manifest +
  aggregate hash, no sealed content, safe to publish.
- **Lv3 (access discipline) implemented**: hash-chained ledger,
  finite evaluation budget, aggregate-only sanitized output.
- **Lv2 (encryption) unimplemented. Lv4 (third-party custody)
  unimplemented** (process, not code).
- **Budget is caller-supplied**: `run_sealed_evaluation(...,
  budget=DEFAULT_BUDGET)` with `DEFAULT_BUDGET = 10`. Nothing stops a
  caller passing a larger budget; the ledger makes the choice visible,
  it does not enforce the policy value. Budget remaining 9/10 assumes
  the default.
- **Ledger is an unsigned hash chain**: editing/deleting/reordering
  breaks `verify_chain()`, but anyone with write access can rewrite
  the whole chain from genesis and it will verify. Tamper-evident
  against partial edits, not tamper-proof, not authenticated.
- Ordering honesty (`docs/ultra-seal.md`): the manifest for the HARU
  held-out was created *after* run #1, so for that run it proves
  nothing about substitution. It constrains subsequent runs.
- Ultra Seal cannot stop filesystem-level reading of a sealed set; it
  makes access through the evaluation path visible and countable.

## Overall audit judgment

Implemented and contract-tested: a deterministic, abstention-first
knowledge-structuring stack whose invariants (no upgrade of held
material, no causal claims, independence by dependency roots, gated
admission, append-only history) are enforced and adversarially
regression-tested. Integration-tested: L7/L10/L11/L12 paths through
public entry points. Independently evaluated: **nothing**. The single
sealed run (recovery 16/24, forbidden assertions 3) is the only
measurement against data the implementer did not tune on, and one run
of aggregates is a smoke signal, not an accuracy claim. Natural-text
accuracy, paraphrase handling, causal reasoning, Fire Ocean
integration, checkpoint authenticity, and provenance verification
remain unverified or unimplemented, as itemized above.
