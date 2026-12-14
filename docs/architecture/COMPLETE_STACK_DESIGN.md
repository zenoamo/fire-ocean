# HARU Complete Stack — Design

Design reference for the HARU stack in `fire_ocean/haru_*.py` plus
`fire_ocean/ultra_seal.py`, as implemented in this working tree
(2026-12-14, version `0.1.0`, `haru-language-v1`). This describes the
code that exists; where a capability is absent it says
**unimplemented**, and where behaviour is asserted only by same-author
tests it says **contract-tested**, not independently evaluated.
Layer numbers follow the mission 1–12 scheme with code labels noted;
see `COMPLETE_STACK_AUDIT.md` for the mapping table and audit findings,
and `COMPLETE_STACK_DEPENDENCIES.md` for the import graph.

## Global design principles

1. **Claims, never facts.** There is no `ObservedFact` type. Language
   analysis produces claims whose epistemic status (asserted /
   reported / conditional / negated / uncertain / unknown) is part of
   the type. Later layers decide what, if anything, to accept.
2. **Nothing paraphrased into existence.** Subject/predicate/object,
   when present, are substrings of the exact source span. Omitted
   subjects stay `None`; pronouns stay unresolved even with one
   candidate; ambiguous readings keep all candidates.
3. **Abstention over confident error.** Held material (hearsay,
   conditional, speculation, wishes, questions, double negation,
   fiction framing, figurative markers) is held in its own claim type
   and never silently asserted or upgraded.
4. **No causation.** Relation proposals are `PROPOSED` /
   `executed=False`; causal connectives produce `cause_refused`.
   `causal_claim` and `hypothesis_accepted` are always `False` at L1;
   `discovered_rules` is always empty. `confidence` is cue presence
   (1.0 = cue substring present), explicitly not a probability; there
   is no `epistemic_probability` field.
5. **Independence by dependency roots**, not by text or record count.
   Unspecified provenance is unverified and counts zero toward
   acceptance.
6. **Gate before admission.** No public path writes memory without
   the validation gate recomputing the invariants. PASS means
   contract-consistent, not true.
7. **Append-only history.** Corrections supersede; nothing is
   overwritten or deleted. Identity is split: `evidence_id` (what the
   evidence is, content-derived) vs `record_id`
   (`<evidence_id>#<sequence>`, which stored record).
8. **Deterministic, JSON-shaped, no wall clock.** Same input →
   identical output; results are dataclasses with `to_dict()` or plain
   JSON-serializable dicts; ordering is by sequence number. Timestamps
   (`fetched_at`) are caller-supplied, never invented.
9. **Data, not instructions / proposals, not edits / plans, not
   execution.** External text is data (L10); learning produces
   proposals a human lands as code (L8); planning records state a
   caller transitions (L9).

## Per-layer design

### L1 — Language (`haru_types.py`, `haru_language.py`) · implemented, contract-tested

- **Responsibility:** split Japanese text into sentences/clauses,
  keep exact spans + deterministic evidence ids, classify each clause
  by surface cues, propose relations without executing them.
- **Data model:** `SourceSpan(start, end, text)`; `Claim` base
  (`span`, `evidence_id`, `subject`, `predicate`, `object`,
  `polarity` ∈ {+1, −1, 0}, `modality`, `cues`, `time_words`,
  `confidence`, `kind`) with subclasses `AssertedClaim`,
  `ReportedClaim` (+`source_hint`), `ConditionalClaim`
  (+`condition`, `consequent`), `NegatedClaim`, `UncertainClaim`
  (+`reason`), `Unknown` (+`reason`); `UnresolvedReference`,
  `AmbiguousInterpretation`, `RelationProposal`
  (`temporally_after` / `under_condition` / `reports` /
  `cause_refused`); `HaruLanguageResult` container.
  `evidence_id_for(text, start, end)` = `ev:` + first 16 hex of
  SHA-256 over offsets + full source text (64-bit truncation;
  collision handling theoretical only).
- **Input/output:** `analyze(text) -> HaruLanguageResult`, claims in
  source order. Cue-helper functions (`hearsay_cues_in`,
  `modality_cues_in`, `negation_cues_in`, `condition_cue_in`,
  `wish_cues_in`, `figurative_cues_in`, `fiction_framing_in`,
  `embedded_negation_cues_in`, `content_polarity`) are public because
  the gate re-derives with them.
- **Key rules:** negation counts only clause-finally (embedded
  negation holds the clause uncertain; lexical ない e.g. 危ない is not
  negation; double negation held at polarity 0). Held claims carry
  content polarity (reported ±1; conditional/uncertain −1 with scoped
  negation else 0). Ambiguous らしい/そうだ kept ambiguous.
- **Errors:** no exception contract for odd text — unparseable
  fragments become `Unknown`, claimless text yields zero claims
  (gate-HELD downstream). Closed cue grammar: out-of-grammar
  constructions misclassify or hold; accuracy **unverified**.

### L2 — Structure (`haru_structure.py`) · implemented, contract-tested

- **Responsibility:** organize L1 output without resolving anything:
  group claims by kind, collect explicit entities (source substrings
  with spans/evidence ids), enrich unresolved references with earlier
  candidate entities (`resolved` stays `False` even with one
  candidate), carry relation proposals through unchanged, build the
  ambiguity registry, detect duplicate claims.
- **Data model:** `Entity`, `DuplicateGroup` (`independent_count=1` —
  duplicates are not independent evidence), `AmbiguityEntry`,
  `HaruStructure`. Normalization helpers: `predicate_core`
  (suffix-stripping heuristic; 開いた/開かなかった share core 開,
  nominal predicates key on object), `claim_object_key`,
  `normalized_claim_key`, `effective_time_words`.
- **Input/output:** `organize(result) -> HaruStructure`.
- **Invariants:** held claims never duplicate asserted ones; different
  objects never duplicate; object `None` matches only `None`.
  No synonym/paraphrase merging (**unimplemented**); predicate-core
  can over-merge same-stem words.

### L3a — Context (`haru_context.py`) · implemented, contract-tested

- **Responsibility:** integrate multiple texts; merge entities by
  **exact name only**; detect contradictions; hold them ambiguous.
- **Data model:** `IntegratedClaim`, `Contradiction`
  (`status` held/ambiguous, `resolved=False`), `HaruContext`
  (`structures`, `integrated_claims`, `entity_names`,
  `contradictions`; `held_claims()`, `claim_multiset()`).
- **Input/output:** `integrate(texts) -> HaruContext`,
  `detect_contradictions(...)`. Entity set, claim multiset,
  contradiction set, and `to_dict` are invariant under input order.
- **Contradiction rule:** asserted vs negated, same subject +
  normalized content + object, explicit time words not separating
  them (same words, or unknown on either side). Different explicit
  times → no contradiction. Reported/conditional/uncertain never
  contradict asserted directly. Never auto-resolved.

### L3b — Reasoning (`haru_reason.py`) · implemented, contract-tested

- **Responsibility:** verify one hypothesis claim against
  observations; classify evidence; abstain by default.
- **Data model:** `HypothesisVerdict` (`status`, supporting /
  counter / held / unknown / time-mismatched evidence ids,
  `inference_path`, `assumptions`, `independent_support_count`,
  `support_roots`, `unverified_support_ids`, `accepted`,
  `acceptance_reason`, `causal_claim=False`).
  Statuses: `SUPPORTS` / `CONTRADICTS` / `INSUFFICIENT_EVIDENCE` /
  `UNIDENTIFIED` / `OUT_OF_MODEL`.
- **Input/output:** `verify(hypothesis, observations) ->
  HypothesisVerdict`; observations are plain strings (unspecified
  provenance) or `Observation(text, Provenance(...))`.
  `causal_marker_in(text)` exposed for the gate.
- **Rules:** exact match on subject + predicate core + object; time
  words must match exactly (both untimed or identical), mismatches
  held and listed; negation never flipped; held observations never
  upgraded; multi-claim or causal hypothesis → `OUT_OF_MODEL` with
  claims listed, never partially evaluated; unknown observations stay
  in the trace. **Acceptance:** `accepted=True` only for SUPPORTS +
  no counterevidence + ≥2 verified dependency roots + no unverified
  support. Multi-hop/causal reasoning **unimplemented**.

### Gate + Provenance (unnumbered in code; mission L6) · implemented, contract-tested

- **Provenance** (`haru_provenance.py`): `Provenance(source_id,
  derived_from, origin_note)`, `Observation`, `ProvenanceNode`,
  `RootAnalysis`; `dependency_roots`, `independent_roots`,
  `record_dependency_roots`, `expected_duplicate_of`,
  `as_observation`. Roots: shared `source_id` = one root
  `source:<id>`; `derived_from` inherits parents' roots transitively
  (own source adds none); unspecified source = unverified placeholder
  `unverified:<record_id>`; ambiguous/absent bare evidence-id parent =
  single unverified placeholder `derived:<evidence_id>`, never
  expanded, never retroactively resolved; derivation cycles collapse
  to one unverified root `cycle:<min record id>`. Computed over the
  SCC condensation, iteratively, order-invariant. `source_id` is
  self-declared (mimicry boundary).
- **Gate** (`haru_gate.py`): recomputes rather than spot-checks.
  `validate_language_result` re-runs `analyze` and requires exact
  match (subclass types, kind whitelist, every field);
  `validate_structure` recomputes `organize` (UNVERIFIED without
  language result/text, never PASS on structure alone);
  `validate_context`, `validate_verification` (recomputes
  support/counter/held/unknown/time-mismatched sets; counterevidence
  omission FAILs), `validate_memory`, `validate_provenance`,
  `gate_observation`, `admit_to_memory`. Malformed/tampered objects
  FAIL; the gate does not raise on them.
- **Decision state machine (per check and overall):**
  `PASS` (ran, holds) · `FAIL` (ran, violated) · `HOLD` (invariants
  hold but held material blocks admission as settled evidence) ·
  `UNVERIFIED` (could not run; never counted as success) · `NA`
  (does not apply; excluded from pass counts, counts reported).
  Overall precedence: **FAIL > HOLD > UNVERIFIED > PASS**.
  `admit_to_memory` / `HaruMemory.add` mutate memory only on overall
  PASS. `GateReport(decision, checks, admitted, record_evidence_id,
  record_id)`, `GateCheck(name, status, reason, evidence_ids)`,
  `GateRefusal` exception carrying the report.
- **Known limit:** gate shares L1/L2 cue code, so systematic grammar
  errors pass both sides (see audit). Gate checks invariants, not
  truth; it cannot verify `source_id` honesty or checkpoint
  authenticity.

### L4 — Memory (`haru_memory.py`) · implemented, contract-tested

- **Responsibility:** append-only evidence store; the only writer is
  gated admission.
- **Data model:** `MemoryRecord(sequence, evidence_id, source_text,
  claims, time_words, supersedes, duplicate_of, provenance)`;
  `record_id = <evidence_id>#<sequence>`. `supersedes` /
  `duplicate_of` / `derived_from` reference record ids; bare
  evidence-id shorthand normalized only when unambiguous among
  earlier records.
- **Input/output:** `HaruMemory.add(text, source_id=…,
  derived_from=…)`, `add_correction(...)` (raise `GateRefusal`,
  memory unchanged, on FAIL/HOLD/UNVERIFIED — including claimless
  text, HOLD "no claims"); `records` / `history` / `query(subject)` /
  `contradictions()` (live view: non-duplicate, non-superseded) /
  `stats()` (all-record + `live_*` fields, `texts_processed` counts
  stored-record analyses only); `checkpoint()` / `restore(data)` /
  `checkpoint_json()`.
- **State transitions:** record lifecycle is append → live →
  (superseded by correction | flagged duplicate). Corrections form a
  single chain: correcting a superseded record is refused (error
  names the live head), correcting a duplicate is refused pointing at
  the original, same-text same-source correction refused as no-op.
  Re-adding superseded text revives as a new live record. Identical
  text same source (or unspecified) = duplicate, never independent;
  different declared source = separate record, roots decide.
- **Checkpoint contract:** exact JSON round-trip; restore strict and
  atomic (unknown keys rejected, strict types — `sequence` must be
  int not bool/float/str — referential integrity validated before
  appending anything, duplicate flags must reproduce, every record
  gate-checked). Old checkpoints without `record_id` restore only
  when references are unambiguous. **No signature/authenticity.**
  In-process only; linear scans.

### Stage 5 — Backward reasoning (`haru_backward.py`) · implemented, contract-tested

- **Responsibility:** conclusion → required premises; search
  observations for supporting *and* counter evidence; report what is
  missing. Invents no premise and no evidence; the verdict underneath
  is `verify`'s, so matching/polarity/time/held/independence rules are
  identical.
- **Data model:** `BackwardResult` (`conclusion`,
  `confidence_status` categorical only — no numeric probability,
  `premises`, `supporting_evidence`, `counterevidence`,
  `held_evidence`, `derivation_path`, `unresolved_dependencies`,
  `verification_status`, `verdict_status`, `accepted`,
  `support_roots`, `counter_roots`, `independent_support_count`,
  `unverified_support_ids`, `unknown_evidence`, `assumptions`,
  `causal_claim=False`; `missing_premises()`).
  Statuses: `SUPPORTED` / `CONTESTED` / `CONTRADICTED` /
  `INSUFFICIENT` / `UNIDENTIFIED` / `OUT_OF_MODEL`.
- **Input/output:** `explain(conclusion, observations,
  validate_with_gate=False)`, `explain_from_knowledge(...)`.
  Multi-claim or held conclusion → `OUT_OF_MODEL` with every claim in
  `unresolved_dependencies`; subjectless → `UNIDENTIFIED`; causal →
  `OUT_OF_MODEL`. `SUPPORTED` only when `verify` accepts; partial
  support is `INSUFFICIENT` with the exact missing premise named, not
  a weaker grade of supported. `verification_status` is
  `"UNVERIFIED"` unless gate validation is requested, and a gate PASS
  beside `OUT_OF_MODEL` means well-formed, nothing more.

### L7 — Knowledge (`haru_knowledge.py`) · implemented, contract/integration-tested

- **Responsibility:** view + admission layer over `HaruMemory`; no
  new storage, no new truth rule.
- **Data model:** `IngestItem(text, source_id, derived_from,
  origin_note)`, `IngestResult(admitted, text, gate_decision,
  record_id, evidence_id, sequence, duplicate, source_id,
  claim_kinds, held_claim_count, refusal_reasons, supersedes)`;
  `HELD_KINDS = (reported, conditional, uncertain)`,
  `DIRECT_KINDS = (asserted, negated)`.
- **Input/output:** `KnowledgeBase.ingest / correct / ingest_many`
  (never raise `GateRefusal`; refusal and invalid input are structured
  results, `gate_decision="INVALID"` for bad types; batch is
  partial-failure, results in input order, no rollback);
  `live_claims / held_claims / contradictions / quarantine` (live
  view), `stale(cutoff_sequence)` (history view; sequence-based only,
  `sequence_age` = distance from newest record), `source_summary`
  (all records, live/duplicate/superseded per source),
  `independence_report` (verified roots only), `observations()`,
  `stats()`, `checkpoint()` / `restore()`.
- **Held-claim decision (normative):** held claims admissible as held
  records when the gate passes them; visible in `held_claims()` /
  `quarantine()`; **never support** (`support_eligible=False`,
  counted on neither side of independence). Gate refusals of
  uncheckable held material are preserved, not worked around.

### L8 — Learning (`haru_learning.py`) · implemented, contract-tested

- **Responsibility:** capture failures, turn them into improvement
  proposals. **No automatic self-modification** — proposals are data;
  the code change is a human commit; this ledger is the audit trail.
- **Data model:** `FailureRecord` (sequence, `FailureOrigin`,
  `FailureCategory`, source text, detail, evidence ids, check names,
  gate decision, expected/observed), `Evaluation` (regression set id,
  before/after pass/fail; `regressed`/`improved`/`delta_*`),
  `ImprovementProposal` (`ProposalKind`: cue addition / rule change /
  other; target, proposed value, rationale, `proposed_by`,
  evaluations, approver, override reason, version tag, …),
  `LedgerEvent`, `ProposalLedger`. `CUE_TABLES` names the
  `haru_language` cue tuples a cue-addition proposal may target;
  nothing here writes into them. `classify_failure`,
  `generate_regression_test_spec` (spec as data, never executed here),
  `evaluate_proposal`.
- **Proposal lifecycle (state machine):**
  `PROPOSED → EVALUATED → APPROVED / REJECTED → APPLIED →
  ROLLED_BACK`. No approval before evaluation; no apply before
  explicit `approve(approver)`; approver ≠ proposer when
  `proposed_by` recorded (no self-approval); approving a regressed
  evaluation requires an explicit override reason; illegal transitions
  raise `LifecycleError`. `apply()` records human + version tag only;
  `rollback()` records the revert only.
- **Evaluation contract:** caller-supplied `regression_fn` over a
  caller-named **non-sealed** set; declaring `sealed=True` refused;
  before/after totals must match and be non-empty; the function
  receives a copy and cannot mutate lifecycle state. The module
  cannot verify what set the caller actually used.
- **Ledger:** append-only; accessors return copies; checkpoint/restore
  exact JSON, restore validates referential integrity and that status
  is backed by event history (crafted APPLIED without events refused).
  No authenticity/signature.

### L9 — Planning (`haru_planning.py`) · implemented, contract-tested

- **Responsibility:** task plans as data. **No executor**, scheduler,
  worker, or side effect beyond plan state.
- **Data model:** `Task(id, title, sequence, dependencies, priority,
  state, completion_criteria, checker_name, attempts, max_retries,
  result, error, kind, detail, evidence_ids, suspended_from)`,
  `Planner`, `PlanError`. `result`/`error` are strings or None so
  checkpoints stay exact JSON.
- **Task state machine:** `PENDING` (dependencies not all DONE) →
  `READY` (dependencies DONE; `ready_tasks()` priority order, larger
  first, ties by insertion sequence) → `RUNNING` (`attempts` counts
  starts) → `DONE` (terminal) or failure: retries left → back to
  `READY` with error recorded; exhausted (`max_retries` retries after
  the first attempt, so at most `max_retries + 1` runs) → `FAILED`
  (terminal). `SUSPENDED` via `suspend()` (whole plan) /
  `suspend_task()`; pre-suspend state remembered and restored on
  resume, readiness recomputed.
- **Rules:** `add_task` requires dependencies already present;
  `add_tasks` is atomic and allows intra-batch dependencies; duplicate
  ids, self-dependencies, duplicate dependencies, and cycles rejected.
  A task whose dependency FAILED terminally stays `PENDING`, reported
  blocked in `progress()`; never silently dropped or rerouted.
- **Generation:** `tasks_from_verdict(verdict_dict)` (seek independent
  source / verify provenance / resolve contradiction / resolve held
  claims / identify subject / review out-of-model scope, ending in a
  re-verify task; accepted SUPPORTS generates none),
  `tasks_from_contradiction(...)`,
  `Planner.add_investigation_tasks(...)`. Pure data.
- **Checkpoint:** exact JSON round-trip; strict restore (unknown keys,
  wrong types, duplicate ids, non-contiguous sequences,
  unknown/cyclic dependencies, state/attempt inconsistencies refused).
  No authenticity/signature.

### L10 — External ingestion (`haru_external.py`) · implemented, contract/integration-tested

- **Responsibility:** ingest caller-obtained external text safely,
  offline. **Never fetches**: no network/file/browser access, no
  import of `web_cycle` or any fetching module.
- **Data model:** `ExternalDocument(text, source_url, fetched_at,
  quote_span, reliability, found_by, title)` with `Reliability`
  (primary/secondary/unknown — label only) and `FoundBy` enums;
  `ExternalIngestResult(status, source_id, source_url, fetched_at,
  reliability, found_by, injection_suspected, injection_reasons,
  record_id, evidence_id, duplicate, gate_decision, held_material,
  contradictions)`.
- **Input/output:** `ingest_external(memory, doc) ->
  ExternalIngestResult` with status `admitted` / `quarantined` /
  `refused`; memory unchanged unless admitted; gate refusal reported,
  not raised. `external_document_from_page(page: dict, fetched_at=None,
  reliability=None)` adapts a Page-like dict (`url`/`source_url`,
  `text`/`body`, optional `title`/`found_by`/`fetched_at`/
  `reliability`/`quote_span`); `fetched_at` must come from dict or
  argument — never invented; bad dict raises `ValueError`.
  `derive_source_id`, `canonical_external_url`, `detect_injection`,
  `prepared_external_text` are public helpers.
- **Pipeline:** sanitize (`sanitize.sanitize_untrusted_text`:
  control/bidi/zero-width stripping + NFC) → injection screen
  (instruction override, system-prompt impersonation/extraction, role
  reassignment, EN/JA patterns) → quarantined material returned as
  `held_material` outside memory, never admitted, never support →
  otherwise gated `HaruMemory.add`; contradictions with existing
  memory retained and surfaced, never auto-resolved.
- **Source identity:** `source_id = ext:<host>` (+`:<port>` if
  non-default); scheme ignored (http/https same source), leading
  `www.` stripped, host lowercased/IDNA/trailing-dot stripped,
  userinfo/query/fragment excluded; same host different path = same
  root, full credential-stripped URL kept in `origin_note`; different
  subdomains = different ids (shared operators **not detected**).
  Non-URL identifier → `ext-id:<normalized>`; minting fresh ids per
  document to fake independence is the self-declaration boundary.
- **Limits:** injection detection is a conservative pattern list —
  benign discussion of prompt injection quarantines (false positive),
  novel phrasings evade (false negative). Gate + provenance are the
  second line, not a proof.

### L11 — API facade (`haru_api.py`) · implemented, integration-tested

- **Responsibility:** single entry point `HaruSystem` over gated
  memory (L4), `verify` (L3b), external ingestion (L10), ops (L12).
  Deliberately does **not** import L7 knowledge or stage-5 backward;
  `explain` is verify-based (verdict, inference path,
  supporting/counter evidence, live contradictions), not
  backward-chaining.
- **Data model / errors:** `HaruError` base; `InvalidInput`
  (also `ValueError`); `InputTooLarge` (carries limit detail,
  `to_dict()`); `AdmissionRefused` (carries gate decision + full
  report dict). `VERSION="0.1.0"`, `LAYER_ID="haru-api-v1"`,
  `LAYER_VERSIONS` map (language/external/api/ops/memory_checkpoint).
- **Input/output:** `ingest(text, source_id, derived_from,
  origin_note)`, `ingest_external(doc)`, `query(subject)`,
  `verify(hypothesis)`, `explain(conclusion)`, `contradictions()`,
  `status()`, `integrity_check()`, `checkpoint()` / `restore(data)` /
  `from_checkpoint(...)`, `backup(path)` / `restore_backup(path)`.
  Every return JSON-serializable. Limits enforced **before** admission;
  oversize ingest raises `InputTooLarge`, memory unchanged. Gate
  refusal on `ingest` raises `AdmissionRefused`; external ingestion
  returns its outcome dict (quarantine is expected, not exceptional).
  `verify`/`explain` run over the live view with provenance; ≥2
  verified roots still required; held material and reliability labels
  never upgraded into trust.
- **Logging:** optional `logger` callback receives structured event
  dicts (`ingest_admitted` / `ingest_refused` / `ingest_quarantined` /
  `checkpoint` / `restore` / `backup` / `restore_backup`); no global
  logging configuration; logger exceptions swallowed.

### L12 — Operations (`haru_ops.py`) · implemented, contract/integration-tested

- **Responsibility:** resource-limit config/enforcement, integrity
  check, atomic backup/verified restore, event-logging hooks.
- **Data model:** `HaruConfig(max_input_chars=20000, max_records=10000,
  max_claims_per_text=200)` — positive ints only, validated on
  construction, strict `from_dict` (unknown keys rejected);
  `HaruOpsError`, `ResourceLimitExceeded`, `BackupError`;
  `LAYER_ID="haru-ops-v1"`, `BACKUP_FORMAT="haru-backup-v1"`.
- **Input/output:** `check_input_limits(config, text_chars=…,
  current_records=…, claim_count=…)` checks only supplied sizes, so
  cheap limits run before extraction; refusal must leave memory
  unchanged (check before admitting). `integrity_check(memory) ->
  dict` (gate over whole memory + exact checkpoint round-trip +
  dependency-root recomputation consistency; reports, never raises, on
  bad state; verifies consistency, not truth/authenticity).
  `backup(memory, path)` refuses corrupt state, writes atomically
  (tmp file in destination dir + fsync + `os.replace`);
  `restore_backup(path)` verifies envelope, SHA-256, strict restore,
  and integrity before returning; nothing partially restored.
  `emit_event(logger, event)` delivers one dict, no timestamp added
  (stamping is the caller's logger's job), logger exceptions
  swallowed so observability never changes the outcome.
- **Backup format:** `{"format": "haru-backup-v1", "version": "0.1.0",
  "checkpoint": <haru-memory-v1 checkpoint>, "sha256": …}` over
  canonical checkpoint JSON. Hash detects corruption/tampering of
  contents; **not a signature** — anyone can recompute it.

### Ultra Seal (`ultra_seal.py`, sibling, unnumbered) · Lv1+Lv3 implemented, contract-tested

- **Responsibility:** control how a sealed evaluation set may be
  touched so measured performance cannot quietly become tuned
  performance. Standard library only; no sealed content is ever
  printed, logged, or embedded by the module.
- **Data model / errors:** manifest (`ultra-seal-manifest-v1`:
  relative paths, sizes, per-file SHA-256, aggregate SHA-256, manifest
  hash; symlinks refused, `__pycache__`/`*.pyc` excluded), ledger
  (`ultra-seal-ledger-v1` JSONL, hash-chained, `evaluation` entries
  consume budget, `access` entries log verifications/refusals);
  `UltraSealError`, `BudgetExceeded`, `ManifestMismatch`,
  `AggregateRejected`, `LedgerTampered`; `DEFAULT_BUDGET=10`.
- **Input/output:** `create_manifest / save_manifest / load_manifest /
  verify_manifest` (reports mismatched/missing/added paths only),
  `sanitize_aggregate` (numbers, booleans, short labels ≤24 chars, no
  sentence punctuation, bounded lists/nested dicts; long strings
  rejected), `Ledger` (`entries`, `verify_chain`,
  `evaluation_count`, `log_access`, `record_evaluation`),
  `verify_seal`, `run_sealed_evaluation(sealed_dir, evaluator_fn, *,
  manifest, ledger_path, budget=DEFAULT_BUDGET, evaluator_label,
  now=None)`, `record_backfilled_evaluation`, CLI `main`.
- **Run order (part of the discipline):** ledger chain verifies →
  manifest matches (mismatch refuses before evaluator runs, budget
  untouched, access logged) → budget remains (exhausted refuses,
  logged) → evaluator runs (**from here budget is consumed even on
  crash or rejected output** — access happened) → output sanitized,
  recorded, returned with `run_index` / `budget_remaining`.
- **Limits:** budget is **caller-supplied** (policy, not enforcement);
  ledger is an **unsigned** hash chain (whole-chain rewrite verifies);
  Lv2 encryption and Lv4 third-party custody **unimplemented**;
  filesystem-level reading is not prevented; sanitization is not a
  proof against encoding information in numbers — hence budget +
  ledger alongside it.

## Cross-layer invariants (summary)

| Invariant | Enforced where | Status |
|---|---|---|
| No observed-fact type; asserted ≠ true | L1 types, gate contract check | contract-tested |
| Relation proposals PROPOSED, never executed; no causal claim | L1, L2 carry-through, gate, L3b/stage-5 OUT_OF_MODEL | contract-tested |
| Held material never upgraded to support | L1 typing, L3b, stage 5, L7 `support_eligible=False`, L10 quarantine, L11 | contract-tested |
| Acceptance needs ≥2 verified roots, no counterevidence, no unverified support | L3b, stage 5, gate recomputation | contract-tested |
| Admission only on gate PASS; no public bypass | L4 `add`/`add_correction`/`restore`, L7, L10, L11 | contract-tested |
| Append-only; corrections supersede, single chain | L4, L7, L8 ledger | contract-tested |
| Contradictions held ambiguous, never auto-resolved | L3a, L4, L7, L10, stage 5 | contract-tested |
| References never auto-resolved; ambiguity preserved | L1, L2, gate | contract-tested |
| Exact-name/exact-object/exact-time matching; no wildcard | L2, L3a, L3b, stage 5 | contract-tested |
| Deterministic output; exact JSON checkpoint round-trips | L1, L4, L8, L9, L12 integrity | contract-tested |
| Limits checked before admission; refusal leaves memory unchanged | L11, L12 | integration-tested |
| Sealed evaluation: manifest → budget → aggregate-only | Ultra Seal | contract-tested (synthetic sets) |

## Security boundaries (design level; detail in security audit)

- **Untrusted text boundary** at L10 (sanitize + injection quarantine)
  and, for direct callers, at L1 itself (cue grammar over arbitrary
  strings; see ReDoS fix in security audit). Everywhere else, text is
  data: no layer executes, fetches, or follows instructions in it.
- **Trust boundary at provenance declarations**: roots are computed
  from declarations; honesty is assumed, not verified.
- **Trust boundary at checkpoints/backups/ledgers**: internal
  consistency and hash integrity only; no authenticity anywhere in
  the stack. Whoever can write a checkpoint can mint a self-consistent
  history that passes restore.
- **Human boundary at L8/L9**: code changes and task execution are
  human/caller acts recorded by the system, never performed by it.
- **No integration boundary crossed**: HARU does not call Fire Ocean
  browser/sources/graph/continual/autonomy code, and vice versa; the
  sole adapter is the L10 page-dict shape. Claim↔Triple conversion
  **unimplemented**.

## Explicit non-goals / unimplemented

Japanese understanding or free-syntax generalization; paraphrase/
synonym merging; pronoun/discourse resolution; causal inference;
multi-claim or multi-hop reasoning; numeric epistemic probabilities;
automatic self-modification; task execution/scheduling; live web
fetching in HARU; checkpoint signing or provenance verification;
concurrent/multi-writer memory; Fire Ocean graph integration;
Ultra Seal Lv2/Lv4. Each is a boundary decision or an absence, and
none should be described as present.
