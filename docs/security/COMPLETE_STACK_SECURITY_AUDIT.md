# HARU Complete Stack — Security Audit

Security review of `fire_ocean/haru_*.py` and `fire_ocean/ultra_seal.py`
in this working tree (2026-12-14, version `0.1.0`,
`haru-language-v1`). Based on code/doc reading and the recorded
completion-mission audit (`docs/haru-completion-report.md`); this
document is not a penetration test and nothing here is
independently evaluated. Status labels follow
`docs/architecture/COMPLETE_STACK_AUDIT.md`.

## Threat model

HARU is a local, in-process research library. It has no server, no
network code, no authentication, and no multi-tenancy. The assets are
the integrity of stored evidence (claims, provenance, history), the
honesty of acceptance decisions, and the sealed evaluation set.

Actors considered:

1. **Untrusted text author** — controls text fed to L1 directly or via
   L10 external ingestion (web pages, documents). Goals: get held/
   false material admitted as asserted support; get instructions
   followed; inflate apparent source independence; crash or hang the
   process.
2. **Malicious or careless caller** — controls API arguments
   (`source_id`, `derived_from`, checkpoints, budgets, paths). HARU
   mostly cannot distinguish this actor from the legitimate operator;
   where it cannot, that boundary is stated, not papered over.
3. **Tamperer with file access** — can edit checkpoints, backups,
   Ultra Seal manifests/ledgers, or the sealed set on disk. HARU
   detects some partial edits; it cannot authenticate anything
   (no signatures anywhere) and cannot prevent reading.
4. **The implementer's own blind spots** — systematic cue-grammar
   errors shared by extractor and gate. Treated as a security-relevant
   failure mode because it produces confident false acceptance.

Out of scope: OS/process compromise, Python interpreter bugs,
side channels, and Fire Ocean systems HARU does not integrate with
(browser, sources, graph, continual, autonomy — no code edges exist;
see dependencies doc). If HARU output is ever rendered in a UI or fed
to an LLM, that consumer owns escaping/instruction-separation there;
HARU's guarantee is only that external text is stored as data with
provenance, never executed by HARU itself. There is no
`eval`/`exec`/`pickle`/`subprocess` in the HARU or Ultra Seal modules
(verified by search).

## Gate bypass paths audited

The gate is the admission boundary; bypass = material entering memory
or acceptance without contract checks. Paths examined:

| Path | Result |
|---|---|
| `HaruMemory.add` / `add_correction` | Run analyze → organize → gate internally; FAIL/HOLD/UNVERIFIED raise `GateRefusal`, memory unchanged. Claimless text is HOLD. No public raw-append; `_append` is private, reached only after PASS or via gate-checked `restore`. Contract-tested. |
| `restore(checkpoint)` smuggling | Every record gate-checked; strict atomic validation (unknown keys, strict types, referential integrity, duplicate flags must reproduce) before appending anything. Tampered-but-self-consistent checkpoints still restore — see checkpoint trust below. |
| Tampered language/structure objects | Gate recomputes `analyze`/`organize` and requires exact match: claim omission, kind renaming (e.g. to "fact"), span trimming to drop a cue, fabricated pronoun resolution, empty structure for held text all FAIL. Kind whitelist + subclass type required. Malformed fields FAIL rather than raising. |
| Tampered verdicts | `validate_verification` recomputes support/counter/held/unknown/time-mismatched sets from observations; counterevidence omission FAILs; same-source/derived/duplicate-only acceptance FAILs; unspecified provenance is UNVERIFIED, inflating its count FAILs. |
| `admit_to_memory` with duck-typed memory | Gate duck-types memory (no import, breaks the cycle). If the object provides `_gated_append`, that hook is trusted to gate; otherwise the gate runs first, then public `add` is used. **Residual:** a duck-typed memory whose `_gated_append`/`add` does not actually gate would weaken admission silently. Only `HaruMemory` is contract-tested in this role; do not pass untrusted memory objects. |
| L7 `KnowledgeBase.ingest` | Goes through gated `HaruMemory.add`/`add_correction`; refusals are structured results, no private-append path. Batch partial failure cannot smuggle: each item gates independently. |
| L10 external ingestion | Non-quarantined text goes through gated `add`; quarantined text never enters memory. `reliability` label cannot bypass gate or add roots. |
| L11 `HaruSystem.ingest` | Limits before admission; gate refusal raises `AdmissionRefused`. `ingest_external` returns outcome dict; memory unchanged unless admitted. |
| L8 proposal `apply()` | Records only; cannot mutate cue tables or code at runtime, so the learning layer is not a code-injection path. Checkpoint claiming APPLIED without backing events is refused on restore. |
| L9 planning | No executor; tasks are data. `checker_name` is a string label, never resolved or called by the planner. |
| Private-name access (`_append`, `_gated_append`) | Python-level privacy only. Code already running in-process can call privates or mutate objects directly; HARU does not defend against in-process code, and no claim is made that it does. |

**Systematic-error caveat (the important one):** the gate recomputes
with the same L1/L2 code and cue definitions as the extractor. It
catches inconsistency and tampering, but a missing hearsay cue or a
wrong scope rule passes extractor and gate identically and can reach
acceptance. The completion mission's P0 #2 (missing hearsay/
speculation cues upgraded to asserted and accepted) was exactly this
class. Mitigation is process, not code: adversarial tests, sealed
evaluation aggregates, and the external evaluation protocol. An
independent checker not sharing cue code is **unimplemented**.

## Injection (L10 and direct text)

- External text is sanitized with `sanitize.sanitize_untrusted_text`
  (C0/C1 control, bidi, and zero-width stripping + NFC), which blocks
  terminal-escape/log-forging characters and lookalike-entity
  splitting in stored text. Identity fields use the single-line
  variant. Sanitization mutates text before analysis, so spans and
  evidence ids refer to the sanitized text — consistent, but callers
  comparing against the raw page must account for it.
- Injection screening is a conservative EN/JA pattern list
  (instruction override, system-prompt impersonation/extraction, role
  reassignment). Matches are **quarantined**: not admitted, returned
  as `held_material` outside memory, so they can never act as asserted
  support. Known error rates are unmeasured: benign articles
  *discussing* prompt injection quarantine (false positive); novel
  phrasings evade (false negative). Screening is a first line; the
  structural second line is that even admitted external text only
  becomes claims with provenance, subject to gate + ≥2-root
  acceptance, and HARU never executes instructions in text.
- Direct L1 input has no injection screen (by design: `analyze` is a
  pure text→claims function). Callers feeding untrusted text directly
  to `HaruMemory.add`/`HaruSystem.ingest` get gate + provenance
  protections but not quarantine; route untrusted material through
  L10.
- `fetched_at` is caller-supplied ISO-8601, validated for format,
  never invented — but also never verified against reality. A caller
  can backdate. `quote_span` is range-validated against the text.
- Source identity canonicalization (`ext:<host>`, scheme ignored,
  `www.` stripped, IDNA/lowercase, userinfo/query/fragment excluded)
  prevents inflating independence by URL variation of one host.
  Residual: distinct subdomains/hosts under one operator are distinct
  roots (undetected), and non-URL `ext-id:` identifiers can be minted
  freely by the caller. Both are the provenance mimicry boundary.

## Checkpoint / backup / ledger trust

- **No authenticity anywhere.** Memory checkpoints, L8 ledger
  checkpoints, L9 plan checkpoints, L12 backups, and the Ultra Seal
  ledger carry no signatures. Restore verifies internal consistency
  and gate contracts; a wholly fabricated but self-consistent history
  (invented sources, invented derivation, correct hashes) passes.
  Treat checkpoint files as trusted input: whoever can write one
  controls the history HARU will believe.
- L12 backup SHA-256 detects corruption and partial tampering of the
  envelope; anyone can recompute it after editing, so it is an
  integrity check, not authentication. Backup write is atomic
  (tmp file in destination directory + fsync + `os.replace`) and
  refuses to back up state failing integrity, so corrupt state is not
  laundered into a "verified" backup. Restore verifies envelope,
  hash, strict checkpoint restore, and full integrity before
  returning; nothing is partially restored.
- Ultra Seal ledger is an **unsigned hash chain**: editing, deleting,
  or reordering entries breaks `verify_chain()`, but rewriting the
  entire chain from genesis verifies cleanly. Publish manifest/ledger
  hashes alongside any reported result so rewrites are visible
  against the published copy. Budget is **caller-supplied**
  (`budget=10` default); code does not enforce the policy value.
  Lv2 encryption and Lv4 third-party custody are **unimplemented**;
  filesystem access to the sealed set is not prevented, only
  evaluation-path access is made visible and countable. Aggregate
  sanitization (numbers/short labels, bounded shapes) reduces but
  does not eliminate information encoding in numbers — hence budget +
  ledger as companion controls.
- Path handling: backup/restore/ledger/manifest paths are
  caller-supplied and used as given (parent directories created on
  backup). HARU does not sandbox paths; callers must not pass
  attacker-controlled paths.

## Provenance mimicry

Independence is computed from declared `source_id` / `derived_from`.
Enforced: same source = one root; derived republication inherits
roots and adds none; unspecified provenance = unverified, zero toward
acceptance; ambiguous/absent parents collapse to one unverified
placeholder and never expand or retroactively resolve; cycles
collapse to one unverified root; same-host external URLs collapse to
one root. **Not enforceable from declarations:** two declared sources
secretly colluding, one operator minting many source ids/hosts,
false `derived_from` omission (claiming independence for a copy), or
false derivation claims. Declared signals move the boundary; they do
not remove it. Any deployment needing real independence must anchor
source identity outside HARU (authenticated feeds, custody, signing)
— **unimplemented** here.

## ReDoS and algorithmic DoS

- **Fixed:** CodeQL `py/redos` in the negation-trailing suffix scan.
  The repeated-alternation regex backtracked exponentially on input
  like repeated から…x, reachable via `analyze` on untrusted text.
  Replaced with a position-DP scan accepting exactly the same
  language in polynomial time, with regression tests (commit
  `1334c10` in this tree's history). Status: implemented,
  contract-tested.
- Remaining regex use is cue matching over clause text; no other
  exponential pattern is known, but no systematic ReDoS audit of every
  pattern has been done — **unverified** beyond the fixed case and
  existing tests.
- `validate_context` order-invariance checking is permutation-based
  (all permutations up to 4 texts, deterministic sample above, count
  reported). Completion-mission measurements: 20 texts ≈ 78 ms,
  50 ≈ 396 ms. Bounded sampling keeps it finite, but gate validation
  of large contexts is the known hot spot (P2, below).
- Memory operations use linear scans (duplicate/root/query/
  contradictions). Measured ~0.7 ms/add at 500 records; 5,000-record
  behaviour unmeasured. Dependency-root computation is iterative over
  SCC condensation (1,600-deep chains OK; no recursion limit issue).
- `evidence_id` is 64-bit truncated SHA-256. Collision attack is
  theoretical at research scale; a collision would conflate evidence
  identity. Recorded as P2 in the completion audit; unreproduced.

## Resource limits

- L12 `HaruConfig` defaults: `max_input_chars=20000` per text,
  `max_records=10000`, `max_claims_per_text=200`; positive ints only,
  strict `from_dict`. L11 enforces limits **before** admission
  (cheap char/record checks before extraction, claim count after);
  refusal raises `InputTooLarge`/`ResourceLimitExceeded` and leaves
  memory unchanged.
- Limits are **opt-in by entry point**: direct `HaruMemory.add`,
  `KnowledgeBase.ingest`, and `analyze` enforce no size limits.
  Callers exposing HARU to untrusted volume must go through
  `HaruSystem` (or enforce their own limits) — otherwise a single
  huge text or unbounded record count is a memory/CPU exhaustion
  vector. Checkpoint restore likewise has no size cap; a crafted
  giant checkpoint is parsed and gate-checked record by record.
- Event logger callbacks: exceptions swallowed, event emitted after
  the state change, so a hostile/buggy logger cannot block or falsely
  refuse admission. Logger receives structured dicts including source
  identifiers; log destinations are the caller's responsibility
  (stored text itself is sanitized only on the L10 path).
- No rate limiting, quotas per source, or backpressure exist.
  **Unimplemented**, consistent with local-library scope.

## Findings register

### Earlier mission (completion audit, 2026-12-14)

All reproduced before fixing; details in
`docs/haru-completion-report.md`. Counts are grouped findings as
recorded there.

- **P0: 5, all fixed** with regression tests — (1) object missing
  from match key (false acceptance on wrong-object evidence);
  (2) hearsay/speculation cue gaps upgraded to asserted and accepted;
  (3) gate not recomputing (omission/kind-rename/span-trim/pronoun
  fabrication passed); (4) verification gate trusting declared
  counterevidence (omission made accepted verdicts pass);
  (5) `derived_from` evidence-id expansion inflating dependency roots.
- **P1: 13 groups, all fixed** — negation scope, lexical-ない polarity
  flips, multi-claim partial acceptance, verify ignoring time,
  reported polarity, subject time-word stripping destroying names,
  causal-marker gaps/false positives, provenance type confusion
  (char-split `derived_from`, non-string `source_id`), verify node
  identity, cycle-memo order dependence, correction
  branching/duplicate-target/evidence-vanishing, mutable provenance
  retained by reference, checkpoint type-validation leaks.
- **P2: 9 groups, fixed or accepted as documented limits** —
  claimless admission, stats root scope, deep-chain recursion, gate
  exceptions on malformed fields, `source_id` whitespace variants,
  evidence-id truncation (accepted, theoretical), `validate_context`
  cost (bounded sampling), question/imperative/classical-negation
  assertion, condition/pronoun cue false positives.
- Post-audit: CodeQL ReDoS (above) found by CI and fixed; sealed
  held-out run once (recovery 16/24, forbidden assertions 3, budget
  9/10 remaining) — the forbidden assertions are the empirical
  reminder that P0-class confident error is reduced, not eliminated.

### This mission (Complete Stack audit)

No new reproduced P0/P1 bypass was found in this documentation audit;
the findings are structural residuals, classified by deployment risk:

- **P1 (design residual):** gate shares L1/L2 cue code — systematic
  grammar error passes both sides (confident-error channel; sealed
  forbidden assertions show it is live). Independent checker
  unimplemented.
- **P1 (design residual):** provenance mimicry — independence rests
  on self-declared `source_id`; collusion/minting undetectable.
- **P1 (design residual):** unsigned checkpoints/backups/ledger —
  fabricated self-consistent history restores cleanly; whole-chain
  ledger rewrite verifies; budget caller-supplied.
- **P2:** duck-typed memory trust in `admit_to_memory`; resource
  limits only via L11/L12 entry points; injection pattern list
  false positives/negatives unmeasured; subdomain/host multiplicity
  counts as independence; `validate_context` cost at large n;
  linear-scan memory; 64-bit evidence-id truncation; version strings
  duplicated as literals (`fire_ocean/version.py` absent) risking
  drift between `haru_api`/`haru_ops`/`pyproject.toml`.
- **P2 (process):** layer-numbering mismatch (3a/3b, stage 5, no
  code-level 6) can misdirect security discussion to the wrong
  module; these documents mitigate by naming modules.

## Residual risks and recommendations

1. Do not expose HARU directly to untrusted volume or multi-writer
   use without an outer layer: size/rate limits, authenticated
   source identity, signed checkpoints, and access control are all
   **unimplemented** and would be that layer's job.
2. Route untrusted text through L10 (sanitize + quarantine), never
   straight into memory; treat `held_material` as untrusted data in
   any downstream consumer, especially LLM prompts.
3. Publish Ultra Seal manifest/ledger hashes with any sealed result;
   keep the budget at the protocol value (9/10 remaining) and record
   any decision to raise it.
4. Priorities if hardening continues: independent (non-cue-sharing)
   checker or external annotation per the evaluation protocol;
   checkpoint signing; limits enforced in `HaruMemory` itself;
   systematic ReDoS review of remaining patterns; measured
   injection-screen error rates on non-sealed data.
5. Until independent evaluation exists, describe HARU as
   implemented and contract-tested with one sealed aggregate run —
   not as secure, accurate, or production-ready.
