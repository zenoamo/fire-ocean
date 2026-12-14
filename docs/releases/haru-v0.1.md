# HARU v0.1 — release notes

**宣言: パラメータ（重み）は一切使わない。重みゼロ。**
**No learned parameters. Zero weights.**

HARU is the knowledge-structuring stack of Fire Ocean: it
refuses to turn hearsay, conditions, wishes, speculation,
opinion, and metaphor into facts. Version 0.1.0
(`haru-language-v1`) is the first release. It was built new
on 2026-12-14 from design contracts, adversarially audited
the same day, and frozen against a benchmark suite before
release. AI assistants were used as tools in building it;
design, measurements, and final decisions are the author's.
REVERCA is a human research team; AI assistants are not
members.

## The stack (12 layers + gate + seal)

| layer | module | role |
|---|---|---|
| L1 Language | `haru_types`, `haru_language` | claims with exact spans + deterministic evidence ids; asserted/reported/conditional/negated/uncertain/unknown; pronouns never auto-resolved, omitted subjects stay `None`; no observed-fact type exists |
| L2 Structure | `haru_structure` | order-invariant integration; contradictions held ambiguous, never silently merged |
| L3 Context / Reasoning | `haru_context`, `haru_reason`, `haru_backward` | verify: SUPPORTS / CONTRADICTS / INSUFFICIENT_EVIDENCE / UNIDENTIFIED / OUT_OF_MODEL; backward reasoning to prior states |
| L4 Memory | `haru_memory`, `haru_signed` | append-only, corrections supersede with history kept, exact checkpoint round-trip; optional hash-chain + HMAC signed memory |
| L5 Validation gate | `haru_gate` | PASS / FAIL / HOLD / UNVERIFIED / NA strictly separated; recomputes invariants instead of trusting upstream; memory admission only on PASS, no public bypass |
| L6 Provenance | `haru_provenance` | independence counted by source/dependency roots — republication of one source is one root; acceptance needs ≥2 verified roots; near-duplicate downgrade |
| L7 Knowledge | `haru_knowledge`, `haru_graph_adapter` | claim↔triple boundary: only asserted + PASS + S/P/O + non-causal become graph facts; zero causal edges |
| L8 Learning | `haru_learning` | proposal-only; no automatic self-modification — a human lands changes as code |
| L9 Planning | `haru_planning` | plans as recorded state a caller transitions; no executor |
| L10 External | `haru_external` | untrusted text is data, injection-quarantined; no live fetch in the core |
| L11 API | `haru_api` | facade over the stack |
| L12 Operations | `haru_ops` | ops/integrity surface |
| — Independent checker | `haru_independent` | second implementation from the spec, no shared L1/L2 imports (AST-enforced), wired into the gate; catches systematic false PASSes the recomputing gate cannot |
| — Ultra Seal | `ultra_seal` | sealed-evaluation management: hash manifest + evaluation-budget ledger (hash-chained), aggregate-only runner that refuses long text |

Contracts throughout: relation proposals are `PROPOSED` /
`executed=False`; causal connectives produce `cause_refused`;
`confidence` is cue presence, not a probability; same input
→ identical output; PASS means contract-consistent, not true.

## New in the v0.1 line (post-freeze additions)

- **Tiered router** (`haru_router`): HARU decides in
  milliseconds when confident (PASS admit / FAIL block);
  HOLD/UNVERIFIED escalates to a pluggable LLM tier, then to
  a human review queue, with reason codes
  (`opinion_held`, `conditional`, `metaphor_suspect`,
  `hearsay_reported`, `speculation`, `fragment`,
  `pronoun_unresolved`, `other`), escalation budget, and a
  circuit breaker. LLM assertions still cannot enter memory
  without passing the zero-weight gate.
- **Reverse model** (`haru_reverse`): inverts extraction —
  a claim yields candidate supporting/refuting observations;
  a HOLD yields missing-information analysis and deterministic
  search queries. Autonomous web-search escalation re-enters
  results through the gate with `web:<domain>` provenance;
  the held sentence itself is never admitted, and resolution
  needs ≥2 independent domains asserting.
- **Conversation** (`haru_conversation`): zero-weight
  dialogue — teach facts, hear rumors as rumors, answer from
  memory with provenance, correct with history kept, abstain
  with a search plan when unknown, ask clarification instead
  of guessing pronouns.
- **Zero-weight declaration** (`haru_zero_weight`,
  `examples/zero_weight_demo.py`): audited — 24 HARU modules,
  ~18.6k lines, standard library only (+ optional lazy
  `sentry_sdk` for observability), no ML frameworks, no model
  files, **learned parameters: 0**, determinism verified
  (100 runs → 1 unique output hash). Zero weights ≠ zero
  prior: ~6.6k readable string constants are human prior,
  diffable and attributable by line number.
- **Sentry tracing** (`haru_trace`): every agent step is a
  span (`gen_ai.invoke_agent` / `gen_ai.chat` /
  `gen_ai.execute_tool`), before/fixed modes prove the
  independent checker catching a hearsay false PASS, token
  estimates are labelled estimated, span attributes carry
  counts and decisions only, never source text.

## Frozen benchmark (v1, 2026-12-14)

One command: `python examples/haru_benchmark_gate.py`
(manifest + thresholds in `benchmarks/haru-freeze-v1/`).
No sealed-set content is used or tuned against.

| suite | n | TP | FP | FN | TN | precision | recall | fast-path |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| case72 | 72 | 26 | **0** | 10 | 36 | 1.000 | 0.722 | 0.569 |
| domain80 | 80 | 40 | **0** | 0 | 40 | 1.000 | 1.000 | 0.925 |
| prose50 | 50 | 4 | **0** | 5 | 41 | 1.000 | 0.444 | 0.680 |
| metaphor60 | 60 | 30 | **0** | 0 | 30 | 1.000 | 1.000 | 1.000 |
| tiered200 | 200 | 90 | **0** | 10 | 100 | 1.000 | 0.900 | 0.600 |
| combined202 | 202 | 70 | **0** | 15 | 117 | 1.000 | 0.824 | 0.738 |

False passes are 0 on every frozen suite; precision 1.000
throughout. The independent checker halved hearsay false
passes in the tradeoff eval without adding a single false
reject; remaining false rejects are pronoun-subject
abstention by contract, with the router as the exit.

## Honest limits

- Suites are self-made (prose50 is real livedoor prose,
  single-annotator labels). FP 0 / precision 1.000 measures
  contract consistency against the author's categories, not
  real-world extraction accuracy. Independent evaluation
  has not been done.
- Prose recovery is 0.444: precision was bought with
  abstention. On random real prose HARU mostly refuses or
  stores non-facts — the unstructured-extraction wall is
  dented, not crossed.
- Coverage is bounded by a closed cue grammar and semantic-
  type lexicons; metaphors/opinions outside them leak or
  abstain. Gate and checker share spec blind spots.
- The LLM tier in benchmarks is a labelled stub; live
  web-search recall is unverified (fixture-proven gate
  re-entry only). Token figures are estimates.
- Provenance is self-declared (mimicry boundary); signed
  memory is symmetric HMAC with no rollback protection;
  Ultra Seal Lv2 encryption / Lv4 third-party custody are
  unimplemented. Adjacent Fire Ocean systems are not fully
  integrated.

## Verification at release

- HARU test suite: 964 tests passing (`tests/test_haru*.py`).
- Benchmark freeze gate: PASS, FP 0 on all suites
  (hash-drift warning only for `haru_trace.py`).
- Zero-weight audit: learned parameters 0, determinism
  100 runs → 1 hash.

## Try it

```bash
python examples/zero_weight_demo.py
python examples/haru_conversation_demo.py   # --interactive for stdin
python examples/haru_reverse_demo.py
python examples/haru_benchmark_gate.py
```
