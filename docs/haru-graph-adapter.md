# HARU graph adapter: Claim <-> Triple

Status: new local implementation (2026-12-14), in
`fire_ocean/haru_graph_adapter.py` with tests in
`tests/test_haru_graph_adapter.py`. It modifies neither
`fire_ocean/graph.py` nor any existing `haru_*` module; it is
an adapter layer on top of both.

## Targeted real APIs

- `fire_ocean.graph.Triple(subject, relation, obj,
  inferred=False, confidence=1.0)` and
  `RelationGraph.add / add_triple / __contains__ / __len__ /
  entities / relations / outgoing / objects / backward_paths`.
  The native triple has **no attribute slot**: no modality,
  polarity, evidence id, record id, source, or span.
- `fire_ocean.haru_types.Claim` subclasses (`AssertedClaim`,
  `ReportedClaim`, `ConditionalClaim`, `NegatedClaim`,
  `UncertainClaim`, `Unknown`) with `kind / modality /
  polarity / subject / predicate / object / span /
  evidence_id / cues / time_words / confidence`, plus
  `RelationProposal` (`temporally_after / under_condition /
  reports / cause_refused`, always `PROPOSED`,
  `executed=False`).
- `fire_ocean.haru_gate.gate_observation(text, ...)` ->
  `GateReport.decision` in `PASS / FAIL / HOLD / UNVERIFIED`.
- `fire_ocean.haru_provenance.Provenance(source_id,
  derived_from, origin_note)`.
- `fire_ocean.haru_memory.MemoryRecord` (duck-typed:
  `source_text / claims / record_id / evidence_id /
  provenance / duplicate_of`).

## Decision: annotated non-facts, not exclusion

Every input claim is classified into exactly one of:

| status | meaning |
| --- | --- |
| `fact` | admitted; convertible to a native `Triple` and added to the graph |
| `annotated_non_fact` | retained adapter-side with kind/modality/polarity/reason/provenance; never an edge |
| `duplicate_excluded` | repeat claim `evidence_id`; retained with its own record id/source; not re-admitted |

Accounting invariant: `len(facts) + len(annotated) +
len(duplicates)` equals the number of input claims. Nothing
is silently dropped, and nothing non-asserted is upgraded.
Relation proposals and held items (unknown / ambiguous /
unresolved-reference evidence ids) are reported separately
in `AdaptationResult` and never become edges.

A claim becomes a `fact` only when **all** hold:

1. `kind == "asserted"`, `modality == "asserted"`,
   `polarity == +1`;
2. the observation it came from passed the validation gate
   (decision exactly `PASS`);
3. subject/predicate/object are all present (the adapter
   never invents a missing field);
4. the predicate is not a causal relation name
   (`CAUSAL_RELATIONS`);
5. the native `Triple` constructor accepts the fields
   (length / control-character rules).

"Graph fact" means *admitted asserted claim*. It is not a
truth claim and not an observed fact: gate PASS checks
contract consistency under the closed cue grammar, not
truth (see `haru_gate`).

### Per-kind handling

- **reported (hearsay)** -> annotated,
  `reported_hearsay_not_asserted`. In-text attribution
  (`source_hint`, e.g. the substring before によると) and
  record provenance (`source_id`) are preserved as separate
  fields; they are different things.
- **conditional** -> annotated, `conditional_not_asserted`,
  with `condition` / `consequent` preserved. This holds even
  when the observation is gate-PASS: PASS does not make a
  conditional asserted.
- **uncertain** (speculation / wish / question / double
  negation) -> annotated, `uncertain_held_not_asserted`,
  with the claim's `reason` preserved as `claim_reason`
  (e.g. `wish`, `modality`).
- **negated** -> annotated, explicitly:
  `negated_polarity_-1_never_flipped_to_positive`, polarity
  -1 preserved. The native graph has no polarity, so a
  negated claim is never encoded as a positive triple and
  never rewritten with an invented "not-…" relation.
- **unknown / held** -> annotated,
  `unknown_held_not_asserted`.
- **asserted but gate not PASS** (e.g. an asserted claim in
  a HOLD observation alongside hearsay/ambiguous material)
  -> annotated, `asserted_but_gate_<decision>_not_pass`.
  Asserted claims do not ride along with a held observation.
- **asserted, PASS, incomplete split** (no object, etc.) ->
  annotated, `incomplete_triple_missing_<fields>`.
- **native rejection** (control/bidi characters, overlong
  fields) -> annotated, `native_triple_rejected: ...`;
  never raised away or dropped.

### No causal edges

- `cause_refused` relation proposals are retained as
  `AnnotatedProposal` with `executed=False`,
  `causal_claim=False`, reason
  `cause_refused_proposal_retained_never_a_causal_edge`.
  Other proposals are likewise never executed by this
  adapter.
- A claim whose predicate is itself a causal relation name
  (`causes`, `caused_by`, `cause_refused`, 原因, …) is
  annotated `causal_relation_refused_never_an_edge`, even
  if asserted and gate-PASS.
- There is no code path from an annotated non-fact,
  duplicate, or proposal to `RelationGraph.add`.

### Duplicate evidence

Dedup is by claim `evidence_id`: the first occurrence is
classified normally; later occurrences (within a batch, or
across ingests on one `HaruGraphAdapter`) become
`duplicate_excluded` records carrying their own `record_id`
/ `source_id`, and do not append a second native
observation. This is graph-admission bookkeeping, not an
independence judgment: identical text from a second declared
source shares the claim evidence id and is deduplicated
here with its provenance visible in the duplicates list;
independence accounting stays with `haru_provenance`.
Conversely, the same subject/predicate/object asserted by
*different* evidence yields multiple annotated facts (each
with its own provenance) over one native graph edge;
`claim_dicts_for(triple)` returns all of them.

## Lossy boundary

`AnnotatedTriple.to_native_triple()` returns a native
`Triple` for facts and `None` otherwise. The native triple
carries only subject/relation/obj (plus graph-side
`inferred=False` and the graph-default confidence 1.0).
Modality, polarity, evidence/record ids, source, span, cues,
time words and gate decision exist **only** adapter-side.
HARU `Claim.confidence` is cue presence, not a probability,
so it is kept as `cue_confidence` and deliberately not
copied into `Triple.confidence`.

Reverse direction:

- `AnnotatedTriple.to_claim_dict()` /
  `HaruGraphAdapter.claim_dict_for(triple)` /
  `native_triple_to_claim_dict(triple, annotated)` preserve
  subject/predicate/object, evidence id, record id,
  provenance, modality, polarity, span and gate decision.
  Round-tripping an asserted fact preserves
  subject/predicate/object/`evidence_id` (tested).
- `native_triple_to_claim_dict(triple)` on a bare native
  triple returns `evidence_id=None`, `modality=None`,
  `kind=None`, empty provenance and
  `provenance_status="unavailable_lossy_native"`.
  Provenance is never invented, and a bare triple is not
  re-labelled as asserted HARU content.

## Entry points and gate trust

- `adapt_observation(text, provenance=None, record_id=None)`
  — recomputes `analyze` + `gate_observation` inside the
  adapter; a caller cannot forge a PASS through this path.
- `adapt_memory_record(record)` — re-analyzes and re-gates
  the record's source text instead of trusting admission;
  carries the record's `record_id`, whole-text
  `evidence_id` and provenance. A record flagged
  `duplicate_of` yields no facts (annotated
  `duplicate_memory_record_not_independent_evidence`).
- `adapt_claim` / `adapt_claims` — claim-level batches with
  an explicit `gate_decision` string. That decision is
  caller-asserted and only as trustworthy as the caller;
  prefer the observation/record entry points.
- `HaruGraphAdapter(graph=None)` — stateful: owns a
  `RelationGraph`, accumulates facts / annotated /
  duplicates / proposals, deduplicates evidence ids across
  `ingest_observation` / `ingest_record` / `ingest_claims`,
  and answers reverse lookups.

## Limits

- Whether a memory record has been *superseded* by a later
  correction is not visible from the record alone; feed
  live records to `adapt_memory_record` / `ingest_record`.
- `record_id` is preserved when supplied (or taken from a
  memory record) and left `None` otherwise; the adapter
  never invents record identity or sequence numbers.
- Facts require a complete subject/predicate/object split
  from the language layer. Asserted claims without one
  (e.g. 雨が降った。) stay annotated; improving the split is
  language-layer work, not something to paper over here by
  inventing fields.
- Dedup by claim `evidence_id` is first-occurrence-wins
  within one adapter instance. Two adapters (or a bare
  `adapt_claims` call without a shared `seen_evidence_ids`
  registry) do not dedup against each other.
- Gate PASS is contract consistency, not truth; a graph
  fact here is an admitted asserted claim with provenance,
  and downstream consumers must not read it as verified
  reality or as a causal claim (`causal_claim` is `False`
  on every adapter output).
