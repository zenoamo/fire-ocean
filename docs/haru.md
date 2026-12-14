# HARU

HARU is the knowledge-structuring layer planned on top of Fire
Ocean: keep information with its source, separate observation
from inference, track evidence, detect contradiction, and hold
judgment when evidence is insufficient.

## Honest status (2026-12-14)

HARU is a **new implementation started 2026-12-14**, guided by
the design contracts in a research handover document. That
document described earlier HARU layers (language, structure,
semantics, hypothesis revision, integrity/validate layers) and
evaluation results. **Those layers do not exist in this
repository** — verified by audit on 2026-12-14: no `haru_*`
modules, no `haru-language-v1` identifier, no HARU evaluation
sets or hashes in the local copies or in GitHub code search.
Nothing here is a restoration of past code, and the handover's
evaluation numbers are unverified in this repository.

What exists now is a four-layer stack plus a validation gate
between reasoning and memory admission, and a provenance /
dependency-root model, built 2026-12-14 and adversarially
audited/repaired the same day (see
`docs/haru-completion-report.md`):

- `fire_ocean/haru_types.py` — claim types
  (`AssertedClaim`, `ReportedClaim`, `ConditionalClaim`,
  `NegatedClaim`, `UncertainClaim`, `Unknown`,
  `UnresolvedReference`, `AmbiguousInterpretation`), relation
  proposals, and the result container. Every claim carries an
  exact source span and a deterministic evidence id.
- `fire_ocean/haru_language.py` — structural Japanese analysis
  (`HARU_LANGUAGE_ID = "haru-language-v1"`): clause boundaries,
  shortest は/が subject split, time words, negation (double
  negation held), epistemic modality, conditions with retained
  consequents, hearsay, nominal predicates, held questions and
  wishes, omitted subjects left empty, pronouns left unresolved,
  ambiguous readings (らしい / そうだ) kept ambiguous,
  unparseable fragments kept as `Unknown`.
- `fire_ocean/haru_structure.py`, `haru_context.py`,
  `haru_reason.py`, `haru_gate.py`, `haru_provenance.py`,
  `haru_memory.py` — layers 2-4, gate, provenance (below).
- Tests: `tests/test_haru_*.py` (7 files at baseline 342,
  plus audit-fix regression files). Demos:
  `examples/haru_*_demo.py` (4). No HARU CLI exists;
  `fire_ocean/__init__.py` does not export HARU names
  (import modules directly). `fire_ocean/version.py` does
  not exist; the version lives only in `pyproject.toml`
  (`0.1.0`). HARU modules are stdlib-only, but importing
  through the `fire_ocean` package pulls numpy via
  `__init__.py`.

## Contracts

- Relation proposals (`temporally_after`, `under_condition`,
  `reports`, `cause_refused`) always have status `PROPOSED`
  and `executed=False`. だから / ので produce `cause_refused`:
  the connective is recorded, causation is not claimed.
- `discovered_rules` is always empty, `hypothesis_accepted`
  and `causal_claim` are always `False`.
- The language layer never produces an observed fact; there is
  no such type. Asserted in the source is not the same as true.
- `confidence` means cue substrings are present in the source.
  It is not a probability, and no `epistemic_probability` is set.
- Deterministic: same input, identical output, claims in
  source order, spans are exact substrings.

## Layer stack

### Layer 1 — Language (`haru_types.py`, `haru_language.py`)

Source analysis, claim extraction, evidence ids, as above.
Contracts: proposals `PROPOSED`/`executed=False`,
`discovered_rules=[]`, `hypothesis_accepted=False`,
`causal_claim=False`, no observed-fact type, confidence is
cue presence, not probability.

### Layer 2 — Structure (`haru_structure.py`)

`organize(result) -> HaruStructure`: claims grouped by kind;
explicit entities (asserted/negated subjects/objects) with
spans and evidence ids; reference candidates from earlier
explicit entities, **never auto-resolved** (one candidate is
not a resolution); relation proposals carried through;
ambiguity registry (ambiguous interpretations, unresolved
references, unknowns); duplicate groups by normalized
(subject, content, object, polarity, kind) with all
 evidence ids retained; object must match for verbal
 predicates (None matches only None, never a wildcard),
 and held claims never duplicate asserted ones
and `independent_count=1` — duplicates are not independent
evidence. Predicate-core normalization strips
negation/modality/inflection suffixes (`開いた` /
`開かなかった` share core `開`; `開けた` cores to `開け`,
so transitive/intransitive stay separate; nominal
predicates key on the object). It is a surface heuristic
and can still over-merge same-stem unrelated words.

### Layer 3 — Context / Reasoning (`haru_context.py`, `haru_reason.py`)

`integrate(texts) -> HaruContext`: layer 1+2 per text,
entities merged by **exact name only**, every claim kept
with evidence. Entity set, claim multiset, contradiction
set, and `to_dict` are invariant under input order (tested
over all permutations).

Contradictions: asserted vs negated, same subject+content,
not separated by explicit time words (pairwise; a timeless
claim is never separated). Different explicit times mean no
contradiction. Reported/conditional/uncertain claims never
contradict asserted claims directly. Contradictions are
`AMBIGUOUS_HELD`, never resolved by the layer.

`verify(hypothesis, observations) -> HypothesisVerdict`:
SUPPORTS / CONTRADICTS / INSUFFICIENT_EVIDENCE /
UNIDENTIFIED / OUT_OF_MODEL, with evidence ids, inference
path, assumptions, counterevidence. Negation is never
flipped; hearsay/conditional/speculation is never upgraded
to direct observation; temporal order and co-occurrence are
never causal (causal hypotheses are OUT_OF_MODEL,
`causal_claim` always `False`); no cause candidates are
invented. Acceptance rule: `accepted=True` only for
SUPPORTS with no counterevidence, no unverified support,
and supporting claims spanning at least two verified
*dependency roots* (below). Distinct texts alone are not
independence. Multi-claim hypotheses are OUT_OF_MODEL
(never silently evaluated on the first claim); support/
counterevidence counts only from observations whose time
words match the hypothesis (both timeless or identical),
time-mismatched evidence is held and reported, and
unknown observations stay in the verdict trace.

### Validation gate (`haru_gate.py`)

The gate sits **between layer 3 (context/reasoning) and
layer 4 / relation-graph admission**. Nothing enters memory
without passing the gate, and no hypothesis acceptance is
trusted without it. The gate does not trust upstream layers:
it recomputes or re-derives every invariant it can inspect.

Entry points: `validate_language_result(text, result)`,
`validate_structure(structure, language_result=None)`,
`validate_context(context, texts=None)`,
`validate_verification(verdict, observations=None)`,
`validate_memory(memory)`, and
`admit_to_memory(memory, text)` (analyze -> organize -> gate;
memory is modified only on overall PASS).

Decision semantics, strictly separated per check and overall
(FAIL > HOLD > UNVERIFIED > PASS):

- `PASS` — the check ran and the invariant holds.
- `FAIL` — the check ran and the invariant is violated.
- `HOLD` — invariants hold, but held material (unknown,
  ambiguous, unresolved reference, or a contradiction inside
  one observation) blocks admission as settled evidence.
- `UNVERIFIED` — the check could not be run from the object
  given (e.g. accepted verdict without observations, context
  without source texts). Never counted as success.
- `NA` — the check does not apply. Excluded from applicable
  counts; `GateReport.counts` reports every status explicitly.

Checks: span integrity (exact substrings, in range);
evidence determinism (ids recomputed from source+span);
contract invariants (`PROPOSED`/`executed=False`,
`discovered_rules=[]`, `hypothesis_accepted=False` at the
language layer, `causal_claim=False` everywhere, no
observed-fact type, no `epistemic_probability`); no-upgrade
(hearsay/conditional/speculation/question/wish/double-negation
cues must not appear on asserted/negated claims; negation cue
must not appear on asserted-positive claims); reference
discipline (never resolved, candidates retained);
independence accounting (duplicate groups recompute with
`independent_count=1`; acceptance requires >=2 verified
dependency roots of asserted support and no counterevidence;
same-source, derived, and duplicate-only acceptance fails;
unspecified provenance makes independence UNVERIFIED); causal
discipline (causal hypotheses are OUT_OF_MODEL, never
accepted); contradiction honesty (recomputed contradictions
must have held records; silently missing or resolved records
fail); order invariance spot-check (all permutations up to 4
texts, deterministic sample above, count reported);
unknowns/ambiguity preservation between language and
structure layers (explicit `dropped_texts` recording is the
only acceptable alternative).

Adversarial tests (`tests/test_haru_gate.py`) tamper each
invariant — forged spans/evidence ids, `causal_claim=True`,
executed proposals, hearsay-as-asserted, negation-as-positive,
resolved pronouns, inflated duplicate counts, dropped
unknowns, missing contradiction records, duplicate-only
acceptance — and require FAIL with memory unchanged.

Gate limits: it checks invariants, not truth. PASS means
internally consistent with HARU contracts under the closed
cue grammar, not that a claim is true. No relation graph
writer exists yet; the gate report is the admission
prerequisite for one.

### Provenance / dependency roots (`haru_provenance.py`)

Evidence independence is counted by dependency roots, not
by record count:

```text
Source X -> Evidence A (record 1)
         -> Evidence B (record 2)   two descriptions, but
                                    NOT independent sources
Source Y -> Evidence C              independent observation
```

Each observation may declare provenance: `source_id` (who/
what produced it), `derived_from` (evidence ids it derives
from — republication, summary, quote), and an origin note.
Plain-string observations mean unspecified provenance.

Root rules (`dependency_roots`):

- Records sharing a `source_id` are dependent: one root
  `source:<id>`.
- A record with `derived_from` inherits its parents' roots,
  transitively; its own source adds no root. Y republishing
  X is still one root.
- Unspecified source = independence **UNVERIFIED**, never
  assumed independent. It counts zero toward acceptance,
  and a verdict accepted on such support cannot PASS the
  gate (UNVERIFIED; inflating the count is FAIL).
- Derivation from an external (absent) parent collapses
  siblings to one root, but that root is unverified.
- Derivation cycles collapse to one unverified root.

`verify` accepts plain strings or `Observation(text,
Provenance(...))`; `independent_support_count` is the number
of verified roots, with `support_roots` and
`unverified_support_ids` on the verdict. The gate recomputes
roots from the supplied observations: X+X acceptance FAILs,
X+derived FAILs, X+Y PASSes, unspecified is UNVERIFIED.

Limit: `source_id` is self-declared. The model computes what
follows if declarations are honest; it cannot verify that a
declared source really is independent, or that two declared
sources are not secretly colluding — the mimicry boundary
already found in Fire Ocean's source-independence work.
Declared signals move the boundary; they do not remove it.

### Layer 4 — Memory (`haru_memory.py`)

Append-only `HaruMemory`, and **no public path bypasses
the gate**: `add(text, source_id=..., derived_from=...)`
and `add_correction(...)` run analyze -> organize -> gate
internally and raise `GateRefusal` (carrying the
`GateReport`, memory unchanged) on FAIL / HOLD /
UNVERIFIED. The raw append is private (`_append`), reached
only after a gate PASS; `restore` gate-checks every
checkpoint record before appending, so held or tampered
material cannot be smuggled in through a checkpoint.
`admit_to_memory` remains as a thin wrapper returning the
report instead of raising.

Records store source text, claims, whole-text evidence id,
deterministic sequence number, and provenance. Identical
text from the same source (or unspecified) is a duplicate
and never counts as independent evidence; identical text
from a different declared source is a separate record, with
independence decided by dependency roots. Corrections
supersede; history is never overwritten. `query(subject)`
returns claims with provenance and dependency roots;
`stats()` includes source/root counts for all records
plus `live_*` counts over the current view; `contradictions()`
runs over the current view (non-duplicate, non-superseded).
Incremental: `add` analyzes only the new text
(`stats()["texts_processed"]` counts stored-record
analyses, one per admitted/restored record; reads do not
reprocess). Claimless text (empty/whitespace/punctuation
only) is gate-HELD and never enters memory. `checkpoint()` / `restore()` round-trip exactly
through JSON, provenance and dependency edges included.

#### Identity: `record_id` vs `evidence_id`

Two identities, two responsibilities:

- `evidence_id` — *what* the evidence is. Content-derived
  (whole text / span), so identical text recorded by source
  X and source Y correctly shares one evidence id.
- `record_id` — *which stored record* it is, one source
  instance: `<evidence_id>#<sequence>`. Anything pointing at
  a specific stored record uses `record_id`: `supersedes`
  and `duplicate_of` are record ids, and `add_correction`
  takes a record id. Correcting X's record therefore never
  supersedes Y's independent record of the same text (this
  was a real bug, found adversarially 2026-12-14, now a
  regression test). A bare `evidence_id` correction target
  is accepted only when exactly one record carries it;
  ambiguous targets are refused, never guessed.
- `derived_from` is record-id based in memory (which
  source instance it derives from). A bare evidence id is
  normalized only when exactly one earlier record carries
  it; ambiguous/future/absent references become a single
  unverified placeholder root and never expand to every
  matching record or gain roots retroactively. (Earlier
  expansion behavior inflated independence and was removed
  in the 2026-12-14 audit.)

`restore` validates referential integrity for the whole
checkpoint before appending anything (atomic): sequences
are 0..n-1, evidence ids recompute from source text,
record ids recompute from evidence id + sequence, duplicate
record ids are rejected, and every `supersedes` /
`duplicate_of` target must be an earlier record —
nonexistent, future, self, and cyclic references are
refused. Old checkpoints (no `record_id`, bare evidence-id
references) restore only when each reference is
unambiguous among earlier records, and are upgraded to
record-id form on the next `checkpoint()`. The 322-test
baseline before this change is recorded in
`docs/haru-baseline-322.md`.

## Known limits (all layers)

- Closed cue grammar; no Japanese understanding, no
  free-syntax generalization claim.
- Exact-name entity merging only. No synonym, paraphrase,
  or semantic merging; different words are different keys,
  and predicate-core normalization can over-merge.
- Pronouns are never resolved, by design; discourse
  resolution is not implemented.
- No independent annotation evaluation has been done.
  Tests use invented sentences and check contracts and
  rules, not accuracy on natural text. The sealed held-out
  extraction set was run once against HARU (aggregate
  results only, case texts stay sealed); fixes motivated
  by its failure categories are developed on invented
  non-sealed examples, never tuned to sealed cases.
- Memory is in-process only; checkpoint JSON is the
  persistence format. No indexing beyond linear scans.
- The validation gate checks invariants, not truth.
  UNVERIFIED means not checked, never success.
- Provenance is self-declared: source independence cannot
  be verified from declarations alone (mimicry boundary).
  Unspecified provenance is unverified, never assumed
  independent.
- Unmarked copula metaphor (`彼は嵐だ。`) is asserted
  literally: cue grammar has no safe surface rule for it,
  and no metaphor dictionary is used. Marker-bearing
  similes (`まるで…のように`, `〜のように`, `〜みたいに`)
  are held uncertain (`reason="figurative"`).
- A conditional discovery scene (`扉を開けたら、猫がいた。`)
  stays conditional: cue grammar cannot separate the
  discovery reading from the hypothetical one safely, so
  the consequent is not recovered as a scene fact.
- に-phrase roles are not extracted as objects
  (`彼は東京へ行く電車に乗った。` keeps the whole predicate
  phrase); に marks location, direction, time, and target,
  and guessing the role would manufacture structure.
- Time as a subject modifier is kept in the subject string
  (`昨日の扉`, `今朝の会議`) with the time word also marked
  in `time_words`; leading time-only clauses
  (`昨日、扉は開いた。`) merge into the following claim's
  span and `time_words` instead of leaving an unknown
  fragment. Single-character time words inside names
  (`朝日`, `夜空`, `朝顔`) are never stripped.

## Failure-category fixes (2026-12-14, non-sealed data)

Motivated by aggregate failure categories from the sealed
held-out evaluation; every fix is developed and tested on
invented examples (`tests/test_haru_failure_categories.py`),
with no sealed material read or tuned to.

Fixed:

- Simile markers held figurative (above); purpose `ように`
  (`泳げるように練習した`) is not figurative.
- Wish scope: `たい` before adversative/causal connectors
  (`本を読みたいが、時間がない。` — the `みたい` substring
  is 読み+たい), wish idioms (`晴れるといいな`,
  `晴れたらいいな`), and clause-final `願う` forms are held
  as wishes; adversative `が`/`けど`/`のに` without a comma
  split clauses when a は-topic follows, so a wish in one
  clause neither holds nor asserts the other.
- Relative-clause head nouns: `太郎は昨日買った本を読んだ`
  keys object `本`; `生徒が書いた作文は面白かった` keys
  subject `作文`. Bare adjective/verb modifiers
  (`新しい本`, `読んだ本`) are kept whole to avoid merging
  distinct objects on a guess.
- Leading time-only clauses merge into the following claim
  (above); the gate no longer HOLDs them as unknowns.
- Quotation with an intervening speaker
  (`「扉は開いた」と先生は言った。`) is reported, with the
  speaker as subject. Fiction/dream framing
  (`物語では、竜は空を飛んだ。`, `夢の中で…`) holds the
  framed claim uncertain (`reason="fiction_context"`),
  frame retained as cue; it never supports a real-world
  hypothesis.
- Predicate+`と` conditionals (`雨が降ると、家にいる。`,
  `扉を開けると猫がいた。`) are held conditional;
  quotative `と` (speech/thought verbs, `によると`) is not.
- Causal markers inside one clause (`彼は病気のため休んだ`,
  `風が強かったから窓を閉めた`) and fragment causal
  prefixes (`雨のため、試合は中止になった。`) record a
  `cause_refused` proposal instead of absorbing the cause
  into the predicate/object phrase. Origin `から`
  (`東京から来た`) and `ため息` are not causal markers.
  Causation is still never claimed.

Documented as limitations (no safe general rule): unmarked
copula metaphor, conditional discovery scenes, に-phrase
object roles, and time-modifier subjects (all above).

## Next steps (planned, not implemented)

1. Independent evaluation: external annotators, agreement,
   disagreement analysis; evaluator blind spots reported as
   UNVERIFIED, never as success.
2. Situation semantics and paraphrase handling with
   false-merge (false-merge) prevention as the primary metric.


## Completion audit (2026-12-14)

An autonomous audit/repair mission re-checked every layer
adversarially. Reproduced P0s fixed: object missing from
the matching key (false acceptance), missing hearsay/
speculation cues (って/みたいだ/ようだ/っぽい/かも/
とのことだ/と言われている/恐れがある upgraded to
asserted), gate not recomputing (omission/kind-rename/span
trimming passed), verification gate not recomputing
counterevidence, and `derived_from` expansion inflating
dependency roots. P1s fixed include negation scope,
lexical-ない polarity flips, multi-claim hypothesis partial
acceptance, verify ignoring time, reported polarity,
subject time-word stripping destroying names （朝日→日）,
causal-marker gaps/false positives, provenance/checkpoint
type confusion, cycle-memo order dependence, correction
branching/duplicate-correction evidence loss, and mutable
provenance. Full findings, fixes, test counts, measured
performance, and the release-readiness judgment are in
`docs/haru-completion-report.md`. Tests remain same-author
invented sentences: contract/rule evidence, not natural-
text accuracy. No independent annotation; sealed held-out
not run.
