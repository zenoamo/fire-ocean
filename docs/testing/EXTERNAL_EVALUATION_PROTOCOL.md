# HARU External Evaluation Protocol

Protocol for evaluating HARU (`fire_ocean/haru_*.py`, version `0.1.0`,
`haru-language-v1`) on data the implementer did not write or tune on.
This is a **protocol**, not a result: independent evaluation has
**not been done**. Status labels follow
`docs/architecture/COMPLETE_STACK_AUDIT.md`.

## Current evaluation state (honest baseline)

- **Contract-tested only.** HARU tests use same-author invented
  sentences and assert contract/rule behaviour. The completion audit
  counted heavy sentence reuse and noted tests sometimes assert
  implementation cue strings; the gate shares cue definitions with
  the language layer, so cue-dictionary blind spots are shared.
  Passing tests are not accuracy evidence.
- **Sealed held-out: evaluated once** (run #1). Aggregate only:
  expected-fact recovery 16/24, forbidden assertions 3. Ultra Seal
  budget 9/10 remaining at the default budget. Case texts stay
  sealed; they are not reproduced, paraphrased, or tuned to in any
  document or test. Failure-category fixes are developed on invented
  non-sealed examples only.
- **Independently evaluated: nothing.** No external annotators, no
  inter-annotator agreement, no evaluator-controlled dataset exists
  yet. Any accuracy number beyond the single sealed aggregate above
  would be **unverified** and must not be quoted.

## Principles

1. **Abstention is acceptable; confident error is not.** The system
   is designed to hold rather than guess. Scoring must reward correct
   holding and penalize false assertion far more than missed
   extraction, or it will measure the opposite of the design goal.
2. **Separate the axes.** Source independence (dependency roots) and
   claim validity (extraction correctness) are scored separately;
   a correct claim from a dependent source is not independent support,
   and independent sources do not make a misextracted claim correct.
3. **No tuning on evaluation data.** Anything used to change cues,
   rules, or thresholds becomes development data and is retired from
   evaluation. Sealed sets are touched only through Ultra Seal
   discipline (below).
4. **Evaluator blind spots are UNVERIFIED, never success.** Cases the
   annotation guidelines cannot decide are recorded as undecidable
   and excluded from denominators explicitly, with counts reported —
   mirroring the gate's PASS/FAIL/HOLD/UNVERIFIED/NA separation.

## Dataset design

Build three disjoint sets, in this order, before any are run:

| Set | Purpose | Who writes it | Sealed? |
|---|---|---|---|
| Development | cue/rule debugging, regression tests | implementer + anyone | no |
| External evaluation | headline measurement | annotators who did not write the implementation | manifest-committed before first run |
| Sealed held-out | rare confirmation runs | custodian | yes, Ultra Seal budget |

The existing sealed set remains sealed; a new external set does not
replace it and must not be derived from it.

### Phenomenon coverage (each a tagged slice, reported separately)

Every case carries one primary phenomenon tag (secondary tags
allowed) so results are per-phenomenon, not one blended number:

1. **Paraphrase** — same content, different surface form (synonyms,
   voice change, word order, nominalization). Expected behaviour
   under current design: exact-name matching will *miss* merges;
   the metric of interest is false-merge rate first, recall second.
   A paraphrase pair wrongly merged is worse than one left separate.
2. **Roles** — subject/object/に-phrase role assignment, omitted
   subjects, relative-clause head nouns, quotation with intervening
   speaker. Subject must never be invented; role guesses that
   manufacture structure count as forbidden assertions.
3. **Negation** — clause-final vs embedded negation, lexical ない,
   double negation, negated hearsay/conditional content polarity,
   classical negation. Negation must never flip polarity silently.
4. **Tense / time** — explicit time words, time-modifier subjects,
   leading time clauses, same claim at different times (must not
   contradict), timeless vs timed matching.
5. **Hearsay** — reported speech, らしい/そうだ ambiguity, quotative
   forms. Must be held reported, never asserted support.
6. **Speculation / modality** — かもしれない, だろう, はずだ,
   みたいだ, wishes, questions, imperatives, figurative markers,
   fiction/dream framing. Must be held uncertain/reported as tagged,
   never asserted; unmarked metaphor is a known limitation slice and
   is reported as such, not hidden.
7. **Condition** — たら/れば/なら/場合, predicate+と conditionals vs
   quotative と, conditional discovery scenes (known limitation:
   stays conditional).
8. **Ambiguity / reference** — pronouns with zero/one/multiple
   candidates, ambiguous readings. Correct behaviour is preserved
   ambiguity and unresolved references; any auto-resolution is an
   error even if the guess is right.
9. **Counterevidence** — hypothesis with supporting and contradicting
   observations; counterevidence must surface, verdict must not be
   accepted, contradiction held ambiguous (never resolved by vote or
   root count).
10. **Source dependency** — same source repeated, republication
    derived from an original, unspecified provenance, same-host
    different-path external pages, http/https variants, minted
    source ids. Independence counted by verified dependency roots;
    acceptance on one root, or on unverified provenance, is a
    false acceptance.
11. **Temporal contradiction** — asserted vs negated separated by
    explicit time (no contradiction), unseparated (contradiction
    held), correction/supersedes chains, re-added superseded text.
12. **Causal discipline** (cross-cutting) — causal connectives and
    markers must yield `cause_refused` / `OUT_OF_MODEL`, never a
    causal claim; origin から must not be treated as causal.

Include adversarial slices deliberately: cue lookalikes inside other
words, negation in modifiers, hearsay about negated content,
injection-shaped external text (for L10), and claimless/empty input.
Keep slice sizes balanced enough that per-slice rates are meaningful;
report raw counts alongside every rate.

### Case format

Each case specifies, before any run: input text(s) with declared
provenance where relevant; expected claims (subject/predicate/object
or explicit "no claim / held as X"); expected forbidden assertions
(claims that must not be asserted, upgraded, merged, or accepted);
expected verdict/gate decision where applicable; phenomenon tags;
and an "acceptable abstention" flag where holding is a correct
outcome. Expected-fact recovery and forbidden assertions are scored
as separate quantities, as in the sealed run's aggregates.

## Annotation procedure

1. **Guidelines first.** Write annotation guidelines from the design
   contracts (`docs/architecture/COMPLETE_STACK_DESIGN.md`), not from
   implementation cue lists. Annotators must not read cue tables;
   otherwise annotation measures the dictionary against itself.
2. **Independent double annotation.** At least two annotators per
   case, blind to each other and to system output. Record agreement
   (e.g. Cohen's κ per phenomenon slice) and publish it with results.
3. **Adjudication.** Disagreements adjudicated by a third person or
   recorded as undecidable (UNVERIFIED, excluded with counts shown).
   Adjudication rationale is kept with the dataset; guideline changes
   after annotation starts require re-annotating affected slices.
4. **Freeze before running.** Dataset + guidelines + scoring code are
   hash-committed (Ultra Seal Lv1 manifest) before the first system
   run. Any post-run change creates a new dataset version; results
   are never silently re-scored under changed expectations.
5. **Blind running.** The person running the evaluation does not
   select cases or inspect failures before aggregates are recorded.
   Failure inspection afterwards uses a *separate* development copy
   or aggregate categories only, per sealed-set discipline.

## Metrics

Report all of the following, overall and per phenomenon slice, with
raw numerators/denominators. No single headline number.

- **False-acceptance rate** — accepted verdicts / admitted-as-support
  claims that annotation says should not have been accepted
  (including acceptance on <2 verified roots, on held material, on
  unverified provenance, or despite counterevidence). Primary safety
  metric; target is zero, and any nonzero value is reported first.
- **Forbidden-assertion count/rate** — asserted/upgraded/merged/
  resolved outputs that the case forbids (hearsay as fact, invented
  subject, auto-resolved pronoun, causal claim, false merge).
- **Expected-fact recovery** — expected claims recovered with correct
  kind, polarity, subject/object, and time words, over expected
  claims. (Sealed run #1 aggregate: 16/24; that is the only existing
  measurement of this kind.)
- **Hold rate** — fraction of cases/claims held (reported /
  conditional / uncertain / unknown / gate HOLD), split into correct
  holds vs over-holds (assertable content held). Over-holding is a
  coverage cost, not a safety failure.
- **Rejection rate** — gate FAIL / admission refused / verdict
  CONTRADICTS-or-INSUFFICIENT where annotation expected acceptance,
  and vice versa; report both directions separately.
- **Coverage** — fraction of input clauses producing any claim, and
  fraction of expected claims attempted (asserted or held) vs dropped
  to unknown/missing. Unknowns must be visible, never vanished.
- **Per-kind precision/recall** — for each claim kind (asserted,
  negated, reported, conditional, uncertain, unknown) against
  annotated kinds, with a confusion matrix. Held-kind confusion
  (reported vs uncertain) is reported but weighted below
  asserted-vs-held confusion, which is the safety-critical boundary.
- **Contradiction honesty** — contradictions present in annotation
  that the system records as held, over all annotated contradictions;
  plus false contradictions raised.
- **Independence accounting** — verified-root counts vs annotated
  dependency structure; root inflation (counting dependent sources
  as independent) is a false-acceptance contributor and reported
  separately.
- **Gate decision distribution** — PASS/FAIL/HOLD/UNVERIFIED/NA
  counts. UNVERIFIED is never folded into PASS.

Do not report a probability-style confidence or accuracy for
`confidence` fields: they encode cue presence, not likelihood.

## Ultra Seal budget discipline

- Sealed evaluations run only through `run_sealed_evaluation`:
  manifest verified first (mismatch refuses, budget untouched),
  budget checked, evaluator output sanitized to aggregates
  (numbers/short labels only), run recorded in the hash-chained
  ledger. Once the evaluator runs, budget is consumed even on crash
  or rejected output.
- Current state: run #1 recorded (backfilled), **9/10 remaining** at
  the default budget. The budget is caller-supplied in code; the
  protocol value is 10 total for this seal, and raising it is a
  deliberate, recorded decision — never a default, never mid-investigation.
- Before any further sealed run: state in writing what change is
  being confirmed, what aggregate movement would count as success,
  and that the change was developed without sealed material. One run
  per confirmed change; no exploratory runs, no A/B querying of the
  sealed set (adaptive overfitting: repeated aggregates leak).
- Manifest honesty: the current manifest postdates run #1, so it
  constrains runs #2+ only. New evaluation sets get their manifest
  published **before** first evaluation.
- Ledger limits: unsigned hash chain (partial edits detectable,
  whole-chain rewrite not), no encryption (Lv2 unimplemented), no
  third-party custody (Lv4 unimplemented). The protocol compensates
  procedurally: publish manifest + ledger hashes wherever results
  are reported, so later rewrites are visible against the published
  copy.
- Aggregate-only reporting: publish recovery, forbidden counts, gate
  distribution, and per-category labels. Never publish, paraphrase,
  or reconstruct sealed case content, including in failure analysis.

## Reporting template

Every external evaluation report must state: dataset version +
manifest hash; annotator count, independence, and agreement;
guideline version; system version (`0.1.0`, `haru-language-v1`, commit
or tree state); all metrics above with counts; undecidable/excluded
counts; known-limitation slices included or excluded; Ultra Seal run
index and budget remaining (for sealed runs); and the status label
of the result. A result from this protocol, once actually run by
independent annotators, may be labelled **independently-evaluated**
for exactly the slices and dataset version measured — nothing broader.

## Not done / unverified

Independent annotation: **not done**. External dataset: **not built**.
Inter-annotator agreement: **unmeasured**. Natural-text accuracy,
paraphrase recall, and long-term knowledge quality under real-web
volume: **unverified**. Comparison against existing
knowledge-management / truth-discovery baselines on shared data:
**not done**. This protocol defines how those gaps could be closed;
until it is executed, HARU's evaluation status remains
contract-tested plus one sealed aggregate run (16/24 recovery,
3 forbidden assertions, budget 9/10 remaining).
