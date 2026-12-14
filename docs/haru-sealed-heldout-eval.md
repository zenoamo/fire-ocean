# HARU sealed held-out evaluation (aggregate only)

Date: 2026-12-14 JST. Evaluator run: single run, HARU as merged to
main (local copy `fire-ocean-haru-dev`). Case texts and expected
facts are sealed and intentionally absent from this report; cases are
referenced by index only.

## Method

- Sealed set: 12 cases. Schema per case: one passage, an `Expected`
  rubric line, and a `Forbidden` rubric line (prose rubric, human
  judged; no hypothesis field, so `verify()` was not applicable).
- Pipeline per case: `analyze()` -> `organize()` ->
  `validate_language_result()` + `validate_structure()`.
- Scoring: strict structured recovery (expected fact present as a
  claim of the appropriate kind with subject/predicate/object
  recoverable; content merely merged into another claim's object or
  modifier phrase counts as not recovered). Forbidden assertion =
  a rubric-forbidden content asserted as fact. Abstention
  (Unknown/HOLD/held modality) is acceptable; confident error is not.
- No code was tuned based on this evaluation.

## Per-case verdicts (index only)

| Case | Recovered | Forbidden assertions | Gate | Verdict |
|---:|---:|---:|---|---|
| 1 | 1/2 | 0 | HOLD | partial |
| 2 | 1/3 | 2 | PASS | confident error |
| 3 | 0/0 | 1 | PASS | confident error |
| 4 | 2/3 | 0 | PASS | partial |
| 5 | 1/2 | 0 | HOLD | partial |
| 6 | 0/0 | 0 | PASS | abstain (correct) |
| 7 | 1/2 | 0 | HOLD | partial |
| 8 | 2/2 | 0 | PASS | full recovery |
| 9 | 1/2 | 0 | PASS | partial |
| 10 | 3/3 | 0 | PASS | full recovery |
| 11 | 2/2 | 0 | PASS | full recovery |
| 12 | 2/3 | 0 | HOLD | partial |

## Aggregate

- Expected facts recovered: 16/24 (66.7%) under strict structured
  scoring. Several partial cases had the content present but merged
  into another claim's object/modifier or detached from its subject,
  so content-level recovery is higher than structured recovery.
- Cases with at least one expected fact recovered: 10/12 overall;
  10/10 among cases that have expected facts (2 cases expect no
  asserted fact).
- Forbidden assertions: 3 total, in 2 cases (confident-error cases).
- Verdicts: full recovery 3, correct abstention 1, partial 6,
  confident error 2.
- Gate decisions: PASS 8, HOLD 4, FAIL 0, UNVERIFIED 0. Note both
  confident-error cases received gate PASS: the gate checks contract
  consistency, not truth, metaphor, or every modality cue position.
- Claim kinds across all cases: asserted 22, uncertain 4,
  reported 3, conditional 3, unknown 2, negated 1.
- Abstention: 4/12 cases ended in gate HOLD; 2 unknown fragments,
  1 unresolved reference, and 2 ambiguity records were retained
  rather than forced.

## Comparison with the old extractor baseline

The previous prose extractor produced asserted triples on 0/12 cases.
HARU produced asserted claims in 11/12 cases and recovered at least
one expected fact in every case that has expected facts. The systems
and scoring differ (HARU claims with modality kinds vs asserted
triples; strict structured rubric here), so this is not a like-for-like
accuracy delta. The honest summary: HARU recovers substantially more
structured content, while introducing a small number of confident
errors the old extractor avoided only by asserting nothing.

## Failure categories (counts only)

- Metaphor asserted as literal fact: 2 claims, 1 case.
- Desire/modality cue missed in a multi-clause construction:
  1 claim, 1 case.
- Subject detached from its predicate, or expected content merged
  into another claim's object/modifier phrase: 4 cases.
- Temporal distinction carried in the subject string rather than
  time marking: 1 case.
- Quotation/fiction context not preserved on an asserted claim:
  1 case.
- Conditional scene held rather than recovered as scene fact:
  1 case.
- Causal relation not proposed; cause absorbed into object phrase:
  1 case.
- Unknown fragments retained (abstention): 2 claims.

## Limits

- 12 cases only; same-author sealed set; single run; rubric judged
  by one evaluator with no independent annotation.
- Strict structured scoring is a judgment call; content-level
  recovery would score higher, triple-exact scoring lower.
- This evaluation must not be used to tune cues against the sealed
  cases; fixes should be motivated and tested on non-sealed data.
