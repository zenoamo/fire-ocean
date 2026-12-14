# HARU External Evaluation — Dev Set (SAME-AUTHOR DEV)

**SAME-AUTHOR DEV — NOT independent evaluation.**

This document records the development-set plumbing built for
`docs/testing/EXTERNAL_EVALUATION_PROTOCOL.md`: a dataset schema,
a scorer, and an invented same-author dev set. It is **not** an
external evaluation result and must not be quoted as accuracy.
Independent annotation has not been done; the sealed held-out set
was not read or run for this work.

- Date: 2026-12-14
- Dataset: `docs/testing/external_eval_dev_set.json`, version
  `dev-1`, 37 cases, invented by the implementer.
- Scorer: `fire_ocean/haru_eval.py` (HARU `analyze` +
  `validate_language_result` per case).
- Demo: `python examples/haru_eval_demo.py [dataset.json]`
- Tests: `tests/test_haru_eval.py` (26 tests, contract/scorer
  arithmetic only).

## Schema

Each case: `{id, text, expected_asserted, forbidden_asserted,
category, notes}`, where each expected/forbidden entry is
`{subject, predicate, object}`. `subject`/`object` may be `null`
(don't care) or `"*"` (must be present — used to forbid an
invented subject). Expected claims require a predicate; forbidden
patterns require at least one of subject/predicate. Loading
validates with explicit errors (unknown keys, duplicate ids,
empty text, non-snake_case category, malformed patterns).

Categories (≥3 cases each): paraphrase (3), roles (3),
negation (3), tense (3), hearsay (4), speculation (4),
condition (4), ambiguity (3), counterevidence (3,
multi-sentence), source_dependency (4, text-level),
temporal_contradiction (3). The protocol's cross-cutting causal
slice is not in the dev set; the schema accepts it as a category.

## Matching rules (strictness)

- Only `asserted`-kind claims satisfy expected claims or trigger
  forbidden patterns. Correct negation/hearsay/conditional/
  uncertain holding therefore does **not** raise recovery — it is
  visible in per-case kind counts. Abstention is acceptable;
  confident error is not, so false acceptance is read first.
- Core normalization: NFKC, whitespace removed, trailing sentence
  punctuation stripped, trailing copula (`である`/`です`/`だ`)
  stripped from predicates. No particle stripping (HARU fields
  are already particle-split source substrings).
- Subject: field-strict substring match (either direction).
  Predicate/object patterns: substring match against the claim's
  predicate+object content, because HARU places nominalized
  content in `object` with predicate `だ` (e.g.
  `開いたという話だ`). This leniency can match content sitting
  in the "wrong" field; it is documented, not hidden.
- Each asserted claim satisfies at most one expected claim.
- `false_acceptance_rate` = cases with ≥1 forbidden pattern
  matched / total cases (raw forbidden-hit count reported
  separately). `hold_rate`/`rejection_rate` are gate HOLD/FAIL
  fractions; `coverage` is cases with ≥1 asserted claim / total.
  Recovery with a 0 denominator is reported as 0.000 with the
  `0/0` counts shown — it is not a failure or a success.

## Actual dev results (2026-12-14, dev-1)

```
SAME-AUTHOR DEV — NOT independent evaluation
dataset version: dev-1; cases: 37
false-acceptance is the primary safety metric; abstention is acceptable, confident error is not.

slice                      cases   recov recovery forbid falseAcc   hold  reject coverage gate
OVERALL                       37  15/15     1.000      5    0.108  0.216   0.000    0.595 P29/H8/F0/U0
paraphrase                     3   3/3      1.000      0    0.000  0.000   0.000    1.000 P3/H0/F0/U0
roles                          3   3/3      1.000      0    0.000  0.000   0.000    1.000 P3/H0/F0/U0
negation                       3   0/0      0.000      0    0.000  0.000   0.000    0.000 P3/H0/F0/U0
tense                          3   3/3      1.000      0    0.000  0.000   0.000    1.000 P3/H0/F0/U0
hearsay                        4   0/0      0.000      1    0.250  0.500   0.000    0.250 P2/H2/F0/U0
speculation                    4   0/0      0.000      0    0.000  0.750   0.000    0.000 P1/H3/F0/U0
condition                      4   0/0      0.000      3    0.500  0.000   0.000    0.500 P4/H0/F0/U0
ambiguity                      3   0/0      0.000      0    0.000  1.000   0.000    1.000 P0/H3/F0/U0
counterevidence                3   3/3      1.000      0    0.000  0.000   0.000    1.000 P3/H0/F0/U0
source_dependency              4   0/0      0.000      1    0.250  0.000   0.000    0.250 P4/H0/F0/U0
temporal_contradiction         3   3/3      1.000      0    0.000  0.000   0.000    1.000 P3/H0/F0/U0

cases with forbidden asserted patterns: hearsay-04 (1), condition-02 (2), condition-04 (1), source-dependency-03 (1)
cases with unrecovered expected claims: none
```


Reading, honestly: recovery 15/15 covers only the slices that
have expected asserted claims, on sentences the implementer
invented — it is a plumbing check, not recall evidence. The
useful signal is the forbidden side: 5 forbidden pattern hits in
4/37 cases (false-acceptance rate 0.108), all in deliberately
included known-hard forms — `という話だ` hearsay asserted,
`ば` and `場合は` conditionals asserted, and unspecified-
provenance (`出典不明の話では`) content asserted. These are
dev-set findings for future fixes developed on non-sealed data;
fixing them by tuning to these exact sentences would retire
these cases from any evaluation use (protocol principle 3).

## Limits

- **Same author.** Cases, expectations, scorer, and HARU share
  one author and one cue dictionary; blind spots are shared.
  Nothing here measures natural-text accuracy.
- **Gate ≠ truth.** The gate checks contract invariants;
  reported/conditional/uncertain material can gate-PASS, so
  `hold_rate` (8/37) understates held material. Per-case kind
  counts in the JSON report show the held claims.
- **Text-level only.** Counterevidence verdict acceptance,
  source-dependency root counting, and contradiction honesty are
  noted in case `notes` but **not measured** by this scorer —
  it sees asserted extraction plus gate decision only. A real
  external set needs provenance/verdict-level scoring for those
  slices (protocol metrics: independence accounting,
  contradiction honesty).
- **Schema blind spots.** Time words are not scored (tense
  slice); paraphrase merging across texts is not tested;
  ambiguity cases with a null-subject asserted claim count
  toward coverage even though referents are unresolved; correct
  negation is invisible to recovery by design.
- **No annotation process.** No independent annotators, no
  agreement statistic, no manifest freeze. Until the protocol's
  annotation procedure is executed, HARU's status remains
  contract-tested plus the one sealed aggregate run recorded in
  the protocol.
