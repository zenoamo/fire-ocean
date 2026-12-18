# Diagnostic validity — rejection is not inexpressibility

Date: 2026-12-12. Partial result. The hypothesis class, the
word length, and the acceptance gate are unchanged. Frozen
evaluations were not edited. `discovered_rules` is empty on
every row. The word scan and the consistency bar are human
priors. Reproduce with:

```bash
python examples/evaluate_diagnostic_validity.py
```

`docs/limit-diagnosis.md` is the record of the retired
`OUT_OF_CLASS` rule. This note does not rewrite it.

## Rules, fixed before the run

Two axes. The fit axis does not read the word scan. The
expressibility axis does not read the acceptance bit.

Fit labels, applied in order:

1. Two objects for one subject and relation: CONTRADICTED.
   Necessary and sufficient for that branch: the observation
   is not a function.
2. More than one allowed hypothesis clears the existing gate,
   or one clears it while the class ranking rejects:
   UNIDENTIFIED. Sufficient for "the fit did not identify one
   hypothesis." Not sufficient for the hypotheses being
   jointly exhaustive.
3. The class accepts and exactly one hypothesis clears the
   gate: SUPPORTED. Sufficient for that procedural claim.
   Not sufficient for the probe answers being right. The only
   assigned number is the existing posterior gap.
4. The class rejects, coverage is consulted, and the
   observation is not total: INSUFFICIENT_EVIDENCE. A missing
   pair is not a report that it has no value, and it is not
   a report that no completion lies in the class.
5. A training-consistent hypothesis disagrees with its
   validation answers: CONTRADICTED. This is a property of
   the fit's validation slice. It is reached only when no
   earlier branch applied, so a partial observation can hide
   it behind insufficient evidence.
6. Otherwise UNKNOWN. On a total observation this says the
   fit rejected and no validation contradiction was recorded.
   It is not a proof that the class cannot express the
   observation.

`FIT_REJECTED` is `class_accepted == false`. That is necessary
and sufficient for "the current fitting procedure did not
accept a hypothesis." It is not a status string, because the
fit axis still has to say why.

Expressibility refits the declared class on the observation
under judgment and reads training consistency only. The bar
is the existing training gate, 0.999, reused so this axis
does not invent a second threshold. Validation length is
copied from the observation only because the scorer divides
by it.

- CLASS_CONSISTENT: the observation is a total function, and
  some allowed hypothesis other than majority has training
  consistency at least 0.999.
- CLASS_INEXPRESSIBLE: the observation is a total function,
  at least one such hypothesis was constructed, and every one
  of them is below 0.999. A rejected fit is not an input. A
  short identity is not an input.
- UNCLASSIFIED: the observation is not a total function, or
  no allowed hypothesis was constructed. Unobserved pairs are
  not judged. A fragment whose best score is already 1.0
  stays here.

A confidence number is refused except for SUPPORTED.

## What the expressibility check actually selected

On every complete reflection, matched random map, and order-4
action in seeds 0–15, the selected witness is `merge k=8` at
consistency 1.000 (16/16 in each family). Merge starts from
one block per entity and merges only when an inner slice does
not get worse. Left unmerged, a singleton partition matches
every functional triple, so its determinism is 1. The
selector prefers fewer factors at a tied score, and a
one-factor translation at 1.000 would have been chosen
instead. The reported witness is therefore not a translation.

Cycle maps in the same seeds select `translation` at
consistency 1.000 (16/16), including the three seeds whose
fit rejects and whose length-3 word is an identity on every
entity. Those three are the counterexample. The retired
reading (fit rejected, observation total, length-3 identity)
is true there, and the expressibility axis says
CLASS_CONSISTENT. Seed 25 in 16–31 is the same shape, except
the fit axis says CONTRADICTED: the validation disagreement
was already in the fit, and the total observation is what
lets the ladder reach it. The full map is still a translation
at consistency 1.000.

CLASS_INEXPRESSIBLE fired only on a few retargeted maps, and
the inspected rows are `merge k=7` at 0.9375 (reflection seed
5 with two retargeted edges; cycle seeds 4 and 15 with two
retargeted edges; random seeds 24 and 31 with two retargeted
edges, all in the ranges above). One merge step drops the
singleton score below the bar, and no other family cleared
it, so the label flips. That is not an independent proof
that the class cannot express the map. The merge family was
not removed after this measurement, and 0.999 was not moved.

## Regression

Seeds 0–15, class accept bit, against `docs/limit-discovery.md`:
reflection 0/16, random 0/16, order-4 0/16, cycle 13/16,
torus 16/16, bitflip 16/16. All match. Gate-mirror failures:
0. `discovered_rules` entries: 0.

The class is fit once on the 0.6/0.2 split. Partial and
complete rows, and the one-edge and two-edge retargets, are
judged beside that same fit.

Seeds 0–15, fit axis. Partial counts match
`docs/limit-diagnosis.md`. Complete counts differ exactly
where that note used `OUT_OF_CLASS`.

| world | partial fit | complete fit | complete expressibility |
|---|---|---|---|
| reflection | insufficient 16 | unknown 16 | consistent 16 |
| random, 2 relations | insufficient 16 | unknown 16 | consistent 16 |
| order-4 | insufficient 16 | contradicted 4, unknown 12 | consistent 16 |
| cycle | supported 13, insufficient 3 | supported 13, unknown 3 | consistent 16 |
| torus | supported 14, unidentified 2 | same | consistent 16 |
| bitflip | supported 15, unidentified 1 | same | consistent 16 |
| conflict | contradicted 6, insufficient 10 | contradicted 16 | unclassified 16 |

The retired word-and-reject reading is still true for
reflection complete 16/16, random complete 1/16, and cycle
complete 3/16. None of those rows are CLASS_INEXPRESSIBLE.
Seeds 16–31 repeat the pattern: reflection complete retired
16/16 and consistent 16/16; cycle retired 1/16 (seed 25) and
consistent 16/16. Mean best consistency on partial
observations is 1.000, and expressibility stays UNCLASSIFIED
on all of them.

Conflict is CONTRADICTED on the complete observation in
16/16 of both ranges, and only when the observation is
complete in 10/16 (seeds 0–15) and 4/16 (seeds 16–31). The
partial rows that are not contradicted are insufficient
evidence. The conflicting pair is not treated as missing
structure.

Edge retargets do not change the fit label, because the fit
is not redone. Expressibility sometimes leaves
CLASS_CONSISTENT: seeds 0–15, two retargeted edges,
reflection 15 consistent and 1 inexpressible, cycle 14 and 2,
order-4 14 and 2. The inexpressible rows are the merge-k=7
cases above. Seeds 16–31 are quieter except random, two
edges, 14 consistent and 2 inexpressible.

SUPPORTED on the partial observation, posterior gap against
the probe. Seeds 0–15: n=42, mean gap 0.873, 30 distinct
values at 3 decimals, mean conditional accuracy 1.000, mean
probe coverage 0.939, mean probe accuracy 0.939. Seeds
16–31: n=44, mean gap 0.866, 33 distinct values, conditional
1.000, coverage 0.955, accuracy 0.955. Answered probes were
right. The gap between accuracy and conditional accuracy is
abstention. The gap does not track a varying error rate.
Confidence is assigned on these rows and refused elsewhere.

Leading gate failures when the fit rejects remain a mixture.
Seeds 0–15, reflection, partial record: train consistency
with validation answer-count and coverage, 5; validation
answer-count, conditional accuracy, and coverage, 4; and
four smaller combinations. Cycle's three rejections are
three different clause sets. There is no single clause that
is the reflection.

## Seeds 100–103

These seeds were not used to write the rules. Each condition
is fit on the observation being judged, not on a larger map.
Four seeds per cell.

| condition | fit | expressibility | retired word-and-reject |
|---|---|---|---|
| cycle, n=8, full | supported 3, unknown 1 | consistent 4 | 1, none inexpressible |
| cycle, n=6, full | unknown 4 | consistent 4 | 4, none inexpressible |
| cycle, n=10, full | supported 4 | consistent 4 | 0 |
| reflection, n=6, full | unknown 4 | consistent 4 | 4, none inexpressible |
| reflection, n=10, full | unknown 4 | consistent 4 | 4, none inexpressible |
| reflection, keep 30% prefix | insufficient 4 | unclassified 4 | 0 |
| reflection, keep 50% prefix | insufficient 4 | unclassified 4 | 0 |
| reflection, keep 50% suffix | insufficient 4 | unclassified 4 | 0 |
| reflection, keep 90% prefix | insufficient 4 | unclassified 4 | 0 |
| random, n=6, 3 relations | unknown 4 | consistent 4 | 1, none inexpressible |
| random, n=8, 4 relations | unknown 4 | consistent 4 | 0 |
| bitflip, 4 entities | unknown 4 | consistent 4 | 4, none inexpressible |
| order-4, full | contradicted 1, unknown 3 | consistent 4 | 0 |
| cycle, retarget 12.5% of edges, refit | unknown 4 | consistent 4 | 0 |
| reflection, retarget 12.5%, refit | unknown 4 | consistent 4 | 1, none inexpressible |

Inspected witnesses, seeds 100 and 101: cycle n=6 is
`translation 6` at 1.000; reflection n=6 is `merge k=6` at
1.000; bitflip on 4 entities is `translation 2x2` at 1.000.
The small bitflip is inside the translation class and the
gate still rejects it. Prefix and suffix, and observation
rates 0.3, 0.5, and 0.9, stay UNCLASSIFIED. No non-total row
was CLASS_INEXPRESSIBLE.

A 16-entity bitflip with 4 relations was not run. One fit on
seed 100 did not return within 90 seconds, and that was
before any label from that cell was read. The cell was
dropped so it could not be used to edit the rule. Entity
count still varies at 4, 6, 8, and 10.

`discovered_rules` entries on this grid: 0.

## Success conditions

1. Explain why a fit was rejected. Met, as a list of failed
   gate clauses on the partial record. Not met as a single
   structural reason: reflection's rejections are several
   different clause sets, and the complete-map label for a
   pure rejection is UNKNOWN.
2. Do not confuse missing observations with absence of
   structure. Met. Non-total observations are UNCLASSIFIED
   on the expressibility axis even when the best score is
   1.000. Conflict becomes CONTRADICTED only on the
   observations that contain the two objects.
3. Do not confuse a class rejection with a proof that the
   class cannot express the target. Met for the separation.
   The cycle counterexample is CLASS_CONSISTENT, including
   on seeds 100–103 at n=6. Not met as a positive
   inexpressibility result: reflection is not
   CLASS_INEXPRESSIBLE.
4. Detect a diagnostic error. Partial. The retired
   word-and-reject reading is counted beside expressibility,
   and it disagrees on the cycles. The witness string shows
   that CLASS_CONSISTENT on reflection, random maps, and
   order-4 is the singleton merge. Nothing in the label
   rejects that witness, and the posterior gap is not a
   calibration curve.
5. Keep the meaning under new conditions. Partial. The
   separation holds on the cells that were run, including
   observation rate, which end of the sorted list is kept,
   relation count, and map family. CLASS_CONSISTENT still
   does not separate reflection from a random map. The
   16-entity bitflip was not evaluated.
6. Distinguish a human prior from autonomous discovery. Met.
   `discovered_rules` is empty. The word scan does not set
   either axis. No system-proposed search was run, so the
   three-way split (human-specified search, system-proposed
   search, verification on unused evaluation data) was not
   exercised.
