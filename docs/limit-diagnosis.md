# Limit diagnosis — naming a rejection

Date: 2026-12-12. Partial result. The hypothesis class is
unchanged, the word length is still 3, and the half-coverage
gate from `docs/limit-discovery.md` is still not a label.
Frozen evaluations were not edited.

The labels are a human prior. `discovered_rules` is empty on
every row. Reproduce with:

```bash
python examples/evaluate_limit_diagnosis.py
```

## Rules, fixed before the run

The class is fit on the same 0.6/0.2 split as before. The
label reads train+validation, or the whole world when the row
says complete. The complete row does not refit the class; it
places a larger observation next to the same fit. Probe
objects are not an input to the label.

Applied in order:

1. Two objects for one subject and relation: CONTRADICTED.
2. More than one hypothesis clears the existing gate, or one
   clears it and the class ranking still rejects: UNIDENTIFIED.
3. The class accepts and exactly one hypothesis clears the
   gate: SUPPORTED. The only assigned number is the existing
   posterior gap. It is not a probability that the class
   contains the truth.
4. The class rejects and a freely reduced word of length at
   most 3 is the identity on every entity: OUT_OF_CLASS.
   Positive evidence only.
5. The class rejects, no such word exists, and a known
   relation is not total: INSUFFICIENT_EVIDENCE. A missing
   pair is not a report that the pair has no value. This step
   is skipped when coverage is turned off.
6. A training-consistent hypothesis disagrees with its
   validation answers: CONTRADICTED.
7. Otherwise UNKNOWN. On a total observation this means the
   class rejected and the word prior found no identity. It is
   not a proof that no structure exists.

A confidence number is refused for every label except
SUPPORTED.

## Regression

Seeds 0–15, class accept bit, against `docs/limit-discovery.md`:

| world | accepted | previous | |
|---|---:|---:|---|
| reflection | 0/16 | 0/16 | match |
| random, 2 relations | 0/16 | 0/16 | match |
| order-4 | 0/16 | 0/16 | match |
| cycle | 13/16 | 13/16 | match |
| torus | 16/16 | 16/16 | match |
| bitflip | 16/16 | 16/16 | match |

The half-coverage fragment, printed and not used as a label,
is 13/16 reflection, 4/16 random, 0/16 order-4. Those are the
previous secondary counts. Gate-mirror failures: 0.

## What the label does

Seeds 0–15, coverage consulted.

| world | partial observation | complete observation |
|---|---|---|
| reflection | insufficient 16 | out of class 16 |
| random, 2 relations | insufficient 16 | out of class 1, unknown 15 |
| order-4 | insufficient 16 | contradicted 4, unknown 12 |
| cycle | supported 13, insufficient 3 | supported 13, out of class 3 |
| torus | supported 14, unidentified 2 | same |
| bitflip | supported 15, unidentified 1 | same |
| conflict | contradicted 6, insufficient 10 | contradicted 16 |

Seeds 16–31 were not used to write the rules.

| world | partial observation | complete observation |
|---|---|---|
| reflection | insufficient 15, out of class 1 | out of class 16 |
| random, 2 relations | insufficient 16 | out of class 1, unknown 15 |
| order-4 | insufficient 16 | contradicted 1, unknown 15 |
| cycle | supported 15, insufficient 1 | supported 15, out of class 1 |
| torus | supported 13, unidentified 3 | same |
| bitflip | supported 16 | supported 16 |
| conflict | contradicted 12, insufficient 4 | contradicted 16 |

Under the split, reflection, random, and order-4 still share
one label. The label is now insufficient evidence. It does not
say which structure is missing, and it does not say the
structure is absent.

On the complete map the three come apart. Reflection is out of
class on 16/16 in both seed ranges, because `refl refl` is an
identity and the class fit rejected. Order-4 is never out of
class. Random is out of class on 1/16 in both ranges: a total
identity the word prior did not ask for by name. That rate is
the measured false certificate, and it replicated.

## Ablations

Pair counts are seeds whose labels differ. Baseline is the
accept bit. "No coverage" cannot say insufficient. "Coverage"
is the full rule.

| pair | seeds | baseline | no coverage | coverage |
|---|---|---:|---:|---:|
| reflection partial vs complete | 0–15 | 0/16 | 16/16 | 16/16 |
| reflection partial vs complete | 16–31 | 0/16 | 15/16 | 15/16 |
| reflection vs order-4, complete | 0–15 | 0/16 | 16/16 | 16/16 |
| reflection vs order-4, complete | 16–31 | 0/16 | 16/16 | 16/16 |
| order-4 vs random, complete | 0–15 | 0/16 | 5/16 | 5/16 |
| order-4 vs random, complete | 16–31 | 0/16 | 2/16 | 2/16 |
| conflict vs random, partial | 0–15 | 0/16 | 6/16 | 6/16 |
| conflict vs random, partial | 16–31 | 0/16 | 12/16 | 12/16 |
| reflection complete vs one retargeted edge | 0–15 | 0/16 | 16/16 | 16/16 |
| reflection complete vs one retargeted edge | 16–31 | 0/16 | 16/16 | 16/16 |

The accept bit separates none of these pairs. The word prior
separates a complete reflection from its own split, and from
order-4. Coverage is what renames the split. With coverage
off, partial reflection is unknown 16/16 (seeds 0–15). With
coverage on, it is insufficient 16/16. For order-4 the two
scopes share their contradicted/unknown counts when coverage
is off, because those labels then depend only on the class
fit. Coverage on marks every partial order-4 row insufficient
and no complete order-4 row insufficient.

The independent check does not change the coverage-on label.
Scrambling probe objects on reflection, bitflip, and order-4,
seeds 16–19, changed the status, the laws, the passing
hypotheses, and the defined-count on 0/12 checks.

## Noise, unidentified fits, calibration

One retargeted edge on the complete reflection map:
out-of-class 0/16 in both ranges, unknown 16/16. The
certificate is not replaced with a different word. Two edges:
out-of-class 2/16 in both ranges. The first range was already
inspected; those two survivors were still `refl refl`, one of
them because a 2-cycle had become two fixed points. The
16–31 pair was not opened edge by edge. The count replicated.
An identity that is still true is still reported.

Torus and bitflip sometimes accept while a second hypothesis
also clears the gate: unidentified 2 and 1 on seeds 0–15, 3
and 0 on seeds 16–31. Confidence is refused there. The class
accept bit stays 1. The diagnosis adds that the gate did not
isolate one explanation.

SUPPORTED on seeds 16–31, partial, every family together:
44 rows, 3 unidentified among 47 acceptances. Mean posterior
gap 0.866, 33 distinct values at three decimals. Mean
conditional probe accuracy 1.000. Mean probe coverage 0.955,
and mean probe accuracy 0.955. Answered queries were right.
The gap below 1 in accuracy is abstention. The gap varies
where conditional accuracy does not, so it is not a curve of
error.

## Where the label is the wrong kind of claim

Cycle rows the class rejects become out of class once the
whole map is visible: 3/16 on seeds 0–15 and 1/16 on seeds
16–31. The word is the length-3 composition identity, and
composition is inside the class. The label means "this fit
rejected, and a total short identity is present." It does not
mean the class has no schema for that family. Other cycle
seeds are supported.

Order-4 remains unknown, plus a minority of validation
contradictions (4/16, then 1/16). No length-3 identity is
there to report. Extending the word length to catch it was
not done.

Conflict is contradicted on 16/16 complete maps in both
ranges. On the split it is contradicted only when the
disagreeing pair was observed (6/16, then 12/16). The rest
are insufficient. A contradiction that was held out is not
reported.

## Score against the six claims

| claim | result |
|---|---|
| Rejection reasons differ | Partial. The split still gives reflection, random, and order-4 one label, and that label says the observation is short. The complete map separates reflection from order-4 on 16/16 in both ranges. Order-4 and random mostly share unknown. |
| Insufficient observation is named | Met when coverage is on. The accept bit scores 0/16 on reflection's split versus its full map. |
| Regularity outside the fit is reported without a new schema | Partial. Complete reflection is 16/16 and 16/16. Order-4 is 0. One random map in 16 qualifies in both ranges. Some rejected cycles qualify too, and they are inside the class. |
| Chance regularity is not promoted | Partial. The half-coverage fragment stays off the label, including random's 4/16 and 3/16. A total identity on a random map is reported, 1/16, twice. One noisy edge reports none. |
| Uncertainty is stated | Met as a refusal. Only SUPPORTED receives the posterior gap. That gap is not a calibration curve: conditional accuracy stayed 1 while the gap took 33 values. |
| A later seed range repeats the pattern | The qualitative pattern repeated. Contradiction counts moved: order-4 4/16 to 1/16, partial conflict 6/16 to 12/16. |

No claim above is a general ability. Sixteen seeds, eight or
sixteen entities, and a word prior of length 3.
