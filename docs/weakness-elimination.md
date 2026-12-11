# Weakness elimination — architecture and measured limits

Date: 2026-12-11.  This is a research note, not a claim of
general intelligence.  Fire Ocean still does not discover
arbitrary structure.  It searches a declared class and
rejects members that fail a validation gate.

The frozen evaluation (`docs/evaluation-freeze.md`) is
unchanged.  New code does not import the held-out attack
set and does not retune those defenses.  Reproduce with:

```bash
python examples/evaluate_weakness.py
```

## What was limited

Autonomy rounds 1 and 2 discover three schema families that
were written in advance: blocks, cyclic translation on one
Z_n, and relation composition.  Partition discovery uses
spectral clustering or signature coloring.  Prediction inside
a block uses peer analogy.  Active observation uses a
cover-then-bridge score.  All three degrade when observations
are scarce, and none of them applies to a structure outside
those three families.  Real prose was not a transfer task.
Contradictions in the web cycle are a separate, frozen
mechanism.

## Architecture

Four pieces, all outside the frozen files.

### Hypothesis search (`structure_search.py`)

The class is a human prior:

- per-relation majority
- spectral partition plus peer lookup
- agglomerative merge scored on an inner slice of the
  training triples (no Laplacian, no DSATUR)
- relation composition (existing power schema)
- regular translation: every abelian group of order equal to
  the number of entities, listed by invariant factors, with
  every non-zero step assignment

A step assignment is consistent only when the edges embed
and placed entities occupy distinct coordinates.  Without
the injectivity check, every forest is consistent with every
assignment, and the first assignment in enumeration order
was being kept.  That failure is why predictions used to
abstain even at training consistency 1.

Surviving assignments for one group vote.  The search
answers only when they agree.  Disagreement abstains.

Train, validation, and probe are a 60/20/20 shuffle
(`TRAIN_FRAC`, `VAL_FRAC` in `weakness.py`).  Hypotheses are
fit on train and scored on validation.  Acceptance requires
training consistency at least 0.999, at least 3 validation
answers, validation coverage at least 0.5, and validation
conditional accuracy 1.  A looser conditional gate (0.75)
accepted a random world that was then wrong on the probe;
the perfect-validation rule is the correction, and it is
still a threshold a person chose.  Majority is a baseline in
the table, not a fallback answer.  Rejected probes are all
`None`.

Uncertainty is one minus the top softmax weight of validation
utilities inside the allowed class (`beta = 6`).  It is not
a probability that the truth is inside the class.

`cross_search` repeats the fit on two folds of the
train+validation pool and never reads the probe.  On the
cycle it abstains.  It is reported as a negative result and
is not the selector used for the table below.

The searcher does not import `heldout_families.py`.  Family
names are not branches.

### Held-out families (`heldout_families.py`)

Used by tests and the evaluation script only.

- **bitflip**: regular action of (Z_2)^3.  Z_8 has one
  element of order 2, so a single cycle cannot carry three
  independent involutions.
- **torus**: translations on Z_4 × Z_4.  gcd(4, 4) > 1, so
  the group is not cyclic.
- **cycle**: Z_8 with steps +1 and +2.  Inside both the old
  cyclic schema and the new class.  A control, not a new
  family.
- **reflection**: rotation plus a reflection.  The reflection
  is not a translation.  The class should reject it.
- **random maps**: independent random functions.

Names are a shuffled labeling.  No type triples are given to
the learner.

### Active observation

`observe_eig` ranks pool queries by the drop in entropy of
the translation hypotheses that are still consistent.
Candidates are (subject, relation).  The object is read
after the choice.  When every gain is zero, the next query
covers an unseen subject and an under-observed relation.
That fallback is a coverage prior, not information gain.
The comparison predictor is the unanimous posterior of
hypotheses consistent with the chosen observations
(`posterior_predict`).  Random selection and
`active_sparse_observation` (cover then bridge) use the same
predictor, so the comparison is the policy, not a different
model.

### Evidence (`evidence_book.py`)

A record is one (subject, relation, object, source id).
Another copy from the same source does not increase support.
Rival objects are kept, with the source lists.  Prediction
abstains on a tie or on confidence below 0.6.  This does not
detect a paraphrase under a new source id; that remains the
collusion gap in the frozen web cycle.

`intervention_report` compares a phi coefficient before and
after a second table the caller supplies.  It does not
perform an intervention.  `causal_claim` is false on the book
and on the report.  An association that survives one
intervention is still not a cause.

### Text (`text_transfer.py`)

Training passages are `REAL_PROSE_CASES[:5]`, validation is
the rest, test is `REAL_PROSE_HELDOUT`.  The memory is the
extractor's output on training text.  Gold triples are not
inserted.  The support threshold is chosen on validation
utility; a tie prefers the higher threshold.  Queries scored
against gold use the gold subject and relation as the
question and the gold object only as the label.  A second
score uses queries from the test extraction, still without
passing the object into the predictor.

### Self-improvement

`select_configuration` receives one validation seed.  The
initial config allows only cyclic groups.  Proposals are
"all abelian groups" and "no structural family".  The score
is the mean validation utility of accepted hypotheses.  Probe
triples are not passed.  A higher score replaces the current
config; a tie keeps the initial config.  `evaluate_configuration`
is a different function and is called only with test seeds
(10, 11), which are disjoint from the validation seeds and
are checked in code.

This loop can turn a restricted class back into the declared
class.  It cannot propose a hypothesis outside that class.
The crippled initial config is there so the loop has a real
regression to repair; it is not evidence that the system
found the class by itself.

## Measurements

Seeds 0–7 unless noted.  Accuracy counts an abstention as a
wrong answer.  "Old schema" is `select_schema` fit on the
train+validation pool, scored on the same probe.

| family | accepted | accuracy | correct when answering | coverage | old schema |
|---|---:|---:|---:|---:|---:|
| bitflip | 1.000 | 0.958 | 1.000 | 0.958 | 0.000 |
| torus | 1.000 | 0.964 | 1.000 | 0.964 | 0.339 |
| cycle | 0.875 | 0.875 | 1.000 | 0.875 | 1.000 |
| reflection | 0.000 | 0.000 | (no answers) | 0.000 | 0.000 |
| random | 0.000 | 0.000 | (no answers) | 0.000 | 0.000 |

"Correct when answering" averages only seeds that answered at
least one probe query.  Reflection and random never did.

On the probes where bitflip or the torus answered, the answer
matched.  The old menu does not: bitflip 0.000, torus 0.339.
Coverage is not 1.  The missing mass is abstention, not a
wrong object, on these eight seeds.

### Failures inside that table

- Cycle seed 3: training consistency of Z_8 can be perfect
  while the three validation edges are not determined.  The
  gate abstains.  The old cyclic fitter scores 1.000 on that
  probe because it fits on train and validation together.
  Holding validation out costs a solved cycle.
- `cross_search` on cycle seed 0: single split accuracy
  1.000, two-fold accuracy 0.000.  Halving the pool leaves a
  forest.  The stricter protocol refuses a structure the
  single split accepts.
- Bitflip seed 6 (inside the eight-seed mean): accepted
  (Z_2)^3, conditional accuracy 1, coverage 0.667.
- Test seed 11, after self-improvement, is worse: bitflip is
  accepted as Z_4×Z_2, conditional accuracy 1, coverage
  0.333.  A coarser group can pass the validation gate and
  then fail to name most probe objects.  The tie-break
  prefers higher training consistency, and it is not enough
  when both groups look perfect on a small validation slice.

### Prior ablation (seed 0, probe accuracy)

| method | group-shift | bitflip |
|---|---:|---:|
| spectral + peer | 1.000 | 0.000 |
| coloring + peer | 1.000 | 0.000 |
| merge + lookup | 0.733 | 0.000 |
| random partition + peer | 0.000 | 0.000 |
| majority, no peer | 0.133 | 0.000 |
| translation, no peer | 0.000 | 1.000 |

Reading, limited to these two splits:

- The peer lookup is necessary for group-shift.  Removing it
  (majority, or a random partition that gives the lookup
  nothing coherent to share) collapses accuracy.
- Spectral clustering and signature coloring are sufficient
  for this group-shift split and match each other.  The merge
  that drops both is worse (0.733), so those discovery
  procedures are not yet replaceable by this merge.
- None of the block machinery predicts bitflip.  Translation
  does, and it does not predict group-shift, whose objects
  are not entities.  The two priors are each necessary for
  one family and useless for the other.  There is no single
  prior in this table that covers both.

### Active observation (bitflip, seeds 0–2)

| budget | information gain | random | cover/bridge |
|---:|---:|---:|---:|
| 4 | 0.000 | 0.056 | 0.111 |
| 8 | 0.444 | 0.222 | 0.333 |

At budget 4 the gain is zero often enough that the coverage
fallback runs, and that fallback loses to both baselines.
At budget 8 the gain policy is ahead of both, and 0.444 is
not close to the full-split bitflip accuracy (0.958).  Sparse
prediction remains unsolved.  The existing cover/bridge rule
is still the better policy at the smallest budget, on this
family, under this predictor.

### Self-improvement

Validation seeds 0 and 1, each scored alone.  Both select
"all abelian groups".

| config | validation score |
|---|---:|
| cyclic only | 0.200 |
| all abelian groups | 0.600 |
| no structure | 0.000 |

The no-structure proposal is rejected.  Test seeds 10 and 11
then score mean accuracy 0.833 under the selected config.
Seed 10 is fully correct on bitflip and the torus.  Seed 11's
bitflip coverage failure is the one in the section above.
The test seeds do not appear in `select_configuration`'s
arguments; a test checks that.

What improved is a switch that was deliberately closed.  The
loop did not invent a new schema, and it did not repair
seed 11's coarse group.

### Real prose

14 training extractions.  No training subject overlaps a test
topic or a subject extracted from the test text.  Validation
selects support 2.  On test gold queries the memory abstains
every time (utility 0.000, unsupported predictions 0).
Majority utility is -0.143 and its abstain rate is 0.857,
because some relations were never seen or were tied.  The
memory is ahead only by refusing to guess.  That is not
transfer to unseen topics, and it is not a discovered
relational schema.  The extractor remains a human-written
pattern prior; this round did not retrain it.

### Evidence

Five copies of a wrong claim from source `a` contribute
support 1 (four inserts ignored).  One right claim from
source `b` ties, and the prediction abstains.  Source `c`
corroborating the right claim raises its confidence to 2/3
and the prediction becomes `right`.  The contradiction stays
in the record.  Observational phi of rain and umbrella is
1.0; after the umbrella is forced on while rain still varies,
phi is 0.0, `survives_intervention` is false, and
`causal_claim` is false.

## Limits that remain

- The searchable class is still chosen by a person.  Non-abelian
  actions, non-regular actions, and label-valued structure
  that is not a block are outside it.  Reflection is rejected
  rather than solved.
- Small validation slices both over-accept coarse groups
  (bitflip seed 11, coverage 0.333) and over-reject determined
  cycles (cycle seed 3; two-fold validation).
- Information gain loses at budget 4 and is only partly ahead
  at budget 8.
- Merge does not replace spectral clustering or signature
  coloring on group-shift.
- Real held-out topics produce abstention, not transferred
  facts.  Prose extraction quality is unchanged.
- Copy detection is by source id.  A second publisher with
  the same claim still counts as independent.  The frozen
  collusion limit is untouched.
- An intervention is a second table supplied by the caller.
  The book does not decide what was manipulated.
- Self-improvement selects among three hand-listed configs.
  It does not write a new hypothesis family, and the test
  accuracy 0.833 shows the selected config still misses probe
  mass.
- No comparison in this round claims superiority over the
  frozen truth-discovery methods, and none of these synthetic
  families is a web corpus.

AGI is not an appropriate description of any number above.
