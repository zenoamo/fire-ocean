# Ultra Cinematic Pipeline

## Definition (user, 2026-12-12)

**Ultra Cinematic** is a phenomenon in which multiple pieces of
knowledge, concepts and hypotheses inside an AI integrate in a
single moment, producing an abnormally dense semantic
representation.

```
Input / Observation          input / observation data
  -> Relational Activation   RCS-style relation spreading
  -> Cinematic Convergence   hypothesised core phenomenon:
                             concepts, causal candidates and
                             predictions integrate
  -> Ultra Cinematic State   dense, coherent semantic representation
  -> Generation / Prediction text, hypotheses, predictions
```

This document records an *operationalisation* of that definition so
it can be measured. The name does not by itself establish that a
distinct phenomenon exists; the measurements below say what was
and was not observed. `causal_claim=False` throughout: convergence
is structural, never a causal claim.

## Operationalisation (`fire_ocean/cinematic.py`)

One pipeline step consumes an observation batch:

1. **Input / Observation** — triples enter the relation graph.
2. **Relational Activation** — activation spreads two hops from the
   batch's entities over observed relations (`type` prior labels
   are not activation edges).
3. **Cinematic Convergence** — peer-analogy integration forms new
   inferred hypotheses for activated subjects. Four metrics:
   - *simultaneity*: fraction of clusters activated, weighted by
     activation entropy across clusters (distant clusters lighting
     up together, not one cluster dominating);
   - *integration*: newly formed hypotheses per activated entity;
   - *density*: newly touched triples + new hypotheses per input
     triple (meaning units produced per unit of input);
   - *coherence*: mean peer-vote share of the new hypotheses.
   Novelty matters: only hypotheses/triples first produced *this
   step* count, so a large cumulative graph cannot keep the state
   permanently "ultra" — it has to be a moment.
4. **Ultra Cinematic State** — declared only when predeclared
   thresholds all hold: >= 3 clusters activated, >= 5 new
   hypotheses, coherence >= 0.8, geometric-mean convergence
   score >= 0.5. Thresholds were fixed from the definition
   before running the experiment, not tuned to outcomes.
5. **Generation / Prediction** — the state renders as text and
   carries its predictions with confidences.

Clusters come from supplied labels, or are derived from identical
relation profiles when no labels are given (no group prior smuggled
in). In the experiment below, `type` triples are observed first as
declared prior structure — they reveal the groups, and that prior
is not hidden.

## Controls: activation vs integration

- **Activation-only**: identical spreading, integration disabled.
  Simultaneous activation alone produces no hypotheses and can
  never reach the Ultra state, by construction.
- **Shuffled clusters**: identical integration machinery with
  cluster labels permuted. If hypothesis quality collapses, the
  quality was carried by real cluster structure being integrated,
  not by the mere volume of simultaneous activation.

## Measurement

`examples/evaluate_cinematic.py`, 20 seeds per family, batches of
12 task triples streamed in random order; each step's new
hypotheses are scored against still-unobserved truth.

### group_shift (peer schema holds)

```
steps 320, ultra steps 124
ultra    precision 1.000 coverage 0.124 mean convergence 0.709
ordinary precision 1.000 coverage 0.035 mean convergence 0.162
activation-only precision 0.000 coverage 0.000
shuffled clusters precision 0.156 coverage 0.091
```

### ring (peer schema does not hold)

```
steps 320, ultra steps 87
ultra    precision 0.000 coverage 0.126 mean convergence 0.752
ordinary precision 0.000 coverage 0.008 mean convergence 0.051
activation-only precision 0.000 coverage 0.000
shuffled clusters precision 0.000 coverage 0.065
```

## What can and cannot be said

Can be said:

- The pipeline stages and the convergence metrics are measurable,
  and Ultra-labelled steps are distinguishable moments (124/320
  and 87/320 steps), not a permanent saturated state.
- Integration is doing real work beyond simultaneous activation:
  activation-only produces nothing, and shuffling clusters drops
  group-shift precision from 1.000 to 0.156 at similar coverage.
- Ultra steps produce far more usable hypotheses per available
  query than ordinary steps on group_shift (coverage 0.124 vs
  0.035) — partly by construction, since hypothesis count is an
  Ultra criterion; this is a density statement, not an accuracy
  discovery.

Cannot be said:

- **No precision advantage**: ordinary steps are also 1.000 precise
  on group_shift. Convergence marks *density of integration*, not
  superior correctness.
- **Convergence is not correctness**: on the ring family, Ultra
  states occur with even higher mean convergence (0.752) and
  precision exactly 0.000. A dense, coherent-looking integration
  of the wrong schema is confidently wrong. Coherence here is
  vote agreement, which a wrong-but-uniform schema satisfies.
- Nothing yet shows a *distinct* phenomenon beyond "many peer
  hypotheses become available at once when enough structure has
  been observed". A stronger test would need a setting where
  convergence predicts something the component metrics do not
  (e.g. held-out accuracy jumps at Ultra steps after matching on
  observation count), on non-synthetic data, without the `type`
  prior. That remains unmeasured.

## Limits

- Synthetic families only; entity/relation names carry no semantics.
- Peer analogy is the only integration mechanism; causal
  candidates and reservoir-trajectory integration are not yet part
  of convergence.
- Thresholds are definitional choices; other thresholds would
  move the Ultra step count. The controls, not the count, carry
  the evidential weight.
