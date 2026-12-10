# Fire Ocean (ファイアーオーシャン)

A personally-built, large-scale AI prototype integrating two earlier
projects by the same author:

- **RCS Engine** (Relational Causal Space Engine) — a symbolic relation
  graph with backward reasoning that explicitly distinguishes observed
  structure from causal claims.
- **RCRC** (Reversible Chaos Reservoir Computer) — an integer-lattice
  reservoir whose dynamics, together with an entropy tape, are exactly
  invertible bit-for-bit given the inputs.

This is a prototype architecture, **not AGI** and not a production
system. The interesting claim is narrower and checkable: a symbolic
relation layer and a reversible dynamical substrate can be combined so
that (a) episodic experience can be rewound exactly, at a measured
information cost, and (b) a readout over the substrate predicts
held-out relational facts using graph context, while graph search
separately reports what observed structure does or does not support
the prediction.

## Architecture

```
observed triples ──► RelationGraph (symbolic, RCS-style)
      │                     │  context vector (mean object embedding)
      │                     ▼
      └──► event vectors ─► RCRC substrate (reversible, entropy tape)
                                │
query (subject, relation) ──────┤ 12 alternating context/relation steps
                                ▼
                          ridge readout ─► predicted object
                                │
                     graph explanation (causal_claim=False)
```

- **Symbolic layer** (`fire_ocean/graph.py`): observed
  (subject, relation, object) triples; inferred triples are stored
  separately and excluded from backward search by default. Explanation
  paths rank candidates; they are not reverse probabilities and never
  claim causation.
- **Dynamical substrate** (`fire_ocean/reservoir.py`, vendored from
  RCRC with attribution): two coupled integer-lattice blocks plus an
  entropy tape. Observed triples are driven through it as an episodic
  stream; `rewind()` reverses the stream exactly, consuming the tape.
  The symbolic graph is deliberately *not* rewound — observed facts
  remain observed; only substrate state is reversible.
- **Readout** (`fire_ocean/model.py`): the only trained part. A query
  drives the substrate with the subject's graph-context vector
  alternating with the relation embedding for 12 steps; a ridge readout
  predicts the object. Training excludes the target triple from the
  context to avoid label leakage.
- **Embeddings** (`fire_ocean/encoding.py`): fixed hash-seeded random
  projections. Supplied representation, not learned semantics.

## Scale path

Dense orthogonal coupling is O(n²) and caps out around a few thousand
nodes. Fire Ocean adds a **sparse coupling** mode (each node reads 8
random partners): coupling only needs to be a deterministic function
of the other block for exact reversal, so sparsity costs nothing in
reversibility. Measured on the development machine
(`python examples/benchmark_scale.py`, input dim 32):

| nodes/block | coupling | ms/step | tape bits/step | reverse exact |
|------------:|----------|--------:|---------------:|:--------------|
| 64          | dense    | 0.12    | 56.4           | yes |
| 1,024       | sparse   | 0.41    | 893.8          | yes |
| 16,384      | sparse   | 13.8    | 14,310         | yes |
| 65,536      | sparse   | 49.8    | 57,170         | yes |
| 131,072     | sparse   | 98.8    | 114,337        | yes |

So a 262,144-node substrate (131,072 per block) runs at roughly
10 steps/second in NumPy on CPU, and exact reversibility costs about
0.87 tape bits per node per step — the tape grows linearly with size
and time. That growth is the honest price of forgetting nothing.

## Measured results

Synthetic relational dataset (`fire_ocean/dataset.py`): 40 entities in
8 latent groups; observed `type` triples reveal each group; task
triples map (entity, relation) to a relation-shifted group. Held-out
triples are unseen (entity, relation) combinations. The group
structure is supplied by the experimenter — a controlled test, not
discovered semantics.

```
$ python examples/demo.py
observed 40 events, tape 113.0 bits/step
rewind to initial state bit-for-bit: True
train accuracy: 0.992
held-out accuracy: 0.900 (majority baseline ~0.225, chance 0.125)
query (e2, r2, ?) -> g3 (true: g3)
explanation paths: 1, causal_claim=False
  e2-[type]->g0
```

Negative result worth knowing: without graph context (subject +
relation embeddings only), held-out accuracy was 0.000 — the readout
memorizes seen pairs and systematically misses unseen combinations.
The graph context is doing real work; the substrate alone does not
generalize relationally. Short query drives (3 steps) and stronger
readout regularization also measured much worse (held-out ≤ 0.23).

## Stage 2: steps toward general learning ability

Stage 2 adds three learning mechanisms plus one experiment. These are
steps toward general *learning ability*, **not AGI**: everything is
still measured on the same synthetic dataset with experimenter-supplied
group structure. Run `python examples/stage2_demo.py` (~12 s) to
reproduce every number below.

### 1. Online continual learning (RLS readout)

A recursive-least-squares readout learns triple-by-triple
(predict-then-update, prequential evaluation), no batch retraining:

- Prequential accuracy over one 120-triple stream rises
  0.400 → 0.467 → 0.667 → 0.933 per 30-sample window.
- After one pass, held-out accuracy is **0.900**, matching batch ridge
  (0.900) on the same split.
- Distribution shift (every answer rotates by one group mid-stream,
  after 3 epochs on the old mapping): with forgetting factor λ=1.0 the
  new mapping is never learned (accuracy 0.000 after 40/80/120 shifted
  samples; old-mapping accuracy decays to 0.475 — interference without
  adaptation). With λ=0.98 it adapts: 0.600 @40, **1.000 @80**, at the
  price of fully forgetting the old mapping (0.000). λ=0.90 was
  measured unstable (new-mapping accuracy collapses back to ~0.1).

### 2. Concept formation

Entity context states (mean reservoir state over relations, clustered
with NumPy k-means, k=8) become unnamed `concept_N` nodes in the graph
as inferred `member_of_concept` triples. With **no type triples
observed** — groups must be recovered from relational profile alone —
cluster purity against the latent groups is **0.850**, versus a
shuffled-label control of 0.370 ± 0.049. Caveat: the latent structure
is clean and supplied; this shows clustering can recover it from
dynamics, not that concepts are semantically meaningful.

### 3. Curiosity-driven active observation

Candidate queries are scored by readout uncertainty (negative top-2
margin) and observed in that order, vs a random baseline, 8 seeds,
held-out accuracy vs number of observations:

| observations | curiosity | random |
|-------------:|----------:|-------:|
| 8  | 0.184 ± 0.041 | 0.184 ± 0.041 |
| 16 | 0.428 ± 0.086 | 0.287 ± 0.098 |
| 24 | 0.569 ± 0.099 | 0.381 ± 0.090 |
| 32 | 0.591 ± 0.091 | 0.462 ± 0.068 |
| 48 | 0.644 ± 0.092 | 0.569 ± 0.092 |
| 64 | 0.675 ± 0.129 | 0.619 ± 0.095 |
| 80 | 0.713 ± 0.107 | 0.719 ± 0.116 |

Curiosity wins clearly at small budgets and the advantage disappears
by 80 observations (random catches up; neither reaches the 0.900 of
training on all 120). Active selection buys sample efficiency, not a
higher ceiling, at least here.

### 4. Learning without weight updates

Koi's question: can substantial learning happen with **no weight
rewriting at all**, using only state trajectories and rearrangement of
symbolic structure? Two zero-weight predictors, no readout trained:

- **Trajectory matching**: cosine nearest neighbors between the query's
  reservoir context state and stored episode states (same relation),
  voting with their observed objects. Held-out accuracy **0.975**
  (k=1; k=5 gives 0.875).
- **Symbolic peer analogy**: peers sharing a `type` object vote with
  their observed objects for the queried relation. Held-out accuracy
  **1.000** — but this is a hand-designed rule and `type` reveals the
  latent group, so it is close to reading the answer key's index.
- Combined (symbolic, else trajectory): **1.000**, vs trained batch
  readout 0.900 and chance 0.125.
- Harder control, no type triples observed (no peer rule, no group
  context): trajectory matching alone still gets **0.750**.

In this toy setting the hypothesis holds: dynamics + stored episodes
+ symbolic rearrangement match or beat the trained readout. Honest
caveats: memory moves from weights into stored episodes (every
episode state is kept and searched), the peer rule is hand-designed,
and the dataset's group structure is supplied and clean. Whether this
scales beyond a controlled task is exactly what is not shown.

## Run

```bash
pip install numpy pytest
python examples/demo.py
python examples/stage2_demo.py
python examples/benchmark_scale.py
python -m pytest tests/ -q   # 14 tests
```

## Honest limits

- Prototype only: no language understanding, no learned embeddings,
  no training of the substrate itself (fixed random dynamics, ridge
  readout only).
- Embeddings and the synthetic group structure are supplied, not
  discovered. Held-out success shows context+readout integration
  works on a controlled task, nothing more.
- Exact reversibility requires storing the entropy tape and the input
  sequence; tape size grows linearly in nodes × steps.
- Sparse coupling changes the dynamics versus the dense RCRC default;
  memory capacity / NARMA numbers from RCRC were measured dense at
  small scale and do not automatically transfer to 100k+ sparse nodes.
- Predictions are correlations from a readout; explanations are
  observed graph structure. Neither is a causal claim
  (`causal_claim=False` everywhere).

## License

GPL-3.0. The reservoir core is adapted from the author's
[reversible-chaos-reservoir-computer](https://github.com/zenoamo/reversible-chaos-reservoir-computer);
the graph layer follows the design of
[rcs-engine](https://github.com/zenoamo/rcs-engine).
