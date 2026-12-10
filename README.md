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

## Run

```bash
pip install numpy pytest
python examples/demo.py
python examples/benchmark_scale.py
python -m pytest tests/ -q   # 6 tests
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
