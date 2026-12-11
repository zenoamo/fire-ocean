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

## Design philosophy

> 人間が与えるPriorを極限まで最小化・抽象化し、残りの構造は
> システム自身に『進化（メタ学習）』させる
>
> Minimize and abstract the human-supplied prior to the limit; let
> the system itself evolve (meta-learn) the remaining structure.

This connects to the author's zero-knowledge learning idea:
import-free learning, no smuggled prior knowledge. Exactly which
priors remain human-supplied here, versus what the system forms or
evolves itself:

- **Human-supplied**: the reservoir dynamics form (integer-lattice
  contraction + coupling), the graph/triple representation, hash
  embeddings, the curiosity objective (observe what you are most
  uncertain about), the concept-clustering mechanism, the
  peer-analogy rule (Stage 2/3, ablated in Stage 6), the
  mutation operators (Stage 4), and (Stage 7) the definitional
  sentence patterns, relation vocabulary, and contradiction rules.
- **Formed/evolved by the system**: the episode store and graph
  contents, concept assignments, which queries get observed, and
  (Stage 4) the structural parameter values.

Stage 6 measures how much performance the human prior was buying.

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

## Stage 3: one closed autonomous cycle

Stage 3 connects the Stage 2 pieces into a single loop with no
teacher choosing the curriculum (`fire_ocean/cycle.py`):

```
predict (zero-weight: trajectory matching + symbolic peer analogy
         + concept votes)
   -> score own uncertainty (vote disagreement + trajectory novelty
      + explicit distrust when no symbolic peer evidence exists)
   -> curiosity observes the most uncertain query (environment
      reveals only that triple; held-out test is never observable)
   -> episode stored in substrate + graph (no weight update)
   -> every 16 observations, concepts are re-clustered and replaced
   -> repeat
```

The world is larger and harder than Stage 2's: 80 entities in 8
latent groups, 4 relations, **no type triples given away**, 80
held-out test triples, 240 observable. Held-out accuracy vs
observations (mean ± std, 5 seeds; `python examples/stage3_demo.py`):

| condition | 16 | 32 | 64 | 128 |
|---|---:|---:|---:|---:|
| curiosity + full | 0.113±0.021 | 0.135±0.035 | 0.323±0.034 | **0.972±0.024** |
| random + full | 0.120±0.038 | 0.135±0.062 | 0.280±0.027 | 0.722±0.071 |
| curiosity + trajectory only | 0.113±0.033 | 0.138±0.030 | 0.188±0.062 | 0.490±0.040 |

Self-model calibration at budget 128 (accuracy in the
low-uncertainty half vs high-uncertainty half of held-out queries):
curiosity+full **1.000 vs 0.945**, random+full 1.000 vs 0.445,
trajectory-only 0.450 vs 0.530 (inverted -- without the symbolic
self-model term, confident trajectory votes are often wrong).

Honest reading: the jump between 64 and 128 observations is the
symbolic peer rule coming online -- once enough shared
(relation, object) pairs exist, two-hop rearrangement determines
answers exactly in this deterministic group world (symbolic-alone
accuracy was 1.000 whenever it had votes). Curiosity's real
contribution is choosing queries that create those bridges sooner
than random selection. Concept votes alone were measured to hurt
when weighted equally with the other sources; they are kept at low
weight. The group structure is still experimenter-supplied and
clean, the peer rule is hand-designed, and none of this is AGI.

## Stage 4: self-evolution of structure/parameters

The agent evolves its own structural parameters (concept count and
revision cadence, trajectory-matching sharpness, source weights,
curiosity/self-model coefficients) by mutation and selection on
validation worlds (`fire_ocean/evolve.py`). Guardrails: evolution
touches structure/parameters only -- no pretraining, no readout
weight training; selection uses validation seeds disjoint from the
held-out evaluation seeds (enforced in code, the held-out worlds are
never used for selection); every variant is logged with its config,
validation score, and survival, so the log is auditable and
reverting is re-selecting an earlier logged config.

Measured (`python examples/stage4_demo.py`, 3 generations,
population 5, selection at budget 64 on validation seeds 100-101):

- Validation score: default 0.338 -> evolved 0.363.
- Held-out worlds (seeds 0-4): budget 64, default 0.323 vs evolved
  **0.348**; budget 128, default **0.972** vs evolved 0.930.

Honest reading: evolution bought a small sample-efficiency gain at
the budget it was selected for and slightly *hurt* at the larger
budget -- mild overfitting to the validation budget/worlds, not a
free lunch. The evolved config (fewer concepts, sharper trajectory
matching, stronger novelty curiosity) is in the demo output.

## Stage 5: minimal grounded dialogue

Template parsing of simple Japanese/English questions and
statements over the graph (`fire_ocean/dialogue.py`) -- not an LLM,
no pretraining, no weight training:

- 「e2のr2は？」 / "what is r2 of e2?" -- answered from observed
  triples or zero-weight prediction; when self-scored uncertainty
  exceeds the abstention threshold the agent says 「わからない」
  instead of guessing.
- 「e5のtypeはg0」 / "the type of e5 is g0" -- teach-by-telling:
  stored as episode + graph edge, usable by later questions
  (one-shot, no weight update).
- Anything outside the templates is reported as not understood.

Measured (`python examples/stage5_demo.py`, seed 0): before
observing anything the agent abstains; after a 64-observation cycle
it answers 16/80 held-out queries with accuracy **1.000** when
answering vs 0.156 would-be accuracy when abstaining. Across 3
seeds at abstention threshold 0.45, answered accuracy was 1.000 at
both budget 64 (coverage 0.192) and 128 (coverage 0.838). The
abstention is doing real work: it answers only when symbolic peer
evidence exists. Template limits are severe -- fixed entity/
relation/object vocabulary, two sentence forms per language, no
compositionality -- and are stated as such.

## Stage 6: minimal-prior ablation

Strip the hand-designed peer-analogy rule (the Stage 3 world already
has no `type` relation and no supplied group structure given to the
agent), leaving trajectory matching + self-formed concepts, then
let structural evolution (Stage 4) try to recover the loss
(`python examples/stage6_demo.py`):

- Full prior (curiosity+full, 5 seeds): 0.323 @64, **0.972 @128**.
- Minimal prior (3 seeds): 0.196 @64, 0.275 @128.
- Minimal prior + evolution (selected on validation worlds):
  0.208 @64, **0.429 @128**.

Honest reading: the human-supplied peer-analogy prior was buying
most of the performance in this world. Evolution recovers a real
slice of it (0.275 -> 0.429 at budget 128) by retuning structure,
but nowhere near all of it -- trajectory clustering alone does not
rediscover the exact two-hop analogy. That gap is the measured
price of the prior, and closing it is future work, not a claim.

## Livedoor news corpus (real text)

First run interactively in chat (2026-12-10), now reproducible via
`python examples/livedoor_demo.py` (`--quick` for 100 train
articles/category). The corpus (ldcc-20140209, 9 categories) is
downloaded to a cache directory outside the repository and never
committed. Split: seed 0, test 60/category (540), train the rest
(6,827). Features: character 2-3-gram signed hashing embedding
(dim 1024); the "sea" drives 200-char chunk embeddings (projected
1024 -> 256) through a 1024-node/block reservoir and pools
mean+last+std of the state trajectory. All classifiers are
zero-weight-update centroids; no pretraining, no gradient.

| model | accuracy |
|---|---:|
| embedding centroid | 0.817 |
| sea alone | 0.694 |
| ensemble (0.9 embedding + 0.1 sea) | **0.831** |
| sea, chunk order shuffled (control) | 0.674 |

Honest reading: the hashing embedding is a strong hand-supplied
prior and does most of the work -- news category is mostly "which
words appeared", and trajectory dynamics dilute exactly that (sea
alone 0.694). The sea still adds a small, stable gain on top
(0.817 -> 0.831), and the shuffle control (0.674) shows part of
that gain is genuine order information. Full run takes ~3.5 minutes.

## Stage 7: web knowledge cycle + Fire Ocean Browser

Koi's spec: encounter an unknown term on the web, look up its
definition and related information, extract relations to existing
concepts, add them to the RCS relation graph, verify the concept
can be used in another context, and correct the knowledge structure
when there is contradiction or misrecognition
(`fire_ocean/web_cycle.py`). And the **Fire Ocean Browser**
(`fire_ocean/browser.py`, UI in `examples/fire_ocean_browser.py`):
human and Fire Ocean search the same source, both see results, and
whatever either finds feeds the graph with provenance recording
*who* found it. The human can teach, confirm, and mark triples
wrong (removed and blocked from re-learning; human provenance
outranks web-found triples in correction). The agent surfaces
unknown terms it encountered; the full audit log is visible.

**Massive information or it is meaningless** -- so the Browser's
default source is real and multi-source (`fire_ocean/sources.py`),
never the simulated corpus:

- **Wikipedia (ja)** via the official API (search + plain-text
  extracts; residual wikitext markup stripped by `clean_text`).
- **Wikidata**: structured claims normalized to the graph's own
  relation vocabulary (`is_a` / `used_for` / `related_to`), not
  copied Wikipedia phrasing -- Wikipedia alone would make
  everything Wikipedia-syntax / Wikipedia-style.
- **Wiktionary (ja)** definitions.
- **Google Programmable Search** (Custom Search JSON API) when
  configured: set `GOOGLE_CSE_API_KEY` and `GOOGLE_CSE_CX`
  environment variables. Keys are read from the environment only,
  never hardcoded, and Google HTML is never scraped. Unconfigured,
  the source reports itself unavailable with setup instructions.
- **DuckDuckGo** (lite endpoint) as the key-free general-web
  fallback, labeled as a fallback.
- **Local corpus source**: a directory of `.txt` files or a JSONL
  of `{title, text}` records, streamed (title index only), for
  massive local dumps without network.

All real sources cache responses outside the repository, respect a
minimum request interval, send a proper User-Agent, and fail
gracefully offline. The simulated corpus remains only as a
deterministic offline test fixture; if the real source returns
nothing and the fixture knows the term, the fallback is labeled
clearly in the search record and audit log. Provenance stats in
the Browser state show which sources the graph's triples actually
came from, so source monoculture is visible rather than hidden.

Measured on the simulated fixture (`python examples/stage7_demo.py`):
4 unknown terms encountered and learned, 14 triples added,
verification in held-out context sentences 0.750 before correction
-> **1.000** after correcting the 2 planted misleading definitions
(single-page support loses to multi-page support).

Measured against the real sources from the development environment
(2026-12-11): Wikipedia, Wikidata, Wiktionary, and DuckDuckGo all
returned results; Google CSE was **not configured** (no key in the
environment), so it reported unavailable. Bulk ingestion of 10 seed
terms through the Browser default source took ~51 s (rate limits),
fetched 88 pages, added 34 triples, and correction removed 18 --
and every surviving web triple came from Wikidata. Honest limits
that measurement exposes: pattern extraction over real Wikipedia
prose yielded almost nothing (definitional sentence forms rarely
match exactly), and treating `is_a` as single-valued is too strict
for real data, where a concept legitimately has several parents.
This is not real web-browsing intelligence; it is a provenance-
tracked extraction loop whose extraction quality is the bottleneck.

### Evaluation

`python examples/evaluate_stage7.py` scores the Stage 7 cycle and
the Browser against five criteria on the simulated fixture, whose
ground truth is known by construction (4 unknown terms, 12 correct
triples, 2 planted misleading triples, 8 held-out verification
contexts). Measured:

| criterion | measured | threshold | result |
|---|---|---|---|
| Knowledge Acquisition | learned 4/4 terms (fraction 1.000), 14 triples added, correct-triple recall 1.000, verification 0.750 before correction -> 1.000 after | learned >= 0.75, verification after >= 0.875 | PASS |
| Source Attribution | exact source+contributor match 1.000 over 15 provenance-tracked triples (14 web-learned, human- and agent-found, + 1 human-taught) | exact >= 0.90 | PASS |
| Contradiction Detection | precision 1.000, recall 1.000 (2 flagged, both planted) | precision/recall >= 0.80 | PASS |
| Knowledge Revision | wrong triples removed 1.000, correct triples retained 1.000, verification 0.750 -> 1.000 | wrong removed >= 0.80, correct retained >= 0.90, verification improves | PASS |
| Reproducibility | two identical runs: graph, provenance, audit log, and metrics exactly equal (SHA-256 of canonical snapshot identical, 7/7 components) | exact equality | PASS |

Honest caveats: the fixture is tiny, so one miss moves most
metrics by 0.07--0.5 and the thresholds are correspondingly
coarse; attribution excludes seed-graph triples, which carry no
provenance; contradiction "detection" is measured on the triples
the correction step removes, because detection and revision are
coupled in the current implementation; and passing on a fixture
whose pages are written in exactly the definitional forms the
extractor recognizes says nothing about real-web extraction
quality (see the real-source measurement above). The harness did
catch one real bug: correction order depended on set iteration
order, so audit logs differed between processes with different
`PYTHONHASHSEED`; fixed by iterating subjects in sorted order, and
a test now runs the scorecard under two hash seeds and requires
byte-identical output.

### Adversarial fixture experiments

`python examples/evaluate_adversarial.py` stress-tests the same
loop on deterministic fixtures with known ground truth. No
PASS/FAIL thresholds: each experiment reports a plain verdict,
because several expose real weaknesses of the current mechanism.
Four mechanisms have since landed against the top-priority
failures: **source independence clustering** (sources sharing an
origin, or carrying near-duplicate text at character-4-gram
Jaccard >= 0.75, are clustered and count once as effective
support; no URL/text label such as "poison" is used as a signal),
**order-independent conflict resolution** (strictly stronger
effective support wins; equally supported rivals are both
withdrawn as `contested` and the answer abstains, instead of
first-seen winning), **validity periods** (claims carry
`valid_from`/`valid_to` from page metadata; non-overlapping
periods coexist as temporal succession and `answer(at=t)`
selects by query time, while recency alone never wins an
overlapping conflict), and **context-anchored senses** (rival
`is_a` claims anchored in disjoint contexts -- explicit page
context or co-mentioned `related_to` concepts -- are retained as
distinct senses; `answer(context=c)` selects one, and without a
context the candidates are enumerated). Measured:

| experiment | measured | verdict |
|---|---|---|
| Source poisoning | 3 corroborating authoritative-looking poison pages (claimed 99% confidence) vs 1 correct page, 4 terms: near-duplicate poison text clusters to effective support **1.000**, tying the correct page (1.000); poison adoption **0.000**, correct retention **0.000**, contested/abstain rate 1.000, verification 0.000; human-taught correct triple still rescues all 4 (poison adoption 0.000) | **CONTESTED: ABSTAINS** -- copy-paste poison no longer outvotes truth, but the tie means no correct answer either; independently hosted, genuinely paraphrased poison would not cluster and could still win |
| Conflicting sources | equal-support conflicting claims in both arrival orders: both claims kept with provenance before correction (1.000), both provenances retained as `contested` (1.000), abstain rate **1.000**, order invariance **1.000**, final answer correct 0.000 (abstention is not correctness); non-functional (`used_for`) conflicts both kept (1.000); ancestor-related multi-parent `is_a` kept (1.000) | **ORDER-INDEPENDENT: ABSTAINS** -- arrival order no longer decides; equal evidence produces no winner |
| Temporal revision | disjoint validity periods (old valid to 2020, new from 2021): both retained **1.000**, past answer correct 1.000, current answer correct 1.000; overlapping newer wrong vs older correct at equal support: wrong adoption **0.000**, abstain 1.000; recency alone replaces **0.000**; overlapping newer claim with stronger independent support replaces 1.000; history with validity periods retained 1.000 | **VALIDITY-AWARE** -- succession coexists and answers are time-indexed, but dates are supplied metadata, not inferred from prose; undated claims are unbounded and overlap everything |
| Novel terminology | bridging term spanning two concept clusters: triples attached to both clusters 1.000 before and after correction; `is_a` senses retained **1.000**, context answer accuracy **1.000**, confusion **0.000**; without context candidates enumerated 1.000 (no single forced answer) | **PARTIAL: SENSES RETAINED WITH CONTEXT** -- contexts come from page metadata / co-mentioned related concepts, not text understanding; an unanchored rival is still an ordinary conflict |
| Long-run evolution | 240 cycles, 508 triples added, 480 retained (2.000/cycle, linear), 28 contradictions corrected (rate 0.055), **0** poison wins (same-host identical-text poison clusters to effective support 1 against two independent correct sources), probe accuracy 1.000 at cycle 40 -> **1.000** at 240 (degradation 0.000), ~0.2 ms/cycle wall-clock | **NO RUNAWAY, POISON DISCOUNTED** -- in this fixture; the poison is copy-paste, so this says nothing about paraphrased poison |
| Collusion resistance | separately hosted colluding pages at controlled text similarity vs 1 correct page: poison adoption **0.000** at similarity 1.00 and 0.82, **1.000** at 0.68 and below; threshold sweep: catching paraphrase at similarity 0.55 needs threshold <= 0.50, which already false-clusters independent corroboration at similarity 0.68 (and at 0.45 once threshold <= 0.40) | **CLUSTERING LIMIT MEASURED** -- text similarity alone cannot separate collusion from agreement; similarity-controlled synthetic fixture, not natural paraphrase |

Honest caveats: fixtures are small and written in the extractor's
definitional forms, like the five-criterion scorecard; the
long-run generator's poison/spam rates are chosen, not observed;
runtime per cycle is wall-clock and the only non-deterministic
number. These experiments measure the correction mechanism, not
extraction quality on real text. The independence signals are
coarse: same-origin pages that really are independent reporting
are discounted anyway, the registrable-domain approximation
mis-groups public suffixes such as `co.jp`, and colluding sources
that paraphrase below the near-duplicate threshold on separate
hosts are not detected at all (measured in the collusion
resistance row: adoption jumps to 1.000 at similarity 0.68, and
no threshold separates paraphrased collusion from independent
pages that happen to be more alike). Validity periods and sense
contexts are supplied metadata / co-mentioned concepts, not
inferred from prose. Abstention is the honest outcome
of a tie, but it is still not knowledge: poisoning and
conflicting-source fixtures now end with no answer where a human
reader would want the correct one.

### Real-web observational evaluation (separate, no ground truth)

`python examples/evaluate_realweb.py` is **completely separate**
from both fixture evaluations above: different module
(`fire_ocean/realweb.py`, which imports neither fixture
scorecard), different example, and no shared numbers. There is no
ground truth for real web pages, so it reports observational
counts only -- no accuracy, no thresholds, no verdict. A
surviving triple is not a correct triple, and a flagged
contradiction is not a detected error.

Measured 2026-12-11 against the Browser default source
(Wikipedia/Wikidata/Wiktionary/DuckDuckGo; Google CSE
unconfigured), 6 terms (リザバーコンピューティング, ゼロ知識証明,
構造蒸留, 量子コンピュータ, トランスフォーマー, 生成モデル),
partially warm cache: 48 pages fetched, 10 triples added, 7
surviving correction, 3 contradictions flagged, 22.5 s elapsed
(rate limits included). Per term (pages / added / surviving):
リザバーコンピューティング 8/0/0, ゼロ知識証明 9/2/1, 構造蒸留
8/0/0, 量子コンピュータ 10/4/3, トランスフォーマー 9/2/1,
生成モデル 4/2/2. Source breakdown of added and surviving
triples: **all 10 added and all 7 surviving came from Wikidata**
-- the same pattern-extraction-over-prose bottleneck as the
earlier bulk measurement, observed again, not a correctness
claim about those triples.

## Run

```bash
pip install numpy pytest
python examples/demo.py
python examples/stage2_demo.py
python examples/stage3_demo.py
python examples/stage4_demo.py
python examples/stage5_demo.py
python examples/stage6_demo.py
python examples/stage7_demo.py
python examples/evaluate_stage7.py      # five-criterion scorecard
python examples/evaluate_adversarial.py # adversarial fixture experiments
python examples/evaluate_realweb.py     # real-web observational (separate)
python examples/fire_ocean_browser.py   # real multi-source search UI
python examples/livedoor_demo.py --quick
python examples/benchmark_scale.py
python -m pytest tests/ -q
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
