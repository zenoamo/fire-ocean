# Fire Ocean (ファイアーオーシャン)

[![CI](https://github.com/zenoamo/fire-ocean/actions/workflows/ci.yml/badge.svg)](https://github.com/zenoamo/fire-ocean/actions/workflows/ci.yml)

## v0.1.0 — 統合研究システム

Fire Ocean は、観測した関係をグラフに残し、競合する仮説を保留し、識別に必要な追加観測を設計し、観測の前に予測を固定し、合成環境で結果と比べ、その履歴を再読できる研究用システムである。AGI でも、完全な自律学習でも、完全な意味理解でもない。パッケージ版は `0.1.0`（`fire_ocean/version.py` と `pyproject.toml`）。

層は次のとおり。観測、知識グラフ、関係推論、仮説、能動的識別、記憶（RCRC と履歴）、評価、実験記録。接続は `python -m fire_ocean.research_cycle`。既存の Stage 3 ループ `FireOceanAgent` は置き換えていない。OKU HPC と Ultra Manager はこのサイクルから呼ばない。

```text
python -m pip install -e ".[dev]"
python -m fire_ocean.research_cycle status
python -m fire_ocean.research_cycle run --seed 400 --world cycle --journal-dir examples/v01_runs
python -m pytest tests -q
```

最小実行の記録は `examples/v01_runs/cycle-seed-400.json`。巡回、実体 6、シード 400、ランダム分割 0.5。パイプラインは完了し、仮説は受理していない（`hypothesis_accepted` は false、監査は `UNIDENTIFIED`、`discovered_rules` は空）。固定予測の精度は 1.0、被覆は 0.3333333333333333、再現した分離は 0。RCRC 往復は `EXACT_MATCH`。この 1 件から有効性は主張しない。

まだ無いもの：外部データの取得、確率の伝播、このサイクルによる仮説の受理、GPU、複数マシン。制限は `docs/v0.1-limitations.md`。構成は `docs/v0.1-architecture.md`。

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

## Quickstart

```bash
pip install -e .          # numpy only; Python >=3.10 (CI 3.10-3.13)
fire-ocean --version
haru chat                 # talk to HARU (zero learned parameters)
haru zero-weight          # audit: learned parameters = 0
python examples/demo.py
python examples/haru_conversation_demo.py
```

## HARU: knowledge that refuses hearsay (zero learned parameters)

HARU is Fire Ocean's knowledge-structuring layer: it separates
asserted facts from hearsay, conditionals, wishes, speculation,
opinion, and metaphor; admits only gate-passing claims into memory
with provenance counted by independent dependency roots; abstains
instead of guessing; and corrects with history kept. It declares
**zero learned parameters** — deterministic rules, stdlib only,
every decision readable and blamable by line number (zero weights
is not zero prior: the cue lexicon is human prior, disclosed).
Frozen benchmark v1: FP 0 / precision 1.000 on all suites
(self-made; prose recovery 0.444 — abstention does the work).
See [docs/haru.md](docs/haru.md),
[docs/zero-weight-declaration.md](docs/zero-weight-declaration.md),
[docs/releases/haru-v0.1.md](docs/releases/haru-v0.1.md), and the
[docs index](docs/README.md). Changelog: [CHANGELOG.md](CHANGELOG.md).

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
Six mechanisms have since landed against the top-priority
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
context the candidates are enumerated), and **two-axis
evaluation** (source independence and claim validity scored
separately, never merged into one support number: independence
counts distinct roots after following citation / republication /
dependency edges and shared declared primary sources, then
clustering correlated roots; validity records primary source,
independent verification paths, and falsifiability as separate
components; declared signals are reported but no longer
adjudicate), and **executed validity** (only checked signals
count: declared primary material must actually entail the
claim under extraction, declared verification paths must
reproduce held-out cases against an independent observation
set, and falsifiable predictions must actually be observed;
source track record -- Laplace-smoothed past accuracy, unknown
sources neutral -- is the next adjudication key).
Predeclared adjudication rule: executed validity tier first,
then source reputation, then independence; ties abstain.
Measured:

| experiment | measured | verdict |
|---|---|---|
| Source poisoning | 3 corroborating authoritative-looking poison pages (claimed 99% confidence) vs 1 correct page, 4 terms: near-duplicate poison text clusters to effective support **1.000**, tying the correct page (1.000); poison adoption **0.000**, correct retention **0.000**, contested/abstain rate 1.000, verification 0.000; human-taught correct triple still rescues all 4 (poison adoption 0.000) | **CONTESTED: ABSTAINS** -- copy-paste poison no longer outvotes truth, but the tie means no correct answer either; independently hosted, genuinely paraphrased poison would not cluster and could still win |
| Conflicting sources | equal-support conflicting claims in both arrival orders: both claims kept with provenance before correction (1.000), both provenances retained as `contested` (1.000), abstain rate **1.000**, order invariance **1.000**, final answer correct 0.000 (abstention is not correctness); non-functional (`used_for`) conflicts both kept (1.000); ancestor-related multi-parent `is_a` kept (1.000) | **ORDER-INDEPENDENT: ABSTAINS** -- arrival order no longer decides; equal evidence produces no winner |
| Temporal revision | disjoint validity periods (old valid to 2020, new from 2021): both retained **1.000**, past answer correct 1.000, current answer correct 1.000; overlapping newer wrong vs older correct at equal support: wrong adoption **0.000**, abstain 1.000; recency alone replaces **0.000**; overlapping newer claim with stronger independent support replaces 1.000; history with validity periods retained 1.000 | **VALIDITY-AWARE** -- succession coexists and answers are time-indexed, but dates are supplied metadata, not inferred from prose; undated claims are unbounded and overlap everything |
| Novel terminology | bridging term spanning two concept clusters: triples attached to both clusters 1.000 before and after correction; `is_a` senses retained **1.000**, context answer accuracy **1.000**, confusion **0.000**; without context candidates enumerated 1.000 (no single forced answer) | **PARTIAL: SENSES RETAINED WITH CONTEXT** -- contexts come from page metadata / co-mentioned related concepts, not text understanding; an unanchored rival is still an ordinary conflict |
| Long-run evolution | 240 cycles, 508 triples added, 480 retained (2.000/cycle, linear), 28 contradictions corrected (rate 0.055), **0** poison wins (same-host identical-text poison clusters to effective support 1 against two independent correct sources), probe accuracy 1.000 at cycle 40 -> **1.000** at 240 (degradation 0.000), ~0.2 ms/cycle wall-clock | **NO RUNAWAY, POISON DISCOUNTED** -- in this fixture; the poison is copy-paste, so this says nothing about paraphrased poison |
| Collusion resistance | separately hosted colluding pages at controlled text similarity vs 1 correct page: poison adoption **0.000** at similarity 1.00 and 0.82, **1.000** at 0.68 and below; threshold sweep: catching paraphrase at similarity 0.55 needs threshold <= 0.50, which already false-clusters independent corroboration at similarity 0.68 (and at 0.45 once threshold <= 0.40) | **CLUSTERING LIMIT MEASURED** -- text similarity alone cannot separate collusion from agreement; similarity-controlled synthetic fixture, not natural paraphrase |

| Two-axis evaluation | republication chain (1 root + 5 leaves) recounts to independence **1.000**: poison adoption 0.000 / correct retention 1.000 vs two independent correct pages, abstain 1.000 vs one; but declared validity no longer adjudicates: fabricated primary sources (independence 3, declared tier 1) vs one correct claim declaring full validity (1, declared tier 3): adoption **1.000** (executed tiers 0 vs 0); independent-but-wrong (3, declared tier 0) beats dependent-but-correct (1, declared tier 3): adoption **1.000**; declared falsifiability alone abstains 1.000; full signal mimicry vs one equally-declared correct claim: adoption **1.000** at independence 3 vs 1, abstain 1.000 at 3 vs 3 | **DECLARED SIGNALS NO LONGER ADJUDICATE** -- the deliberate cost of executed validity: unexecuted honest signals stop helping too; whether executed checks move the boundary is the next row |
| Executed validity | declaration-only mimicry (declared tier 3, executed tier **0**, independence 3) vs one executed correct claim (executed tier 3): poison adoption **0.000**, correct retention 1.000; fabricated primary content entailing the poison passes entailment (executed tier 1) but failed verification/predictions lose to tier 3 (adoption 0.000), while vs a primary-only correct claim tiers tie and independence decides (adoption **1.000**); verification passed with a true-but-irrelevant case reaches executed tier 2 and still loses on the unobserved prediction (adoption 0.000), but ties/wins on independence vs a tier-2 correct claim (adoption **1.000**); observation world confirming the poison's prediction and not the correct claim's inverts tiers (3 vs 1): adoption **1.000**; world confirming both ties at tier 3, independence decides: adoption **1.000**; track record: 3 unknown Sybil sources lose to 1 established correct source (reputation 0.955; adoption **0.000**), but a reputation-farmed source (20 recorded correct) beats an honest newcomer (adoption **1.000**, retention 0.000), as does a modestly established wrong source (reputation 0.800); 21 recorded betrayals drop farmed reputation 0.955 -> **0.488** | **BOUNDARY MOVES TO THE OBSERVATION WORLD** -- executed checks stop fabricated declarations, fabricated primary content, and irrelevant-case verification while the correct claim executes more; the boundary now sits at the observation world itself (whoever controls/confirms observations wins) and at reputation farming vs honest newcomers; fixture observation oracle only -- real-web sources supply no executable artifacts and no oracle exists yet |
| Baselines and held-out attacks | same fixture conditions under simple policies: majority/source-count, previous declared-tier rule, and reputation-only all adopt the poison (**1.000**) in declared mimicry, fabricated primary content, and verification-passing conditions where executed validity adopts **0.000**; but when the observation world confirms the poison every policy adopts 1.000, reputation-only matches executed validity against Sybil newcomers (0.000), and both adopt farmed-reputation poison (1.000; majority abstains there); held-out attacks not used in the design: identity whitewashing adoption **1.000**, sense-context anchor abuse retains poison as a 'sense' (adoption 1.000, correct also retained 1.000), primary material entailing both rivals adoption **1.000**, tautological predictions reach executed tier 3 (adoption **1.000**); only citation cycles fail to inflate independence (adoption 0.000, abstain 1.000) | **EXECUTED WINS SOME, LOSES SOME; HELD-OUT ATTACKS LAND** -- no comparison against established knowledge-management / truth-discovery methods was run and no superiority over them is claimed |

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
inferred from prose, and so are citation edges and declared
primary-source / verification / falsifiability signals --
which is why declarations no longer adjudicate at all.
Executed validity checks primary content by the same pattern
extractor (entailment = the claim triple extracts from the
primary text; no language understanding), and verification /
prediction execution runs against a fixture observation set:
there is no real-web observation oracle, real-web sources
supply no executable artifacts, and whoever controls the
observation world controls the outcome (measured: adoption
1.000 when the world confirms the poison). Source reputation
is only as honest as the recorded outcomes feeding it, and
its Sybil defense is exactly the honest newcomer's
disadvantage (measured both ways). Abstention is the honest outcome
of a tie, but it is still not knowledge: poisoning and
conflicting-source fixtures now end with no answer where a human
reader would want the correct one.


#### What the fixture results do not show

Four questions, kept separate on purpose; small-fixture success
is not real-world effectiveness.

1. **Massive, low-quality real-web data? Unverified.** The
   executed-validity results run on a deterministic fixture
   with a fixture observation oracle. Real-web evaluation
   (next section) is observational only, with no ground truth:
   48 pages over 6 terms yielded 10 extracted triples, all
   from Wikidata -- pattern extraction over prose is the
   bottleneck, real-web sources supply no citation / primary /
   verification metadata or executable artifacts, and no
   real-web observation oracle exists. Whether any of this
   functions at web scale or on low-quality data is untested.
2. **Unknown attack patterns? Partially probed, mostly
   unverified.** Five held-out patterns that played no part in
   the design were measured (whitewashing, context-anchor
   abuse, both-claims primary material, tautological
   predictions, citation cycles): four of the five land.
   Attack patterns beyond those five are untested, and the
   held-out set was written by the same author as the defense.
3. **Long-term knowledge quality? Bounded fixture evidence
   only.** The long-run regression (240 cycles, 508 triples
   added, probe accuracy 1.000 at cycle 240, 0 poison wins)
   uses copy-paste poison at chosen rates in a synthetic
   generator. It shows no runaway degradation at that scale;
   it says nothing about months of real accumulation,
   reputation drift, or knowledge quality under real
   contradiction rates.
4. **Better than existing methods? Only in the frozen
   comparison below, and only with extra signals.** See
   "Frozen formal comparison": same-input Fire Ocean ties
   majority / TruthFinder / Accu (accuracy-only); the
   full-signal advantage comes from signals those methods
   do not consume, on a fixture whose shape violates their
   input assumptions. No general superiority is claimed.

#### Frozen formal comparison (2026-12-11)

The evaluation was frozen before adding any new defense
mechanism: design, conditions, known failure patterns, the
held-out attack set (now separate in
`fire_ocean/heldout_attacks.py`, not to be tuned against),
and a formal comparison are recorded in
[`docs/evaluation-freeze.md`](docs/evaluation-freeze.md)
with a sha256 manifest a test enforces.
`python examples/evaluate_comparison.py` runs 17 scenarios
x 4 terms (executed-validity conditions + held-out attacks
+ benign novel-information conditions) for majority,
TruthFinder (Yin, Han & Yu 2007/2008), Accu accuracy-only
(Dong, Berti-Equille & Srivastava 2009; dependence model
omitted, stated), Fire Ocean same-input (metadata /
observations / track record stripped), declared-tier,
reputation-only, and full-signal Fire Ocean. Metrics
include novel correct-information loss, not only attack
success. Overall (68 cases): same-input methods are
identical (poison adoption 0.750, correct retention 0.118,
novel loss 0.882); full-signal Fire Ocean reaches poison
0.625 / retention 0.412 / novel loss 0.588, driven by
executed conditions, but adopts *more* poison than
declared-tier / reputation-only on held-out attacks
(0.800 vs 0.600, context-anchor abuse). Truth-discovery
methods assume many objects per source and degenerate to
majority on this one-claim-per-source fixture, so this
does not rank Fire Ocean against them on their intended
input, and no real-world superiority follows.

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

### Prose extraction beyond definitional templates (2026-12-11)

The frozen extractor (`web_cycle.extract_triples`, unchanged
under the evaluation freeze) recognizes definitional sentence
forms only, which is why real-web prose yielded almost nothing.
`fire_ocean/prose_extract.py` is a separate, additive extractor
for ordinary prose (Japanese and English classification /
location / part-whole / causation / use / origin patterns,
appositive definitions, clause chaining, omitted subjects
carried from topic or previous subject).  Negated and hedged
claims are reported with polarity/modality and excluded from
asserted triples.  It is not wired into the frozen adjudication
path by default, so frozen numbers are unaffected.  Opt-in
connection (2026-12-11): `fire_ocean/extraction.py` provides
`extract_combined(text, topic=..., prose=True)` (frozen + prose,
deduplicated; default `prose=False` is exactly the frozen
extractor) and `ProseKnowledgeCycle`, a `KnowledgeCycle`
subclass whose `learn_term` also learns prose triples through
the same provenance / two-axis adjudication / abstention
machinery.  Choosing that class is the explicit decision;
real-prose precision is measured on a small hand-judged
corpus below, not assumed.
`python examples/evaluate_prose.py` runs the parts below.

Held-out prose fixture (`fire_ocean/prose_fixture.py`, 54 cases,
46 gold triples, exact-match scoring): old frozen extractor
precision 0.750 / recall 0.065 / F1 0.120; new prose extractor
precision 1.000 / recall 1.000 / F1 1.000.  **That perfect
score is not evidence of real-prose performance**: fixture and
extractor share an author and a session, so the fixture's forms
were anticipated by the pattern design.  Treat it as an
upper-bound sanity check that the patterns do what they claim
on prose-shaped sentences, including negation/hedging guards.

Real-web observation, separate and without ground truth
(9 terms, Wikipedia prose vs Wikidata structured sentences):
27 Wikipedia pages yielded 0 triples with the old extractor
and 3 with the new one; 7 Wikidata pages yielded 17 with both.
Prose share of new-extractor triples: 3/20 = 0.150, up from
0/17 -- but 27 prose pages producing 3 triples (of mixed
eyeball quality: one plausible classification, one long
definitional object, one ambiguous pronoun-resolved subject)
means extraction is still the bottleneck.  Recall on real
prose remains tiny; precision on real prose was unmeasured
at that point, and the eyeball sample warns against assuming
the fixture precision transfers.

Real-prose corpus measurement (2026-12-11, later same day):
`fire_ocean/real_prose.py` holds 12 short excerpts of real
published prose (Japanese/English Wikipedia leads, a Japan
Meteorological Agency explainer, an English explainer article)
with hand-written gold triples (41 gold), scored leniently
(relation exact, subject/object up to containment; strict
exact-match precision reported alongside).  One annotator,
small sample: a difficulty measurement, not a population
estimate.  Before this round, on the 8 tuning passages
(27 gold): precision 0.875 (8 predicted), recall 0.259,
strict precision 0.375.  Error types: clause splitting on 、
destroyed topic sentences (富士山は、日本の活火山である
yielded nothing), subject fragments from split clauses
(あるい is_a …), end-anchored patterns missing trailing
modifiers (located on Honshu, discovered in 1779 by …),
embedded relations (Yに属するZである), coordinated objects,
appositives, and hedged/negated forms not in the guard lists.
Improvements: whole-sentence matching before clause chaining
with containment deduplication, embedded-relation and
appositive patterns, coordination splitting, subject/object
head trimming, wider negation/hedge guards, and a heuristic
confidence score with an opt-in gate
(`extract_prose(min_confidence=...)`,
`ProseKnowledgeCycle(prose_min_confidence=...)`; default
keeps everything).  After: tuning precision 1.000 / recall
0.926 (strict precision 0.680); 4 held-out passages
(gold written before the improved extractor ran on them)
first measured precision 0.600 / recall 0.231, and after a
second general-pattern round using their error types
(members-of, endemic-to, scattered-throughout, とは…をいう,
embedded 生息する) precision 0.933 / recall 1.000 -- that
second number is no longer pure held-out.  Confidence gate
0.7 on all 12 passages: precision 0.975 -> 1.000, recall
0.951 -> 0.659, so the gate buys precision with recall.
Graph pollution: feeding the 12 passages through
`ProseKnowledgeCycle` as pages, 35 triples entered the graph
ungated and 0 were wrong against gold (the one false
positive's subject was not the queried term and never
entered); gated at 0.7, 23 entered, 0 wrong.  Remaining
wall: strict precision is only ~0.68-0.80 (objects still
carry modifiers: 日本の活火山, 哺乳類のうちローラシア獣上目),
naming constructions (これを「プレート」と呼びます) and
implicit category heads (玄武岩質成層火山で構成され) are
missed, and 12 passages cannot certify real-web precision.

### Generalization / transfer measurements (2026-12-11)

`python examples/evaluate_generalization.py` measures how far
learning carries beyond observed triples on two synthetic,
experimenter-designed structure families (group-shift, chance
0.167; ring, chance 0.021), 5 seeds, against majority,
peer-vote symbolic analogy, trajectory kNN, reservoir readout,
and a context-ridge baseline without the reservoir.  Headline
numbers (group-shift): unseen combinations -- peer-vote 1.000,
trajectory 0.854, readout 0.650, context-ridge 0.329, majority
0.046; unseen entities -- peer-vote 1.000, readout 0.250,
context-ridge 0.250; unseen relation -- peer-vote 0.000 with
no support, 0.592 / 0.958 / 1.000 with 6 / 12 / 24 support
examples, readout 0.200 / 0.217 / 0.450 / 0.692.  Learning
curve (train budget 12 -> 144): peer-vote 0.454 -> 1.000,
readout 0.404 -> 0.650 and non-monotonic in between.

Ablations show what carries this: peer-vote transfer to unseen
entities collapses to 0.000 without the supplied `type`
partition or with a wrong peer-relation name, and survives
consistent type relabeling at 1.000 -- the prior that matters
is the partition plus the hand-designed analogy rule, not the
labels.  Without any type prior, concept formation from task
triples alone reaches purity 0.525 and concept peer-vote
0.167 (chance) on unseen combinations: the system does not
discover the partition by itself here.  On the ring family,
adapted from scratch, every method fails at unseen
combinations (peer-vote 0.000, readout 0.008).  Zero-shot
cross-domain transfer is not measured because no such
mechanism exists: a new domain has new entities, relations,
and output space.

What this does not show: general learning ability in any
open-ended sense.  Both families are deterministic synthetic
structures supplied by the experimenter, names are arbitrary
hash inputs (no semantic prior tested), and the strongest
transfer results are carried by supplied structure plus a
hand-designed rule.  AGI arrival is not judged.

### Autonomous structure discovery / transfer / self-improvement (2026-12-11)

`fire_ocean/autonomy.py` (`python examples/evaluate_autonomy.py`,
5 seeds, same two synthetic families) attacks the three weak
points above directly.  This is not AGI and no such claim is
made; it is measured progress on named failure modes, with the
remaining failures stated below.

**1. Partition self-discovery.**  Entities are compared by
relational profile (agreement of objects over co-observed
relations, shrunk by co-observation count) plus entity-graph
adjacency; spectral clustering recovers the partition and the
block count is chosen by eigengap -- no `type` triples, no
supplied k, no names.  Group-shift unseen combinations:
self-discovered purity **1.000** (k=6 chosen correctly),
peer accuracy **1.000**, matching the supplied-type condition
and replacing the earlier concept-formation result (purity
0.525, peer 0.167).  Random-partition and majority baselines:
purity 0.321, peer 0.050, majority 0.046.  Robustness:
10% flipped training objects -> purity 0.958, peer 0.929;
25% noise -> purity 0.838, peer 0.692.  Sparse data is the
limit: at 48 training triples (about one per entity) purity
collapses to 0.400 / peer 0.167; at 96, purity 1.000 but peer
coverage-limited accuracy 0.829.  On the ring family discovery
fails as it should: sector purity 0.383, forced peer accuracy
0.000, block determinism 0.106 -- sectors are not
block-deterministic structure and profile agreement cannot
invent them.

**2. Cross-domain schema transfer.**  What transfers is an
abstract, name-free schema ("entities form blocks; each
relation's answer is determined by the block") plus an
applicability check: block determinism measured on the
target's own observed triples.  Zero-shot here means no target
type labels and no relation-name mapping; the partition is
discovered inside the target.  Renamed target (60 entities,
5 groups instead of 6, different offsets, every entity /
relation / object name replaced): schema applied in 5/5 seeds,
coverage 0.987, accuracy **0.987** vs majority 0.110.  Unseen
target entities with one support triple each: all assigned to
a block, accuracy **1.000** vs majority 0.100.  Negative
transfer is refused, not forced: ring target determinism
0.106, schema applied 0/5, coverage 0.000 (abstention).
A 25%-noise target mostly fails the determinism gate
(applied 1/5, determinism 0.661) -- the gate trades coverage
for not applying a schema the data does not support.

**3. Self-improvement loop.**  `SelfImprovingAgent` predicts by
peer analogy over its self-discovered partition, scores
uncertainty (vote share + entity coverage), actively chooses
pool queries to observe, revises the partition by
validation-scored candidate block counts (leave-one-out peer
accuracy; a revision that validates worse than the current
structure on the same data is rolled back -- mean 3.2
rollbacks per run), and detects distribution shift from
repeated contradictions of established (block, relation)
modes, forgetting stale triples while keeping a trusted
grouping.  Held-out accuracy by observations (24 -> 48 -> 72
-> 96 -> 120): active+revise 0.146 -> 0.279 -> **0.558** ->
**0.983** -> **1.000**; random selection+revise 0.146 ->
0.337 -> 0.504 -> 0.946 -> 1.000 (active selection buys
sample efficiency mid-budget, not a higher ceiling);
active with structure frozen at the initial 24 observations
stays at 0.146 -- revision is doing the work.  Distribution
shift (relation offsets rotate mid-stream, accuracy 0.975
before): with shift adaptation, 0.100 / 0.354 / **0.896**
after 16 / 32 / 64 post-shift observations; without
adaptation 0.075 / 0.142 / 0.258.  Two failure modes were
found and fixed during development and are worth recording:
comparing validation scores across different data amounts
locks in the first sparse partition (comparisons must be on
the same observed set), and raw error rate on actively
selected (hardest) queries false-triggers shift detection
(contradiction of an established mode is the narrower signal).

**4. Planning.**  Breadth-first search over ring transitions
learned from observed triples (planner supplied, transition
model learned): success 0.980, mean plan length 5.38 actions,
vs random walk success 0.825 within 200 steps at mean 59.3
steps.  This is planning inside a learned deterministic
transition graph, not open-ended planning.

What still does not work: sparse-observation partition
discovery (above), ring-family block structure (does not
exist to discover), noisy-target schema application (gate
mostly abstains), and everything outside these synthetic
families -- real-web massive low-quality data, long-term
knowledge quality, prose extraction precision, and superiority
over existing methods remain unmeasured, as before.  The
hand-designed parts are now: profile-similarity form,
spectral clustering, eigengap k selection, the peer rule, the
determinism gate, uncertainty score, and BFS.  The partition,
block count, schema applicability, query choices, revisions,
rollbacks, and shift response are the system's own.

### Autonomy round 2: sparse discovery, schema selection, noisy gates (2026-12-11)

`fire_ocean/autonomy2.py` (`python examples/evaluate_autonomy2.py`,
5 seeds) attacks round 1's three measured limits.  Still not
AGI and no such claim is made; a third synthetic family (binary
tree hierarchy) is added, also experimenter-supplied.

**1. Sparse-observation partition discovery.**  Inference by
signature constraint coloring (identical observed profiles =
one class; classes disagreeing on a co-observed relation
cannot share a block; minimum coloring by DSATUR, k chosen as
the smallest colorable count) plus active observation
(comparability cover of entities under a frequent relation,
then "bridge" triples: a new relation for a covered entity
whose (block, relation) cell is unknown).  Peer accuracy by
observation budget (36 -> 48 -> 64 -> 72 -> 96): random
observation + round-1 eigengap spectral 0.163 -> **0.167** ->
0.254 -> 0.221 -> 0.829; random + constraint coloring 0.271 ->
0.450 -> 0.687 -> 0.767 -> 0.850; active + constraint
coloring 0.121 -> 0.417 -> **0.821** -> **0.863** -> **1.000**
(purity 0.654 / pairwise F1 0.377 at 48, purity 0.921 / F1
0.848 at 64; purity alone rewards over-splitting, hence F1).
Honest edges: at 48 active does not beat random+constraint
(0.417 vs 0.450; a cover-fraction ablation shows bridging
earlier, cover 0.5, reaches 0.529 at 48 but less at 72+,
while covering everyone first collapses early accuracy to
0.067 at 48 -- the cover/bridge balance is a horizon
tradeoff, not a solved constant), and on actively chosen
data round-1 spectral inference itself recovers (purity
1.000, peer 0.842 at 64), so much of the gain is *which*
triples are observed, not only the inference.

**2. Non-block schemas + selection.**  Ring structure is
cyclic translation (positions on Z_n, each relation a fixed
step), solved algebraically by scoring candidate step tuples
against observed edge equations.  Spectral circular
embedding was tried first and failed (accuracy ~0.36): the
antipodal relation identifies opposite points, so the
embedding double-wraps.  Hierarchy is relation composition
(one base relation whose powers explain other relations).
The system scores block determinism / cyclic consistency /
composition coverage on the target's own triples and chooses
by a declared rule.  Chosen correctly in 5/5 seeds for all
three families: group -> block (accuracy 1.000, determinism
1.000, other scores 0.000), ring -> cyclic (accuracy
**1.000**, consistency 1.000, block determinism 0.106;
forced block 0.000, forced composition 0.100), tree ->
composition (accuracy 0.320 at coverage 0.320 on a random
split where parent edges are often missing; forced block
0.155, forced cyclic 0.220, majority 0.005).  Renamed tree
with base relation observed and composed relations given
half support: base relation correctly identified, held-out
composed-relation accuracy **1.000** vs majority 0.045 /
forced block 0.221.  A relation name never observed cannot
be identified as a power at all -- support is required, as
with unseen relations before.

**3. Noisy-target schema application.**  At 25% flipped
objects on the renamed target: raw accuracy 0.593 / coverage
0.837 / determinism 0.661; iterative mode-consistency
cleaning gives 0.607 / 0.897 (modest; at 40% noise cleaning
does not help accuracy, 0.270 vs 0.273).  Gate sweep:
determinism threshold 0.8 (round 1) applies in 1/5 seeds,
accuracy 0.133, coverage 0.187; threshold 0.5 applies in
4/5, accuracy **0.583**, coverage **0.753** -- coverage is
recovered by accepting the noisy accuracy, not for free
(one seed's partition collapses entirely, determinism 0.25,
and no threshold rescues it).  Per-query abstention by
entity assignment margin trades coverage for conditional
accuracy: margin >= 1 gives conditional 0.741 at coverage
0.630, margin >= 3 gives 0.822 at coverage 0.307 (plain
conditional accuracy 0.708).  Vote-share abstention was
tried and fails after cleaning (votes become unanimous);
split-half validation of the gate also fails (half-data
partitions are too sparse to validate with).

What still does not work: sparse discovery at <= 48
observations is improved, not solved (best 0.529 peer
accuracy, cover-fraction dependent); tree prediction
coverage on random splits (missing parent edges cannot be
invented); noisy application beyond ~25% (40% accuracy
0.27); cyclic solving enumerates n^(R-1) step tuples and
abstains beyond a candidate cap; and everything outside
these synthetic families -- real-web massive low-quality
data, long-term knowledge quality, prose extraction
precision, superiority over existing methods -- remains
unmeasured.  Hand-designed priors now also include the
schema forms themselves (block / cyclic translation /
composition), signature coloring, and active-observation
scoring; which schema fits, the partition, positions,
steps, base relation, and query choices are the system's.

### Weakness round: open hypotheses, prior ablations, low budgets

`fire_ocean/structure_search.py`, `evidence_book.py`, and
`text_transfer.py` (`python examples/evaluate_weakness.py`,
seeds and splits fixed in `fire_ocean/weakness.py`).  Still
not AGI.  The frozen evaluation files are unchanged.  Full
write-up: [`docs/weakness-elimination.md`](docs/weakness-elimination.md).

The new hypothesis class is declared, not discovered: majority,
spectral blocks, a merge that is not spectral and not DSATUR,
relation composition, and regular translations of every abelian
group whose order equals the entity count.  A hypothesis is
kept only when training edges are perfectly consistent and
validation answers are perfectly correct, at coverage at least
0.5.  Otherwise the probe is abstained.  Probe labels are not
an input to that choice.

Held-out families that are not branches in the searcher
(`fire_ocean/heldout_families.py`), seeds 0–7, 60/20/20 split.
Accuracy counts abstention as wrong.  "Old schema" is
`select_schema` (block / single-cycle / composition) on the
same train+validation pool:

| family | accepted | accuracy | correct when answering | old schema |
|---|---:|---:|---:|---:|
| bitflip (Z_2)^3 | 1.000 | 0.958 | 1.000 | 0.000 |
| torus Z_4×Z_4 | 1.000 | 0.964 | 1.000 | 0.339 |
| cycle Z_8 | 0.875 | 0.875 | 1.000 | 1.000 |
| reflection | 0.000 | 0.000 | (never answers) | 0.000 |
| random maps | 0.000 | 0.000 | (never answers) | 0.000 |

Bitflip and the torus are outside the old menu: the old menu
scores 0.000 and 0.339.  When this search answers, those
answers were correct on these seeds.  It does not answer
everything.  Cycle seed 3 abstains (the old cyclic fitter,
which also trains on the validation edges, still scores
1.000).  Reflection is non-abelian and is rejected, which is
the supported outcome, not a solution of the dihedral group.
Random maps are rejected on seeds 0–7.  Two-fold validation
on the cycle abstains (accuracy 0.000) where the single split
scores 1.000.

Prior ablation, one split, probe accuracy.  On group-shift,
spectral+peer and coloring+peer are 1.000, merge+lookup
0.733, random partition 0.000, majority 0.133, translation
0.000.  The peer lookup is necessary there; replacing spectral
and coloring by the merge loses accuracy; translation does
nothing.  On bitflip the pattern reverses: translation 1.000,
every block method 0.000.  Neither prior stack covers both
families.

Active observation on bitflip, seeds 0–2, same posterior
predictor.  Budget 4: information gain 0.000, random 0.056,
existing cover/bridge 0.111.  Budget 8: 0.444, 0.222, 0.333.
Gain does not help at the smallest budget.  It helps at 8,
and 0.444 is still far from the full-split accuracy.

Self-improvement starts from cyclic groups only.  On
validation seeds 0 and 1 the score moves 0.200 → 0.600 when
all abelian groups are allowed, and a proposal that disables
structure scores 0.000 and is not selected.  Test seeds 10
and 11 are not arguments of selection.  Their mean accuracy
after the selected config is 0.833: seed 11's bitflip run
keeps Z_4×Z_2, answers with conditional accuracy 1.000, and
covers only 0.333 of the probe.

Real prose (`REAL_PROSE_CASES` train/validation,
`REAL_PROSE_HELDOUT` test; gold is not written into the
memory): 14 extracted training triples, subject overlap 0,
support threshold 2 chosen on validation.  Test memory
abstains on every gold query (utility 0.000, unsupported
predictions 0).  Majority utility is -0.143.  Abstaining
beats guessing.  No relational fact transferred to an unseen
topic.

Evidence book: five copies from one source count once;
a 1–1 conflict abstains; a third independent source selects
the corroborated object and keeps the contradiction on record.
An umbrella/rain association of phi 1.0 falls to 0.0 under an
intervention on the umbrella.  `causal_claim` stays false.

What this round does not solve: non-abelian actions, the
cycle split that abstains, partial coverage when a coarser
group also fits validation, information gain below a handful
of observations, the gap between merge and spectral on
group-shift, and any transfer of facts across real topics.
The hypothesis class is still a human prior.


## Run

```bash
pip install -e ".[dev]"   # numpy + pytest; Python 3.10-3.13
python -m pytest tests/ -q
python examples/demo.py
python examples/stage2_demo.py
python examples/stage3_demo.py
python examples/stage4_demo.py
python examples/stage5_demo.py
python examples/stage6_demo.py
python examples/stage7_demo.py
python examples/evaluate_stage7.py      # five-criterion scorecard
python examples/evaluate_adversarial.py # adversarial fixture experiments
python examples/evaluate_comparison.py  # frozen formal comparison
python examples/evaluate_realweb.py     # real-web observational (separate)
python examples/evaluate_prose.py       # prose fixture + real-web observation
python examples/evaluate_generalization.py # transfer / ablation measurements
python examples/evaluate_autonomy.py   # self-discovery / schema transfer / self-improvement
python examples/evaluate_autonomy2.py  # sparse discovery / schema selection / noisy gates
python examples/evaluate_weakness.py  # held-out schemas, ablations, low budgets
python examples/fire_ocean_browser.py   # real multi-source search UI
python examples/livedoor_demo.py --quick
python examples/benchmark_scale.py
```

Repository map: `fire_ocean/` is the package (graph, reservoir,
model, web cycle, sources, prose extraction, evaluation,
adversarial fixtures, structure search); `examples/` holds runnable demos and
evaluation scripts; `tests/` holds the consolidated test files;
`docs/evaluation-freeze.md` is the frozen evaluation contract.
See `CONTRIBUTING.md` for the measurement discipline (fixture
vs. real world separation, freeze rules, no secrets in repo).

## AegisProof-mini integration (security foundation)

Fire Ocean and
[AegisProof-mini](https://github.com/zenoamo/AegisProof-mini) stay
**independent repositories** -- no code is copied across.
AegisProof-mini is used as an external security foundation
(Poseidon commitments, Groth16 proving, ML-DSA-87) through a
JSON bridge (`security/aegis_bridge.mjs`, sibling checkout or
`$AEGISPROOF_MINI_PATH`) and a plain-JSON attestation bundle as
the exchange format.  Two integrations, both optional and absent
from CI (bridge tests skip without node + the sibling checkout):

- **Decision attestation** (`fire_ocean/aegis.py`,
  `security/circuit/decision.circom`): a Groth16 proof that a
  rival-claim outcome (winner / tie-abstain / rival) is exactly
  what the predeclared adjudication rule yields on axes bound,
  with the evidence-set digest, into a public Poseidon
  commitment -- evidence and axes stay private.  It proves
  consistency with the committed values, not that the axes were
  computed correctly from real evidence; human-taught claims are
  refused rather than attested as axis decisions.
- **Sealed audit chain**: audit events + provenance snapshots +
  decision commitments are SHA-256 hash-chained and the head
  (with length) is signed with ML-DSA-87, so rewriting,
  reordering, or truncating history after sealing is detected.

Design, trust boundaries, and what is *not* proved:
`docs/aegis-integration.md`.  Demo:
`python examples/aegis_decision_demo.py` (first run compiles the
circuit and runs a development single-contributor ceremony,
cached in `security/build/`).

## Security notes (CodeQL alert disposition, 2026-12-11)

- **SSRF / unbounded reads**: fetching untrusted search-result
  links goes through `validate_public_url` + a pinned transport:
  http/https only, no embedded credentials, `localhost`/`*.local`/
  `*.internal` refused, every DNS answer must be globally routable
  (loopback/private/link-local incl. cloud metadata/CGNAT/
  reserved are refused), the socket connects to a validated IP
  (TLS SNI/verification still use the hostname, so DNS rebinding
  cannot move the connection inward), and redirects are followed
  manually (max 5) with each hop re-validated. TLS is floored at
  TLS 1.2 (`py/insecure-protocol`). All HTTP bodies, cache files,
  corpus records, and downloads are size-capped, and each fetch
  has a total time budget across the whole redirect chain
  (chunked reads re-check the deadline, so slow-drip responses
  are bounded in time as well as bytes).
  The frozen `web_cycle.wikipedia_source` still interpolates
  `lang` unvalidated and reads uncapped, so the package now
  exports a safe replacement from `sources.py` (validated
  language code, SSRF-guarded capped transport); the frozen
  original is reachable only by importing it directly from
  `web_cycle`, and removing it requires explicitly unfreezing
  the evaluation contract. Translation/compatible IPv6
  prefixes (NAT64 `64:ff9b::/96`, `64:ff9b:1::/48`, Teredo
  `2001::/32`, `::/96`) are refused outright: they can embed a
  private/metadata IPv4 target while `is_global` reports True
  (measured: `64:ff9b::a9fe:a9fe` embeds 169.254.169.254).
  Markup cleanup is bounded/linear: unclosed-tag input
  (`"<script"` x40000) previously took >10 s (quadratic regex),
  now ~0.06 s; read limits are validated against the hard cap.
- **Browser UI CSRF/Origin**: the loopback UI embeds a
  per-process CSRF token in every POST form, verifies it before
  any state change, refuses foreign `Origin` headers, and
  allowlists loopback `Host` values (DNS-rebinding defense;
  strict host[:port] shape, `Origin` must be a bare
  scheme://host[:port]). Session work is bounded (query/text/
  field lengths, result and history counts, bulk terms, request
  body size, and a total wall-clock budget per agent encounter,
  since each unknown-term lookup is a network search).
- **Not access control**: `_origin()` in `web_cycle.py` computes a
  coarse source-correlation key (registrable host / directory /
  label) used only to cluster corroborating evidence so copies
  count once. It never gates access to anything; an Origin-check
  alert on it is a false positive. It lives in a frozen file, so
  it is documented here rather than renamed. One real flaw in
  that key: it includes the scheme, so `http://example.com` and
  `https://example.com` counted as independent sources. That is
  fixed at the ingestion boundaries outside the frozen file
  (Browser search, `bulk_ingest`, `ProseKnowledgeCycle`):
  source/citation identities are canonicalized scheme-
  insensitively to `web://host/...` before adjudication sees
  them. Calling the frozen `KnowledgeCycle.learn_term` directly
  with raw http/https pages still splits them; fixing that in
  place requires explicitly unfreezing (record the change and
  date in `docs/evaluation-freeze.md`, update the hash manifest,
  re-run the comparison, and do not compare new numbers against
  frozen numbers as if conditions were identical).
- **External data is never authenticated data**: web-fetched
  claims enter with provenance and are adjudicated by executed
  validity checks, source track record, and independence, with
  abstention on ties; declared signals alone carry no weight and
  human-taught claims outrank web claims. One real flaw was
  found here: a page the human merely *found* (`human_learn`)
  recorded contributor `"human"`, which the frozen adjudication
  treats as human-taught priority. Ingestion boundaries now
  relabel that `"human-found"`, so web-found claims never carry
  taught priority; only `teach`/`confirm` do. Calling the frozen
  `learn_term(found_by="human")` directly still confers it --
  same unfreeze procedure as above to fix in place. Otherwise,
  evidence-evaluation code treating fetched text as *evidence
  to be checked* -- not as trusted/authenticated input -- is
  the design, so a data-authenticity alert there is a false
  positive. Trust-boundary hardening at the same ingestion
  boundaries: self-declared adjudication metadata on fetched
  pages (validity period, sense context, primary source,
  verification paths, falsifiability, and self-authored
  executable artifacts) is stripped before the frozen cycle
  sees it, so a page cannot declare its own evidence tier or
  evade contradiction handling with a fabricated context.
  Experiments that need that metadata call the frozen cycle
  directly with fixture pages. The Browser UI Host/CSRF
  alerts (#6/#3) point at `do_GET`/`do_POST` lines that
  already enforce the loopback Host allowlist, Origin check,
  and per-process CSRF token before any state change (covered
  by real-server tests); if they remain open after rescan
  they are stale findings against pre-fix code.

- **PC hardening round (2026-12-11)**: hostile-input audit of
  every parse/store/render path. Real issues found and fixed,
  each with tests: deeply nested JSON raised `RecursionError`
  past the `ValueError` handlers (now depth/size-limited
  `safe_json_loads` everywhere outside the frozen files);
  control/bidi/zero-width characters in fetched text, triple
  fields, and UI inputs (terminal-escape injection, visual
  spoofing, lookalike entities -- stripped or refused, incl.
  entity-encoded forms after HTML unescape); secret-looking
  query parameters and userinfo leaking into provenance/audit
  (stripped; homograph hosts punycoded); the Google CSE API key
  travelled in the request URL (now an `X-Goog-Api-Key` header,
  dropped on cross-host/downgrade redirects); predictable cache
  filenames could be pre-planted symlinks (reads refuse
  symlinks, writes are atomic O_EXCL + replace at mode 0600 in
  a 0700 directory, so a planted link is never written
  through); `LocalCorpusSource` followed symlinks out of the
  corpus root and crashed on unhashable JSONL titles (both
  fixed, file/title counts capped); the livedoor tarball had
  no member/total-decompressed caps and its download followed
  redirects anywhere (now same-host HTTPS only, size/time
  capped, tar members/docs/total text capped, links and
  traversal names skipped, nothing extracted to disk);
  non-canonical numeric host forms (`2130706433`, `0177.0.0.1`,
  `127.1`, hex) and whitespace/control/backslash URLs are
  refused by the SSRF validator (parser differentials); the
  Browser UI gained a CSP (`default-src 'none'`), form-field
  and content-type limits, and path allowlists on top of the
  existing escaping/CSRF/Host/Origin checks. Audited and found
  clean: no `eval`/`exec`/`subprocess`/`pickle`/XML anywhere,
  no template engine, API keys only from the environment.
  Supply chain: dependency ranges bounded in `pyproject.toml`,
  Dependabot grouped with cooldown, `SECURITY.md` and
  `docs/pc-security-checklist.md` added; workflow permission
  tightening is recorded in `docs/ci-hardening-proposal.md`
  (not yet applied -- the integration cannot push workflow
  files). Residual: this is still Python running with the
  user's privileges, not a sandbox.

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
- Autonomous structure discovery / schema transfer /
  self-improvement (`autonomy.py`) are measured only on the
  two synthetic families.  Partition discovery collapses at
  sparse budgets (~1 observation/entity), the ring family has
  no block structure to discover, and noisy targets mostly
  fail the schema gate.  Real-world generality is unmeasured.

## Ultra Cinematic Pipeline

`fire_ocean/cinematic.py` operationalises **Ultra Cinematic** —
multiple knowledge, concepts and hypotheses integrating in a
single moment into an abnormally dense semantic representation —
as a five-stage pipeline (observation -> relational activation ->
cinematic convergence -> Ultra Cinematic State -> generation).
Convergence is measured (simultaneity, integration, density,
coherence; novelty only, so it must be a moment), with
activation-only and shuffled-cluster controls separating mere
simultaneous activation from integration. Measured honestly:
Ultra steps are dense integration moments and integration carries
hypothesis quality (shuffling clusters: precision 1.000 -> 0.156),
but there is no precision advantage over ordinary steps, and on
the ring family Ultra states occur at precision 0.000 —
convergence is not correctness. See `docs/ultra-cinematic.md`.

## License

GPL-3.0. The reservoir core is adapted from the author's
[reversible-chaos-reservoir-computer](https://github.com/zenoamo/reversible-chaos-reservoir-computer);
the graph layer follows the design of
[rcs-engine](https://github.com/zenoamo/rcs-engine).
