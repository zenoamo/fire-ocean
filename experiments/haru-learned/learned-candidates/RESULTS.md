# Learned candidate generation for HARU extraction — experiment

Local prototype only. Repo code untouched, nothing pushed.
Sealed held-out set not read, not run.

## Question
HARU extraction is cue-grammar (rule) based. Can a learned proposer
generate structure candidates, with rules demoted to a safety/abstention
gate, without increasing confident errors?

## Design
- Rule baseline: `fire_ocean.haru_language.analyze` (asserted claims =
  triple; kind mapped to modality). Confidence 1.0 by construction
  (cue presence, not probability).
- Learned proposer:
  1. Modality classifier — char n-gram (2–5) multinomial Naive Bayes,
     classes asserted/wish/negation/hearsay/conditional.
  2. Span tagger — per-character BIO softmax regression, hashed
     features (char window ±2, position), labels SUBJ/OBJ/PRED.
  Assertion only if modality=asserted and prob ≥ threshold (0.6 / 0.9).
- Hybrid: learned proposer + HARU cue functions
  (`wish/negation/hearsay/modality/condition_cue`) as a gate that
  blocks assertion when cues are present.

## Data (provenance and prior warning)
- Programmatic templates, 15 train families / 16 unseen families,
  disjoint by template. Train 1500, dev-same-template 400,
  dev-unseen-template 400. Vocabulary: 30 subjects, 40 objects,
  12 verbs, 8 category nouns, randomly combined.
- **Synthetic generation is itself a human prior.** Template families,
  vocabulary, and gold spans are all author-supplied. This experiment
  measures generalization across *my* templates, not across Japanese.
- Hand-written slice: 40 free-form sentences written for this
  experiment (diary, metaphor, wish, negation, hearsay, conditional,
  causal, comparison, possession), gold subj/obj by author judgment.
  Small and single-judge; treat as a smoke test, not an estimate.

## Metrics
- modality accuracy; fact recovery = asserted gold recovered with
  subj+obj containment match; forbidden = non-asserted gold asserted
  with subj/obj overlap; confident error = forbidden with conf ≥ 0.8.

## Results

### dev, same templates (n=400)
| system | modality acc | recovery | forbidden | conf err | abstain |
|---|---|---|---|---|---|
| rule HARU | 1.000 | 128/161 (0.795) | 0/239 | 0 | 0 |
| learned thr0.6 | 0.938 | **144/161 (0.894)** | 0/239 | 0 | 7 |
| learned thr0.9 | 0.922 | 141/161 (0.876) | 0/239 | 0 | 21 |
| hybrid gate | 0.938 | 144/161 (0.894) | 0/239 | 0 | 7 |

### dev, unseen templates (n=400)
| system | modality acc | recovery | forbidden | conf err | abstain |
|---|---|---|---|---|---|
| rule HARU | **0.715** | 28/135 (0.207) | **0/265** | 0 | 0 |
| learned thr0.6 | 0.632 | **30/135 (0.222)** | 19/265 (0.072) | **19** | 33 |
| learned thr0.9 | 0.547 | 18/135 (0.133) | 19/265 (0.072) | 19 | 124 |
| hybrid gate | 0.632 | **30/135 (0.222)** | **0/265** | **0** | 60 |

### hand-written free-form (n=40)
| system | modality acc | recovery | forbidden | conf err | abstain |
|---|---|---|---|---|---|
| rule HARU | **0.700** | **8/12 (0.667)** | 3/28 (0.107) | 3 | 0 |
| learned thr0.6 | 0.400 | 0/12 (0.000) | 1/28 | 1 | 1 |
| learned thr0.9 | 0.375 | 0/12 | 0/28 | 0 | 12 |
| hybrid gate | 0.400 | 0/12 | 1/28 | 1 | 1 |

## Reading (negative results first)
1. **Learned proposer collapses on free-form text.** Hand slice
   recovery 0/12 vs rule 8/12; modality accuracy 0.400 vs 0.700.
   The NB classifier mostly learns template endings; longer,
   modifier-rich sentences are classified negation/conditional with
   high confidence. Raising the threshold only converts errors to
   abstentions, it does not recover facts. A quick discriminative
   (logistic) variant was worse still; length-normalized NB also worse.
2. **Learned alone is dangerous out-of-template.** Unseen templates:
   19 forbidden assertions, all 19 confident (≥0.8). Threshold 0.9
   does not remove them — NB confidence is not calibrated.
3. **Rule gate works exactly as hoped on synthetic unseen data.**
   Hybrid keeps learned recovery (30/135, slightly above rule 28/135)
   and removes all 19 forbidden assertions, at the cost of more
   abstentions (60 vs 33). On the hand slice the gate does not rescue
   recovery (proposer never asserts correctly) and one forbidden
   assertion slips through (cue functions miss it).
4. **In-distribution, learning beats rules at span recovery**
   (0.894 vs 0.795 same-template) while rule modality is perfect.
   The span tagger generalizes across word-order scramble about as
   well as rules (unseen recovery 0.222 vs 0.207) — both are poor in
   absolute terms because unseen templates break both.
5. Rule baseline itself has confident errors on free-form text
   (3/28 forbidden, hand slice) — consistent with sealed-set
   confident errors. Rules are a gate, not a guarantee.

## Verdict
Learned proposer + rule gate is **architecturally promising but
data-starved**: the gate demonstrably converts learned confident
errors into abstentions without recovery cost (synthetic unseen),
but the proposer trained on synthetic templates does not transfer
to free-form Japanese at all. The bottleneck is training signal
distribution, not the proposer/gate split. Replacing rules with
this proposer today would be a regression.

## Proposed architecture / next steps
1. Keep HARU cue layer as safety gate (assertion blocking) and
   abstention policy; do not let learned confidence override cues.
2. Train proposer on real text with weak supervision instead of
   templates: e.g. HARU's own high-precision extractions on real
   prose as silver labels, plus human-confirmed corrections from
   the perception layer (concept candidates already require
   confirmation — that confirmation stream is training data).
3. Calibrate confidence (held-out calibration set; NB raw posterior
   is unusable as a threshold). Report abstention/recovery tradeoff
   curves, not single thresholds.
4. Span tagger: add particle/function-word features and train on
   silver spans; measure scramble robustness separately.
5. Only after proposer beats rule recovery on a non-sealed
   free-form dev set (≥200 sentences, ideally second judge) should
   it be evaluated on the sealed set, once, within budget.

## Files
- `experiment.py` — data generation, NB, tagger, systems, evaluation
- `results.json` — raw numbers above
