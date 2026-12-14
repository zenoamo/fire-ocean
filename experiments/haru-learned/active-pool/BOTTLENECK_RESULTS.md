# Bottleneck fixes: boundary forbidden + conditional over-firing

Local only, nothing pushed. Sealed held-out NOT read/run (Ultra Seal
budget preserved). Human confirmation simulated (boundary train +
template augmentation); livedoor audit single-judge (agent), labeled.

## Baseline reproduction (exact)
- both-silvers + chunker, boundary w=10: unseen 54/135 forb 0,
  hand 5/12 forb 1/28, boundary-test forb **1/30** mod 0.733.
- pool-only + chunker: unseen 55/135, hand **8/12**, boundary 3/30.
- Note: "54/135, 8/12, 1/30" was never one config; it conflates the two.

## 1. Boundary forbidden 1/30 -> 0
Selection without touching boundary-test: stratified 5-fold CV over
boundary-train (30) + unseen/hand dev. Boundary-test evaluated once
for the chosen config (plus once for an earlier rejected config).

Upweight/threshold sweep (Pareto, honest):
| config | CV forb | unseen | hand |
|---|---|---|---|
| prev_w1 bw10 thr0.6 (base) | 4/30 | 54/135 | 5/12 |
| prev_w1 bw80 | 2/30 | 52/135 | 4/12 |
| prev_w1 bw160 | 2/30 | 53/135 | 5/12 |
| prev_w1 bw10 thr0.99 | 0/30 | 46/135 | 4/12 |
| prev_w0.25 bw10 | 6/30 | 56/135 | 8/12 |
CV forbidden categories: fiction (3) + metaphor (1) at baseline.
**Upweight alone cannot reach CV 0 without recall loss** — the
remaining errors are fiction/metaphor frames the NB has too few
examples of, not a weighting problem.

Fix: simulated correction-stream augmentation — 480 template
sentences (fiction frames 夢の中で/映画の中で/小説では… + metaphor
copula), figurative label, upweight x20. Synthetic prior, disclosed.
Combined with prev-silver downweight 0.25 and conditional-FP
exclusion (below):

**Chosen: prev_w=0.25, boundary_w=10, aug x20, condFP-exclude**
- CV forbidden **0/30**, unseen **55/135** forb 0, hand **7/12**
  forb 1/28, boundary-test (once) **forbidden 0/30, modality 0.967**.
Recall not lost vs both-silvers baseline (54->55 unseen, 5->7 hand);
hand 8/12 (pool-only) not fully recovered — Pareto point, not all maxima.

## 2. News-style conditional cue over-firing
Teacher conditional silver: 1,426/3,168 (45%). Cue mix: と 684,
れば 249, たら 194, なら 171, 場合 128. Manual audit of 60 sampled
conditional-silver sentences (single judge): ~32/60 main clause is
not conditional. Categories: quotative と (と信じ/と予想/と言われ),
temporal と (していると/見せると), topic (というと/となると/みると),
lexical (のみならず/ならびに), quoted conditional, volitional
(うとする), discovery past (開けると…現れる), 今なら.
Pattern rules capture 248/1,426 conditional silver as FP-shaped.

Negative result first: relabeling FP rows as asserted/hearsay hard
negatives (x5) cut conditional prediction on held-out pattern-FP
0.773->0.598 but **destroyed recovery 54->36/135, hand 5->2/12** —
asserted training on cue-bearing text teaches assertion that the
hybrid cue gate then blocks (held_by_gate), and skews modality.
Correct treatment under a cue gate is **exclusion** from conditional
silver, not relabeling.

Exclusion effect (held-out livedoor slice: 6,000 non-pool sentences,
735 teacher-conditional, 132 pattern-FP; label = pattern rule,
disclosed circularity — patterns are lexical definitions, audit
above is the independent check):
- Model P(argmax=conditional) on pattern-FP: 0.773 -> **0.545**
  (chosen config; exclusion-only 0.568).
- On all teacher-conditional held-out: 0.784 -> 0.718 (true
  conditionals mostly retained).
- No regression: unseen/hand/boundary as above (exclusion-only:
  53/135, 5/12, CV forb 4 — same as baseline).

## Limits
- Boundary/hand slices small (30/40); ±1-2 = noise. CV selection
  among ~30 configs on dev slices = mild selection overfitting risk;
  boundary-test 0/30 is one draw, not proof of zero rate.
- Augmentation templates are a human prior targeted at known
  boundary categories (train categories only; test items unseen).
- Conditional FP labels: pattern rules + 60-sentence single-judge
  audit; remaining conditional silver still contains FP shapes the
  patterns miss (audit suggests ~half; patterns catch 248/1426).
- Hand forbidden remains 1/28 in all configs.

## Files
- `bottleneck_fix.py` baseline+sweep, `bottleneck_fix2.py`
  threshold+CV categories+audit sample, `bottleneck_fix3.py`
  augmentation+relabel (negative result), `bottleneck_fix5.py`
  final clean single-load run, `bottleneck_*.json` raw numbers.
  (`bottleneck_fix4.py` superseded: reload rng bug, denominators shifted.)
