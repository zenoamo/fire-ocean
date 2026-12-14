# Two-stage training: HARU silver labels + hard-negative correction

Local prototype only. Repo code untouched, nothing pushed.
Sealed held-out set not read, not run.

## Question
User-proposed pipeline: (1) HARU high-precision extraction as Silver
Labels for volume/diversity, (2) human-confirmation stream correcting
boundary cases (Hard Negatives). Does it fix the learned proposer's
free-form collapse (previous experiment: hand recovery 0/12, unseen
forbidden 19) without killing recovery?

## Design
- Proposer unchanged from previous experiment: char n-gram NB modality
  (now uniform prior, zero-doc classes excluded, +figurative class) +
  per-character BIO span softmax. Hybrid = proposer + HARU cue gate.
- **Stage 1 silver.** Teacher = `fire_ocean.haru_language.analyze`.
  Keep asserted claims with subj+obj, no cues, length/charset filters
  as positives; cue-backed negated/reported/uncertain/conditional
  claims as silver negatives; teacher abstentions discarded.
  Sources:
  - Real local Japanese: repo docs (fire-ocean-haru-dev,
    project-episteme, rcs-engine markdown) + real_prose/prose_fixture
    sentences. 332 sentences -> 143 silver (asserted 40, negation 90,
    conditional 13; teacher abstained/discarded 189). No livedoor
    cache locally; web fetch of public-domain text returned only an
    excerpt, so real volume is small and technical-register.
  - Synthetic-diverse: 2,500 programmatic sentences (25 people,
    25 things, places/times/adverbials, varied endings/modalities).
    -> 2,090 silver (asserted 883, negation 475, hearsay 321,
    conditional 261, wish 150). Gold used ONLY to audit silver:
    asserted precision 1.000 (883/883); wish->hearsay confusion
    87 cases (reported wish 「〜たいと言っていた」 labeled hearsay
    by teacher). **Synthetic generation is still a human prior.**
- **Stage 2 correction (SIMULATED human stream, labeled as such).**
  60 new hand-written boundary sentences (metaphor w/o marker,
  subordinate wish, negation+concession, hearsay, conditional,
  quoted fiction; 10 each), stratified split 30 correction-train /
  30 held-out boundary-test. Test half never trained/tuned on.
  Hand-written 40 from previous experiment used only in variant e
  (its hand40 score is then in-sample, labeled).
  Correction upweight: NB x10, tagger x5.
- Variants: a template-only (prev baseline), b silver-real,
  c silver-all (real+synth), d c+boundary, e d+hand40,
  f silver+template, g f+boundary. Each learned + hybrid.
- Eval: unseen-template 400 (same slice as previous), hand40,
  boundary-test30. Metrics as previous + asserted-prediction count.

## Results (learned; hybrid identical except where noted)

### unseen-template (n=400)
| system | mod acc | recovery | forbidden | conf err | abstain |
|---|---|---|---|---|---|
| rule teacher | 0.715 | 28/135 | 0/265 | 0 | 0 |
| a template | 0.610 | 23/135 | 19/265 | 19 | 40 |
| a hybrid | 0.610 | 23/135 | **0/265** | 0 | 64 |
| b silver-real | 0.158 | 0/135 | 0/265 | 0 | 10 |
| c silver-all | 0.642 | **0/135** | **0/265** | 0 | 8 |
| d c+boundary | 0.662 | 0/135 | 0/265 | 0 | 18 |
| f silver+template | **0.802** | 0/135 | **0/265** | 0 | 12 |
| g f+boundary | **0.810** | 2/135 | 0/265 | 0 | 13 |

### hand-written free-form (n=40)
| system | mod acc | recovery | forbidden | conf err |
|---|---|---|---|---|
| rule teacher | 0.700 | 8/12 | 3/28 | 3 |
| a template | 0.400 | 0/12 | 1/28 | 0 |
| c silver-all | 0.400 | 0/12 | 0/28 | 0 |
| d c+boundary | 0.450 | 0/12 | 0/28 | 0 |
| e d+hand40 (in-sample) | 1.000 | 10/12 | 0/28 | 0 |
| f silver+template | 0.500 | 0/12 | 0/28 | 0 |
| g f+boundary | 0.475 | 0/12 | 0/28 | 0 |

### held-out boundary (n=30, all non-asserted gold)
| system | mod acc | forbidden | conf err | abstain |
|---|---|---|---|---|
| rule teacher | 0.333 | **8/30** | 8 | 0 |
| a template | 0.567 | 2/30 | 1 | 1 |
| c silver-all | 0.400 | 0/30 | 0 | 1 |
| d c+boundary | **0.733** | 0/30 | 0 | 1 |
| f silver+template | 0.567 | 0/30 | 0 | 5 |
| g f+boundary | **0.800** | 0/30 | 0 | 1 |

## Reading (negative results first)
1. **Silver volume/diversity does NOT improve free-form recovery;
   it destroys span recovery everywhere.** Silver variants recover
   0/135 unseen and 0/12 hand (template baseline 23/135, 0/12).
   Even silver+template (f) recovers 0/135. Diagnosis: c asserts
   57 unseen sentences but with wrong/missing subject spans
   (span-only oracle-modality recovery 16/135). Teacher only
   asserts easy は-topic/を-object patterns, so silver spans teach
   that narrow shape; が-subjects after adverbials and short
   colloquial sentences fall outside it. **Selection bias is the
   circularity**: high-precision silver = teacher's comfort zone,
   student inherits the blind spot as a span/modality prior.
2. **Silver does teach caution.** Forbidden assertions go 19->0 on
   unseen *without* the rule gate (c/f/g), modality accuracy rises
   0.610->0.802 (f). But it is caution by near-non-assertion on
   free-form (c asserted-preds: hand 0/40, boundary 0/30), not
   discrimination. Recovery/forbidden tradeoff moved, not solved.
3. **Hard-negative correction works on its own axis.** Boundary
   modality accuracy 0.400 (c) -> 0.733 (d), 0.567 (f) -> 0.800 (g),
   forbidden stays 0, on the held-out half. It does not restore
   recovery (all correction examples are non-asserted; a real
   confirmation stream must also supply confirmed positives).
4. **Teacher blind spots are real and measurable.** Teacher itself:
   boundary forbidden 8/30, modality 0.333 (metaphor/fiction
   asserted literally). Silver asserted precision was 1.000 on
   synthetic audit only because synthetic asserted sentences are
   teacher-easy; wish->hearsay silver mislabeling (87) shows label
   noise the student absorbs. Student same-call-as-teacher on
   teacher-wrong boundary items was low (0-1/20) mainly because
   students rarely assert there at all — absence of imitation is
   not correction.
5. Silver-real alone (b) is useless at this scale: 143 labels,
   technical register, modality 0.158 unseen. Real-text volume is
   the binding constraint; 332 local sentences is not a corpus.
6. Variant e hand40 10/12 is memorization of the correction set,
   not transfer; g (never trained on hand40) still 0/12.

## Verdict
The two-stage shape is half-validated: **hard-negative correction
generalizes to held-out boundary cases** (modality +0.23-0.33,
forbidden 0), and silver labels suppress forbidden assertions.
But **silver as implemented trades recovery for caution** — the
student learns where the teacher is comfortable, not how to extract
beyond it. As a replacement training signal it is currently a
regression on recovery vs template training, and far below the
rule teacher's own recovery (28/135, 8/12).

## Next steps
1. Real corpus first: livedoor/Wikipedia-ja/Aozora at 10k+ sentences
   (local cache or licensed download), not 332 doc sentences.
   Silver-real cannot be judged until volume/register exist.
2. Fix silver selection bias: keep teacher-abstained sentences as
   unlabeled pool for active learning; send exactly those to the
   human-confirmation stream (confirmed positives included).
   Correction stream = boundary negatives + hard positives.
3. Decouple span training from silver spans (long は-phrases poison
   the tagger): train spans on confirmed/template spans, modality
   on silver; measure separately.
4. Silver label-noise handling: wish/hearsay reported-speech
   confusion needs a label policy before scaling.
5. Keep rule gate; hybrid never hurt and still zeroes template
   forbidden (19->0).

## Files
- `pipeline.py` — silver generation, boundary set, variants, eval
- `results.json` — raw numbers incl. asserted-pred counts, audit
