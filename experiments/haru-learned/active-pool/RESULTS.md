# Active pool: hard-positive mining + decoupled span + 10k real corpus

Local only, nothing pushed. Sealed held-out not read/run.
Runtime ~85s. Code: `active_pool.py`, numbers: `results.json`.

## 3. Corpus pool (done)
- livedoor news corpus ldcc-20140209 downloaded from rondhuit.com
  (8.8MB tarball, kept in local `corpus/`, **not committed/redistributed**;
  articles are livedoor copyright, research-use corpus).
- 12,000 sentences sampled round-robin over 9 categories (~1,333 each),
  deduped, 10-80 chars, ending 。.
- Teacher (HARU `analyze` via previous `silver_label`): silver 3,168
  (asserted 767, conditional 1,426, negation 378, hearsay 339, wish 258),
  **abstained 8,832 (74%)**. Conditional share is suspiciously high —
  news text triggers condition cues (場合/なら等) far more than the
  synthetic distribution; silver modality labels on real text are noisy
  in a new direction.
- Pool-expanded modality (livedoor silver+template+boundary-train):
  hand40 modality 0.475->**0.800**, but unseen-template 0.810->0.718 and
  boundary 0.800->0.700, boundary forbidden 0->3/30.
  Combining both silvers (prev synth/real + livedoor): unseen modality
  **0.902**, hand 0.725, boundary 0.733 forbidden 1/30. Real pool helps
  free-form, hurts template/boundary unless mixed with previous silver.

## 1. Hard-positive mining from teacher abstentions (measured, weak)
Labeled pool (oracle simulation: fresh synth-diverse 2,000 + fresh
templates 1,000, gold known, disjoint from eval):
- Teacher abstained 555/3,000; of those **545 (98.2%) are gold-asserted
  hard positives**. Precision@50/100/300 by student P(asserted) = 1.000,
  but lift over random abstained (0.982) is tiny: **teacher abstention
  itself is already the hard-positive signal** on labeled data, because
  cue-bearing non-asserted sentences get silver-negative labels instead
  of abstentions. Ranking adds almost nothing.
- Active-learning value (oracle-label top-K vs random-K abstained,
  upweight x10, hybrid+chunker eval): top100 unseen recovery 56/135 =
  random100 55/135, modality 0.787 vs 0.818 (worse), hand equal 7/12,
  boundary forbidden equal 5/30. top300 worse still on hand (4/12).
  Feeding mostly-asserted hard positives skews the modality prior
  toward asserting; it does not teach the boundary. **As modality
  training, hard-positive mining does not pay.** Its plausible value is
  span gold on hard shapes — but see §2, chunking already covers much.
- Real pool: top-300 abstained by P(asserted) categorize as
  assertable-shape (subj+obj chunk) 121, subj-only 85, no-chunk 56,
  hearsay/hedge-cue 25, negation-cue 10, wish 2, conditional 1.
  The labeled-set precision would estimate ~300/300 hard positives,
  but that is an **upper bound that will not transfer**: real abstained
  text contains fragments/quotes/headings absent from labeled sets.
  Assertable-shape 121/300 is the more honest yield proxy for a
  300-sentence human-confirmation budget.

## 2. Span decoupling (big win)
Span-only recovery (gold-asserted items, modality oracle):
| span proposer | unseen | hand |
|---|---|---|
| silver-span tagger (prev) | 23/135 | 1/12 |
| gold-span tagger (template+boundary-train gold; hand40 excluded) | 47/135 | 5/12 |
| **particle chunker (teacher-independent)** | **56/135** | **8/12** |
| chunker-distilled tagger (pool pseudo-spans) | 10/135 | 4/12 |

Silver span was indeed the bottleneck. But the winner is not learned:
a small は/が/を particle-chunking heuristic with modifier stripping.
It is still rules — but general grammar rules, independent of teacher
assertion, so no selection bias. Distilling it into the char tagger
fails (pseudo-label noise + tagger capacity/features); gold-span
learning is second. Honest reading: **decouple span from silver yes;
replace span rules with learning not yet.**

## Combined (hybrid gate; recovery / forbidden / modality)
| system | unseen | hand | boundary |
|---|---|---|---|
| prev best g (silver-span) | 0/135, 0, .810 | 0/12, 0, .475 | –, 0/30, .800 |
| pool modality + silver span | 9/135, 0, .718 | 1/12, 1, .800 | –, 3/30, .700 |
| pool modality + gold span | 18/135, 0, .718 | 4/12, 1, .800 | –, 3/30, .700 |
| pool modality + chunker | **55/135, 0, .718** | **8/12, 1, .800** | –, 3/30, .700 |
| **both silvers + chunker** | **54/135, 0, .902** | 5/12, 1, .725 | –, **1/30**, .733 |

Recovery 0 -> 54-55/135 unseen and 0 -> 8/12 hand at forbidden ~0-1,
vs previous best. Remaining cost: boundary forbidden 1-3/30 (was 0)
and hand forbidden 1/28 — real-pool silver dilutes the hard-negative
correction; boundary upweight needs rebalancing at pool scale.

## Limits
- Oracle simulation for mining/active value; real-pool yield estimated,
  not measured. Labeled abstained base rate (98% asserted) reflects
  synthetic/template construction, not real text.
- Livedoor silver conditional over-triggering un-audited (no gold).
- Chunker is hand-written grammar; its 56/135 ceiling and failure modes
  on complex NP modification unmeasured beyond these slices.
- Boundary/hand slices are small (30/40); ±1-2 items is noise-level.

## Next steps
1. Rebalance: boundary/hard-negative upweight scaled to pool silver
   size; audit livedoor conditional silver (sample + human check).
2. Human-confirmation budget spend: assertable-shape abstained
   (~121/300 mined) for span+modality gold, not random/top-P(asserted).
3. Span: improve chunker NP boundaries (の-modification, relative
   clauses) or train span tagger on chunker output *filtered by
   agreement with gold-span tagger*; distillation raw failed.
4. Modality: calibrate P(asserted) and measure abstention curve;
   NB confidence still uncalibrated.
