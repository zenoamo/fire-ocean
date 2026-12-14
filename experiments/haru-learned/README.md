# HARU learned-candidate experiments

Learning-based candidate generation experiments for HARU extraction:
rules remain the safety gate; a learned proposer only suggests.

- `learned-candidates/` — first experiment: silver-label training,
  hard negatives, span decoupling.
- `silver-hardneg/` — silver corpus + hard-negative pipeline.
- `active-pool/` — real-corpus pool (livedoor), hard-positive mining,
  and the bottleneck fixes (boundary forbidden, conditional
  over-firing).

## Data not included

The livedoor news corpus (`ldcc-20140209`, Rondhuit distribution) is
**not** redistributed here. To reproduce the active-pool runs,
download it separately and place it at
`active-pool/corpus/ldcc.tar.gz`. Audit sample sentences drawn from
the corpus are likewise excluded; only aggregate numbers are kept.

## Honest status

Human confirmation in these experiments is simulated. Selection among
many configs on small dev slices carries mild selection-overfitting
risk. The sealed held-out set was not read or run for these results
(Ultra Seal budget preserved). See each directory's RESULTS.md and
`active-pool/BOTTLENECK_RESULTS.md` for numbers and limits.
