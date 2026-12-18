# Limit discovery — residual laws after rejection

Date: 2026-12-12. This note records one experiment. It is not a
claim that Fire Ocean discovered a group, and it is not a change
to the frozen evaluation.

The declared hypothesis class rejects the reflection world and
random maps with the same report: nothing is accepted, every
probe answer abstains, probe accuracy is 0. An order-4
non-commuting action, built for this round and not added to the
class, gets that same report. The rejection bit does not say
whether a short exact regularity is still sitting in the
observations.

## What was measured

`fire_ocean/limit_report.py` scans observed triples for a freely
reduced word, length at most 3, that acts as the identity.
Inverses are the partial inverse of the observed map. A
generator immediately followed by its own inverse symbol is
excluded, because that word is the identity for every bijection.
The scan does not read probe triples, does not predict an
object, and does not name a family. `structure_search` does not
import it.

The word bound, the free reduction, and the decision to look for
an identity are a human prior. Reflection was already known to
contain an involution. Finding `refl refl` is that prior meeting
that family.

Endpoints were fixed before the run. Seeds 0–15. Split 0.6/0.2,
the same fractions as `weakness`. Observed triples for the
endpoints are train+validation only.

- Primary: some reduced word is defined on every entity and
  fixes every entity.
- Secondary: the word fails on none of the entities where it is
  defined, and it is defined on at least half the entities,
  rounded up.

The complete map is an upper bound. It includes edges the split
holds out, so it is not an endpoint. Length, the definitional
flag, and retargeted edges are ablations. Probe accuracy below
counts an abstention as a miss.

Reproduce:

```bash
python examples/evaluate_limit_discovery.py
```

## Train+validation, length at most 3

| world | accepted | abstain | accuracy | full exact | half exact | mean best verified |
|---|---:|---:|---:|---:|---:|---:|
| reflection | 0/16 | 16/16 | 0.000 | 0/16 | 13/16 | 4.875 |
| random, 2 relations | 0/16 | 16/16 | 0.000 | 0/16 | 4/16 | 1.375 |
| random, 3 relations | 0/16 | 16/16 | 0.000 | 0/16 | 4/16 | 2.062 |
| cycle | 13/16 | 3/16 | 0.812 | 0/16 | 4/16 | 3.000 |
| torus | 16/16 | 0/16 | 0.893 | 0/16 | 0/16 | 0.000 |
| bitflip | 16/16 | 0/16 | 0.906 | 4/16 | 16/16 | 6.250 |
| order-4 | 0/16 | 16/16 | 0.000 | 0/16 | 0/16 | 0.000 |

Primary does not separate reflection from matched random maps.
Both are 0/16. The predeclared comparison was "reflection
greater than random." That did not happen.

Secondary does separate the rates: 13/16 against 4/16. Every
reflection certificate that fired was the word `refl refl`
(and the same fact written with the inverse symbol). The three
misses, seeds 0, 7, and 14, had the same word defined on 3
entities, one short of the gate of 4. The random certificates
were the same shape of fact: seed 3, `f1 f1` on 5 entities;
seed 5, `f1 f1` on 4; seed 4, `f0 f0 f0` on 6; seed 11,
`f1 f1 f1` on 6.

Rejection and a half-coverage law co-occur on 13/16 reflection
worlds, 4/16 matched random worlds, and 1/16 cycle worlds.
Order-4 co-occurs on 0/16. Under this scan the order-4 world,
which the class also rejects, is quieter than random.

## Complete maps

On the full triple list, reflection, the cycle, and bitflip are
exact identities on 16/16 seeds. Matched random maps are exact
on 1/16 (seed 3, `f0` cubed). Three-relation random maps are
exact on 3/16. The torus and the order-4 world are exact on
0/16 at length 3. The order-4 world's best total word fixes 4
of 8 entities on average. A matched random map's best total
word fixes 3.75 of 8. The graded count does not mark order-4
as a different kind of object at this length.

After the endpoints were computed, one seed of the torus and one
seed of the order-4 world were scanned at length 4. Both have an
exact identity at length 4 and none at length 3. The generators
were built that way: axis translations of order 4, and two
permutations of order 4. The bound was not moved, and those two
scans are not a 16-seed result.

## Ablations

Length, still on train+validation, half-coverage gate:

| max length | reflection | random, 2 relations | order-4 | cycle |
|---:|---:|---:|---:|---:|
| 1 | 0/16 | 0/16 | 0/16 | 0/16 |
| 2 | 13/16 | 2/16 | 0/16 | 0/16 |
| 3 | 13/16 | 4/16 | 0/16 | 4/16 |

The reflection signal is the length-2 involution. Extending the
prior from 2 to 3 adds two random certificates and does not add
a reflection certificate. Length 3 stays the endpoint that was
declared. Length 2 is not adopted after the fact.

Putting definitional cancellation back, on complete matched
random maps, at length 2: 16/16 exact. With the exclusion:
0/16 exact at length 2. The exclusion is what keeps an arbitrary
bijection from looking lawful.

Retargeting edges on the complete reflection map, leaving the
class fit on the clean split:

| edges retargeted | exact identity | mean entities fixed by the best total word |
|---:|---:|---:|
| 0 | 16/16 | 8.0 |
| 1 | 0/16 | 7.0 |
| 2 | 2/16 | 6.0 |

One retargeted edge removes the exact law on all 16 seeds. Two
edges do that on 14 seeds. Seeds 14 and 15 still certify
`refl refl`. Seed 14 was inspected: the edits turned the pair
`(d0, d1)` into two fixed points, `d0 → d0` and `d1 → d1`.
Fixed points are still an involution, so this noise sometimes
stays inside the law it was meant to break.

Cycle seed 3, the split the class rejects: train+validation has
no half-coverage law (best verified 3). The complete map does
(`step2^-1 step1 step1` and the other writings of
`step1² = step2`). The gate abstains, and the residual scan on
the observed split abstains with it.

## What this does not show

- The class was not extended. Order-4 and reflection stay
  rejected. Probe accuracy on those worlds stays 0.
- A half-coverage identity is not a report that the truth lies
  outside the class. Bitflip is accepted and still produces
  that identity on 16/16 splits, because each generator is an
  involution. The torus is accepted and produces no identity
  at length 3, on the complete map, on 0/16 seeds.
- The absence of a short identity is not a report that the
  observations are unstructured. Order-4 is the case.
- Real prose, source independence, and the entropy tape were
  not part of this comparison.
- Sixteen seeds on worlds of eight entities. One certificate
  moves a rate by 1/16.

## Next question

Do not lengthen the word bound to catch the order-4 world.
That would be fitting the miss that this round was built to
leave visible.

The exact total law was unavailable on the reflection split
(0/16), while a fragment of the same involution was available
often enough to pass a gate that random maps also pass (4/16).
The next measurement is the coverage of a single generator
under this split: how often one observed map is a total
function, and how often a fragment that is exact on at least
half the entities appears in random bijections of the same
size when the gate is varied only as a reported curve, not as
a new acceptance rule. The curve is the result. A threshold
chosen from it would be a new prior and would need a later
held-out seed range.
