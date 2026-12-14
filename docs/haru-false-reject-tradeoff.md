# False pass vs false reject: before / fixed tradeoff

72 invented labeled cases (no sealed content), 36 asserted
facts that should be admitted as facts and 36 non-facts
(hearsay / conditional / wish / speculation / negation /
quotation / metaphor) that should not.  "Pass" = admitted
with outcome `fact`; stored-nonfact, held, and blocked are
non-passes.  Fresh memory per case.
Reproduce: `python examples/haru_false_reject_eval.py`.

| metric | before (gate only) | fixed (+ independent checker) |
|---|---:|---:|
| false pass rate | 4/36 = 11.1% | **2/36 = 5.6%** |
| false reject rate | 10/36 = 27.8% | 10/36 = 27.8% |
| over-abstention (HOLD on true fact) | 27.8% | 27.8% |
| precision | 0.867 | **0.929** |
| recall | 0.722 | 0.722 |
| F1 | 0.788 | **0.813** |

## Reading

- The independent checker **halved false passes and cost
  zero additional false rejects** on this set.  Both hearsay
  false passes (`との噂` / `との話` forms) moved to blocked;
  no true fact changed outcome in either direction.
- The 27.8% false-reject rate is **pre-existing
  over-abstention, not checker damage**: hard-true cases
  (pronoun subjects, time clauses, modifiers) went 0/8
  passed in *both* modes, and 2/6 multi-clause facts with
  pronoun subjects were held in both.  Plain, date/number,
  and named-entity facts passed 22/22 in both modes.
- Residual fixed-mode false passes: one speculation form
  (`おそらく…`) and one markerless metaphor (`時間は金だ`) —
  shared spec/cue blind spots, exactly the documented limit
  of a closed cue grammar.
- Caveat: 72 hand-written cases by the author; this measures
  the tradeoff direction on the contract surface, not
  real-world extraction accuracy.  The sealed held-out set
  was not used.
