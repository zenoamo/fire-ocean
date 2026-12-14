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
| false pass rate | 3/36 = 8.3% | **1/36 = 2.8%** |
| false reject rate | 10/36 = 27.8% | 10/36 = 27.8% |
| over-abstention (HOLD on true fact) | 27.8% | 27.8% |
| precision | 0.897 | **0.963** |
| recall | 0.722 | 0.722 |
| F1 | 0.800 | **0.825** |

(An earlier run of this set measured false pass 11.1% →
5.6%; the speculation-adverb fix below moved both modes
down one case.)

## Reading

- The independent checker **cut false passes by two thirds
  (3 → 1) and cost zero additional false rejects** on this
  set.  Both hearsay false passes (`との噂` / `との話` forms)
  moved to blocked; no true fact changed outcome in either
  direction.
- The 27.8% false-reject rate is **pre-existing
  over-abstention, not checker damage** (breakdown below).
- Caveat: 72 hand-written cases by the author; this measures
  the tradeoff direction on the contract surface, not
  real-world extraction accuracy.  The sealed held-out set
  was not used.

## False-reject breakdown (10/36, both modes identical)

Every false reject has a pronoun subject.  Time clauses,
modifiers, and multi-clause structure are *not* independent
causes: the same sentences with a named subject
(田中さんは昨日学校へ行った / 佐藤さんは静かに部屋を出た /
田中さんは学生で、佐藤さんは教師だ) all pass.

| subcategory | count | examples |
|---|---:|---|
| pronoun subject, plain | 3 | 彼は来た / 彼女はピアノを弾いた / 彼は日本語を話す |
| pronoun + time | 2 | 彼は昨日学校へ行った / 昨日、彼は駅で友達に会った |
| pronoun + modifier | 2 | 彼は早く走る / 彼女は静かに部屋を出た |
| pronoun possessive subject | 1 | 彼女の名前は花子だ |
| pronoun in multi-clause | 2 | 彼は学生で、彼女は教師だ / 彼は本を読んで、メモを取った |

Root cause, per layer: the language layer correctly emits
an asserted claim with `subject=None` plus an unresolved
reference (pronouns are never auto-resolved, by contract);
the gate's `held_items` check HOLDs any observation carrying
unresolved references, so admission as settled evidence is
blocked; the independent checker agrees (HOLD).  This is
the abstention contract working as designed, not a bug:
admitting "彼は来た" as a fact about an unnamed person
would store a claim whose subject the system cannot name.
The tiered router is the intended exit — HOLD escalates to
LLM/human review instead of being silently dropped or
silently admitted.  Weakening the gate to admit
unresolved-subject claims was evaluated and rejected: it
would trade a visible HOLD for invisible subject-less
facts in memory.

## False-pass breakdown and fix

Before the fix, fixed-mode false passes were 2/36:

1. `おそらく彼は知っている。` — speculation adverb with no
   clause-final modality marker.  Both cue inventories
   (language `MODALITY_CUES`, independent
   `_SPECULATION_PHRASES`) only listed clause-final forms
   (だろう / かもしれない / …), so the adverb scoped over
   the clause unseen.  **Fixed generally**: speculation
   adverbs (おそらく / 恐らく / たぶん / 多分 /
   もしかすると / もしかしたら / ひょっとすると /
   ひょっとしたら / きっと) are now clause-wide uncertain
   cues in both implementations, independently.
   False pass: before 11.1% → 8.3%, fixed 5.6% → 2.8%;
   false rejects unchanged.
2. `時間は金だ。` — markerless copula metaphor.  No surface
   cue distinguishes it from `東京は日本の首都だ`; a
   metaphor dictionary would be guessing.  Documented
   limitation of the closed cue grammar, unchanged.
