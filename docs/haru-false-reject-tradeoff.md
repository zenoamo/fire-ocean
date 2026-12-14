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
| false pass rate | 2/36 = 5.6% | **0/36 = 0%** |
| false reject rate | 10/36 = 27.8% | 10/36 = 27.8% |
| over-abstention (HOLD on true fact) | 27.8% | 27.8% |
| precision | 0.929 | **1.000** |
| recall | 0.722 | 0.722 |
| F1 | 0.813 | **0.839** |

(Earlier runs measured false pass 11.1% → 5.6%, then
8.3% → 2.8% after the speculation-adverb fix, then the
markerless-metaphor fix below moved both modes down one
more case.)

## Reading

- The independent checker **eliminated the remaining false
  passes (2 → 0) and cost zero additional false rejects**
  on this set.  Both hearsay false passes (`との噂` / `との話` forms)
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
   cue distinguishes it from `東京は日本の首都だ`, but a
   semantic type mismatch does: an abstract subject equated
   with a concrete predicate (nature / object / place /
   event / person-role noun), or a person/animate subject
   equated with a nature/object noun (田中さんは嵐だ), is
   held uncertain as `metaphor_suspect` in both
   implementations, each with its own lexicon.  Compatible
   types stay literal (東京は日本の首都だ place=role,
   金は金属だ material=category, 音楽は芸術だ
   abstract=abstract, 田中さんは医師だ person=role;
   時間は金ではない stays negated).  Measured on invented
   sets: metaphor detection 30/30, literal false-HOLD
   0/40, and 14/20 on a further metaphor set including
   predicates outside the lexicon classes (人生はマラソンだ
   / 視線はレーザーだ / 愛は病だ are missed).  This is a
   lexicon, not understanding: coverage is bounded by the
   semantic classes, and the sets are author-written, so
   the numbers show the mechanism works on its contract
   surface, not real-world metaphor accuracy.
   False pass: before 8.3% → 5.6%, fixed 2.8% → 0%;
   false rejects unchanged.
