# HARU conversation: zero-weight dialogue

`fire_ocean/haru_conversation.py` — multi-turn Japanese
dialogue where every utterance keeps its epistemic status
visible. Template replies, validation gate, reverse model.
Learned parameters: **0** (zero-weight audit passes with the
conversation module included, 24 modules scanned).

## Turn handling

| user says | HARU does | reply shape |
|---|---|---|
| asserted fact | gate → memory, provenance `user:conversation` | 覚えた。「…」 |
| hearsay | held ledger (rumor), reverse plan | 噂として聞いたよ。事実としては覚えてない |
| conditional | held ledger | 条件として聞いたよ |
| wish | held ledger | 願望として聞いたよ |
| speculation/opinion/metaphor | held ledger | 推測/意見/比喩として聞いたよ |
| question, taught | answer from live memory + which turn taught it | 覚えてるよ。「…」（Nターン目） |
| question, not taught | abstain + reverse-model search queries | わからない。…調べるなら：… |
| 訂正：… / XはYではなくZだ | `add_correction` supersedes live record, history kept | 訂正したよ。「旧」→「新」 |
| pronoun, 1 named subject so far | explicit conversation-local resolution, substituted sentence still gated | 「彼」は田中さんのことだね。覚えた |
| pronoun, 0 or ≥2 candidates | clarification, no guess | 「彼女」は田中さん・佐藤さんのうち誰のこと？ 勝手には決めないよ |

Questions are answered **only from what this conversation
taught**. World knowledge never taught (東京は日本の首都ですか
before teaching it) abstains with a search plan — the reverse
model's missing-info queries, ready for the escalation loop
in `haru_reverse.py`.

Held items (rumor/conditional/wish/…) live in a dialogue
ledger, not fact memory, so later questions cannot promote
them into answers.

## Demo

`examples/haru_conversation_demo.py` — scripted 10 turns:
teach → pronoun resolution → rumor → answer with provenance
→ correction → answer reflects correction → conditional →
wish → abstain + search plan → second subject + pronoun
clarification. `--interactive` reads stdin.

## Honest limits

- Templates, not understanding: question answering is
  topic/subject matching over live records; paraphrase,
  synonyms, and multi-hop questions abstain.
- Pronoun resolution is candidate counting, not coreference:
  exactly one named subject resolves (visibly), anything
  else asks. Gender/role agreement is not modeled.
- One conversation = one memory; no cross-session recall
  unless the caller persists the checkpoint.
- Correction targets the live record with the same subject
  (preferring same predicate shape); ambiguous corrections
  across predicates can pick the wrong record — the reply
  always names old → new so the user can see it.
