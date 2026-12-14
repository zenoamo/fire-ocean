# HARU reverse model + autonomous web-search escalation

Forward HARU: sentence → claim → gate → admit / block / HOLD.
Reverse HARU (`fire_ocean/haru_reverse.py`): claim → what
observation would support it, what would refute it, and — when
the gate abstains — what information is missing and which
deterministic queries would look for it.

## Reverse plan

`reverse_claim(text)` returns, deterministically:

- **Candidates** by modality: asserted / reported / conditional
  / uncertain supporting sentences, plus refuting sentences.
- **Missing info**: `subject_identity` (pronoun), `source`
  (hearsay), `condition_realized`, `modality_evidence`,
  `literal_reading` (metaphor/opinion), `time`.
- **Queries**: one deterministic query per missing kind.
- **Refutation conditions**: what observation would kill the
  claim, including "only one independent root".

## Escalation loop

`ReverseEscalator.resolve(text)`:

1. Gate first. PASS → fast-path admit, no search. Plain FAIL
   → blocked; search cannot override the gate.
2. HOLD (or hearsay FAIL from the independent checker) →
   reverse plan → budgeted web search (max queries / results /
   timeout) → every snippet sentence re-enters through
   `admit_to_memory` with provenance `web:<domain>`.
3. Resolution requires ≥2 independent source domains
   asserting supporting content through the gate. The held
   sentence itself is never admitted. Budget exhaustion or
   insufficient roots → honest still-HOLD.

Search backends: pluggable callable; `fixture_search`
(recorded, labeled) and `live_search` (DuckDuckGo lite +
Wikipedia via `fire_ocean.sources`, which validates public
URLs, pins validated IPs, caps response size, and
re-validates redirects — SSRF guards reused, not rewritten).

## Demo outcomes (2026-12-14)

Recorded fixtures (`examples/haru_reverse_demo.py`):

| case | gate | outcome | roots |
|---|---|---|---:|
| 東京は日本の首都だとの噂だ | FAIL | resolved_admit | 2 |
| 金利が上がれば株価は下がる | PASS | fast_path (conditional claim admitted as conditional, not as fact) | 0 |
| 彼は来た | HOLD | still_hold | 0 |
| 大阪は日本の都市である | PASS | fast_path | 0 |

Live mode in the build sandbox returned 0 results (network
egress blocked there); live resolution is therefore
**unverified** — the fixture path proves gate re-entry,
independence counting, and budgets, not real-web recall.

## Honest limits

- Templates, not understanding: candidate sentences are
  modality wrappers around the core proposition.
- Support matching is term overlap + gate PASS, not semantic
  entailment. A fluent irrelevant assertion sharing terms
  could count as support; independence (≥2 roots) and the
  gate bound, but do not eliminate, that risk.
- Pronoun identity is not resolved by search snippets that
  repeat the pronoun — correctly still-HOLD in the demo.
- Zero learned parameters preserved; zero-weight audit
  passes with `haru_reverse.py` included.
