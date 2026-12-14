# Fire Ocean concepts ↔ HARU audit-agent stages

One-page mapping between Fire Ocean's design concepts and the
stages of the HARU audit agent traced in Sentry.  "Span" is
the Sentry span name (`gen_ai.*` op in parentheses).

| Fire Ocean concept | HARU stage | Role | Input → output | Failure it prevents | Trace span |
|---|---|---|---|---|---|
| 棄権 (abstention over confident error) | `haru_language` + `haru_gate` | Classify claim kind (asserted / reported / conditional / negated / uncertain / unknown); gate returns HOLD instead of guessing | text → claims with kinds; claims → PASS / FAIL / HOLD / UNVERIFIED | Hearsay, wishes, conditions flattened into facts | `haru-language analyze` (`gen_ai.chat`), `validation gate` (`gen_ai.execute_tool`) |
| 棄権の出口 (escalation) | `haru_router` | Fast path decides PASS/FAIL in ms; only HOLD/UNVERIFIED escalates to LLM, then human queue | observation → tier decision (haru / llm / human) | Paying LLM latency/tokens for cases a deterministic gate already settles; LLM overriding an abstention unchecked | `tiered-router:<scenario>` (`gen_ai.invoke_agent`), `llm escalation` (`gen_ai.chat`) |
| 独立検証 (independent verification) | `haru_independent` | Second implementation from the spec, no shared imports with the language layer; disagreement blocks admission | text + claims → independent PASS / FAIL / HOLD | Common-cause failure: gate recomputing with the same code agrees with its own blind spot (the hearsay false PASS) | `independent checker` (`gen_ai.execute_tool`, error state on FAIL) |
| 矛盾訂正 (contradiction / correction) | `haru_memory` + `haru_reason` | Append-only records; corrections supersede, never erase; verify returns SUPPORTS / CONTRADICTS / INSUFFICIENT_EVIDENCE | admitted claim → record_id; hypothesis + observations → verdict | Silent overwrite of history; a correction destroying the evidence it corrects | `memory admit`, `verify hypothesis` (`gen_ai.execute_tool`) |
| provenance独立性 (source independence) | `haru_provenance` + `haru_reason` | Independence counted by source/dependency roots, not record count; acceptance needs ≥2 verified roots | observations with provenance → root set, support count | One source republishing itself (X→A,B) masquerading as independent corroboration | `verify hypothesis` attributes: `independent_support_count`, `support_roots` |
| 構造化 (structure before reasoning) | `haru_structure` | Entities, duplicate groups, ambiguity registry; references held as candidates, never auto-resolved | claims → structure + ambiguities | Pronoun/reference silently resolved to the wrong entity | `organize` (`gen_ai.execute_tool`) |
| 封印評価 (sealed evaluation) | Ultra Seal + eval harness (outside the agent) | Hash manifest + evaluation-budget ledger; aggregate-only reporting; cases never tuned against | sealed set → aggregate metrics only | Tuning to the test set; sealed content leaking into traces, logs, or posts (span attributes carry counts/decisions, never source text) | — (deliberately untraced) |
| 可逆性 (rewindability) | `haru_memory` checkpoint / signed chain | Exact checkpoint round-trip, hash-chained signed records, restore validates referential integrity | memory → checkpoint → restored memory | Corrupted or partially-restored state passing as valid | `memory admit` attributes: `memory_records`, `dependency_roots` |

Reading the trace top-down is reading the table top-down:
analyze (棄権の判定材料) → organize （構造化） → gate （棄権） →
independent checker （独立検証） → memory admit （矛盾訂正の
受け皿） → verify （provenance独立性）.  The router wraps the
whole run and decides whether the expensive tiers are needed
at all.
