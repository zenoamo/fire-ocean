# HARU tiered escalation architecture

HARU decides in milliseconds where it is confident, abstains
(HOLD) where it is not, and only the abstentions pay for a
heavy LLM or a human.  The LLM never silently promotes a
claim to fact against a HARU abstention.

```mermaid
flowchart TD
    A[Observation] --> B[Tier 1: HARU audit agent<br/>gate + independent checker<br/>~3-5 ms measured]
    B -->|PASS| C[Admit<br/>fact or stored non-fact kind]
    B -->|FAIL| D[Block<br/>e.g. hearsay false-PASS caught]
    B -->|HOLD / UNVERIFIED<br/>abstain| E{Budget +<br/>circuit breaker}
    E -->|exhausted / open| H[Human review queue]
    E -->|ok| F[Tier 2: LLM escalation<br/>pluggable callable<br/>assumed ~1.5 s]
    F -->|confident, non-asserted kind| G[Admit as that kind<br/>never graph fact]
    F -->|low confidence / asserts fact<br/>against abstention / failure| H
    H --> I[Human resolves<br/>admit / block / held]
```

## Measured (invented corpora, stub LLM)

9 extended scenarios: fast-path coverage 6/9 (66.7%),
escalation 3/9, human queue 1/9.  Mixed 20-sentence corpus
x10 repeats (200 routes): fast-path coverage 60%,
escalation 40%, human queue 15%, routing accuracy 100%
against expected tier (expectations encode observed HARU
behaviour, e.g. pronoun subjects HOLD as unresolved
references and escalate).  Mean HARU latency ~5.4 ms in the
benchmark loop (memory grows; ~2.6 ms warm single-run in the
tracing benchmark), p95 ~7.8 ms.

Against an assumed always-LLM latency of 1,500 ms/observation
(labelled assumption; hosted LLM agent steps typically run
1.2-5.6 s), mean tiered latency is ~605 ms on the mixed
corpus -- about 60% saved -- and LLM token spend applies to
only the escalated 40%.

## Honest limits

- The LLM tier here is a labelled stub simulation; no real
  model was called.  `openai_compatible_llm` is an adapter
  skeleton (key from environment) for a real endpoint.
- Fast-path coverage is bounded by HARU's cue grammar:
  pronoun subjects, quotation, negation, and metaphor HOLD
  and escalate.  Coverage on real free text will be lower
  than on these invented corpora until extraction improves.
- Escalated admissions keep their non-asserted kind; a
  would-be asserted fact against a HARU abstention always
  goes to a human.  That caps LLM-tier throughput by design.
- Latency saved scales with the assumed LLM latency; the
  1,500 ms figure is an assumption, not a measurement.
