# HARU Complete Stack — Dependencies

Import graph for `fire_ocean/haru_*.py`, `fire_ocean/ultra_seal.py`,
and the one non-HARU module HARU imports (`fire_ocean/sanitize.py`),
verified by parsing imports in this working tree (2026-12-14).
Status labels follow `COMPLETE_STACK_AUDIT.md`: this graph is
**implemented** as shown; nothing here is independently evaluated.

## Rules of the graph

- **No cycles.** Verified mechanically over the module set below.
  The one place a cycle would naturally form — memory needs the gate
  for admission, the gate needs memory for `validate_memory` /
  `admit_to_memory` — is broken by duck-typing: `haru_gate.py` does
  **not** import `haru_memory`. It treats memory as `Any`, reads
  `memory.records`, calls `memory.contradictions()` / `memory.add(...)`,
  and prefers an internal `memory._gated_append` hook when present
  (`getattr(memory, "_gated_append", None)` in `admit_to_memory`),
  falling back to gating first and then using the public gated `add`.
  `haru_memory.py` imports `haru_gate` in one direction only.
- **Stdlib only.** Every HARU module and Ultra Seal import only the
  Python standard library plus sibling HARU modules (and `sanitize`,
  itself stdlib-only). No numpy, no external models/APIs — at module
  level. Importing through the `fire_ocean` package still executes
  `fire_ocean/__init__.py`, which pulls numpy and the rest of Fire
  Ocean; that is a packaging fact, not a HARU dependency.
- **No Fire Ocean integration edges.** No HARU module imports
  `browser`, `web_cycle`, `sources`, `evidence_book`,
  `truth_discovery`, `graph`, `continual`, `autonomy*`, `prose_extract`,
  `extraction`, or `ultra_manager`; no non-HARU Fire Ocean module
  imports HARU. The sole adapter is the dict shape accepted by
  `haru_external.external_document_from_page`. Claim↔Triple
  conversion is **unimplemented**.
- **`fire_ocean/__init__.py` exports no HARU names** and
  `fire_ocean/version.py` does not exist; consumers import modules
  directly (e.g. `from fire_ocean.haru_api import HaruSystem`).

## Module dependency table (direct imports only)

| Module | Imports (sibling) | Stdlib | Layer |
|---|---|---|---|
| `haru_types` | — | dataclasses, hashlib, typing | L1 vocabulary |
| `haru_language` | `haru_types` | re, typing | L1 |
| `haru_structure` | `haru_language`, `haru_types` | dataclasses, re, typing | L2 |
| `haru_provenance` | — | dataclasses, typing | unnumbered |
| `haru_context` | `haru_language`, `haru_structure`, `haru_types` | collections, dataclasses, typing | L3a |
| `haru_reason` | `haru_language`, `haru_provenance`, `haru_structure`, `haru_types` | dataclasses, re, typing | L3b |
| `haru_gate` | `haru_context`, `haru_language`, `haru_provenance`, `haru_reason`, `haru_structure`, `haru_types` | collections, dataclasses, itertools, random, re, typing | unnumbered (mission L6) |
| `haru_memory` | `haru_context`, `haru_gate`, `haru_language`, `haru_provenance`, `haru_structure`, `haru_types` | dataclasses, json, typing | L4 |
| `haru_backward` | `haru_gate`, `haru_language`, `haru_memory`, `haru_provenance`, `haru_reason`, `haru_structure`, `haru_types` | dataclasses, typing | stage 5 |
| `haru_knowledge` | `haru_gate`, `haru_memory`, `haru_provenance`, `haru_structure` | dataclasses, typing | L7 |
| `haru_learning` | `haru_gate`, `haru_language` | copy, dataclasses, enum, json, typing | L8 |
| `haru_planning` | — | copy, dataclasses, enum, json, typing | L9 |
| `sanitize` | — | unicodedata | adjacent (shared) |
| `haru_external` | `haru_gate`, `haru_memory`, `sanitize` | dataclasses, datetime, enum, json, re, typing, urllib | L10 |
| `haru_ops` | `haru_gate`, `haru_memory`, `haru_provenance` | dataclasses, hashlib, json, os, pathlib, tempfile, typing | L12 |
| `haru_api` | `haru_external`, `haru_gate`, `haru_language`, `haru_memory`, `haru_ops`, `haru_provenance`, `haru_reason` | json, pathlib, typing | L11 |
| `ultra_seal` | — | argparse, datetime, hashlib, json, math, pathlib, re, sys, typing | sibling |

Notes on specific edges:

- `haru_structure → haru_language` is a single name
  (`LEXICAL_NAI_STEMS`); structure otherwise consumes L1 result types.
- `haru_learning → haru_language` imports the cue tables
  (`HEARSAY_CUES`, `MODALITY_CUES`, `NEGATION_CUES`, …) read-only, to
  validate cue-addition proposals against current contents. It never
  writes into them; there is no runtime self-modification edge.
- `haru_learning → haru_gate` imports `GateRefusal` / `GateReport`
  types so gate refusals can be captured as failure records.
- `haru_planning` has **zero** HARU imports: `tasks_from_verdict`
  consumes a verdict-*shaped dict* (`HypothesisVerdict.to_dict()`
  shape), so the coupling is a data contract, not a code dependency.
  The same dict-shape decoupling is what the L10 page adapter does for
  fetching code.
- `haru_api` deliberately does **not** import `haru_knowledge` (L7) or
  `haru_backward` (stage 5); the facade is built on `HaruMemory` +
  `verify` directly. Callers who want knowledge views or backward
  explanation import those modules themselves.
- `haru_backward → haru_memory` supports `explain_from_knowledge`
  over stored records; `explain` itself works over observations.
- `ultra_seal` depends on nothing in HARU or Fire Ocean and nothing
  depends on it in code; evaluation scripts wire it to an evaluator
  function by hand. Budget enforcement is therefore caller-supplied
  (see audit/security docs).

## Diagram

```mermaid
graph TD
    types[haru_types<br/>L1 vocabulary]
    lang[haru_language<br/>L1]
    struct[haru_structure<br/>L2]
    prov[haru_provenance<br/>unnumbered]
    ctx[haru_context<br/>L3a]
    reason[haru_reason<br/>L3b]
    gate[haru_gate<br/>unnumbered / mission L6]
    mem[haru_memory<br/>L4]
    back[haru_backward<br/>stage 5]
    know[haru_knowledge<br/>L7]
    learn[haru_learning<br/>L8]
    plan[haru_planning<br/>L9]
    san[sanitize<br/>adjacent]
    ext[haru_external<br/>L10]
    ops[haru_ops<br/>L12]
    api[haru_api<br/>L11]
    seal[ultra_seal<br/>sibling Lv1+Lv3]

    lang --> types
    struct --> lang
    struct --> types
    ctx --> lang
    ctx --> struct
    ctx --> types
    reason --> lang
    reason --> prov
    reason --> struct
    reason --> types
    gate --> ctx
    gate --> lang
    gate --> prov
    gate --> reason
    gate --> struct
    gate --> types
    mem --> ctx
    mem --> gate
    mem --> lang
    mem --> prov
    mem --> struct
    mem --> types
    back --> gate
    back --> lang
    back --> mem
    back --> prov
    back --> reason
    back --> struct
    back --> types
    know --> gate
    know --> mem
    know --> prov
    know --> struct
    learn --> gate
    learn --> lang
    ext --> gate
    ext --> mem
    ext --> san
    ops --> gate
    ops --> mem
    ops --> prov
    api --> ext
    api --> gate
    api --> lang
    api --> mem
    api --> ops
    api --> prov
    api --> reason
    gate -.->|duck-types memory:<br/>records / add / _gated_append<br/>no import, breaks cycle| mem
```

Arrows point from importer to imported module. `haru_planning` and
`ultra_seal` have no sibling edges. The dashed edge is a runtime
duck-typing relationship, not an import.

Text form (topological order, leaves first):

```text
haru_types, haru_provenance, haru_planning, sanitize, ultra_seal   (no sibling deps)
  └─ haru_language ── haru_structure ── haru_context ─┐
                     └─ haru_reason ─────────────────┤
                                                      ▼
                                                 haru_gate   (duck-types memory)
                                                      │
                                                 haru_memory
                                                ╱    │     ╲
                              haru_backward   haru_knowledge  haru_external (+sanitize)
                                                      │            │
                                                 haru_ops ─────────┤
                              haru_learning (gate+language)        ▼
                                                              haru_api
```

## Consequences and cautions

- **Change impact is asymmetric.** `haru_types` / `haru_language`
  changes propagate to nearly everything (gate recomputation makes
  L1 behaviour part of L4 admission). Cue-table edits are therefore
  code changes requiring the full HARU test suite, which is exactly
  why L8 records them as human-landed proposals instead of applying
  them at runtime.
- **The gate is the widest fan-in** (6 sibling imports) and the
  largest module (~2,236 lines). It re-derives with L1/L2/L3 code, so
  it cannot independently catch systematic cue-grammar errors
  (audit finding 6). A future independent checker would need to not
  import `haru_language` cue helpers — currently **unimplemented**.
- **Duck-typed memory is a contract, not a type.** Anything passed to
  `admit_to_memory` / `validate_memory` must provide `records`
  (with `evidence_id` / `record_id`), `contradictions()`, and either
  `_gated_append` or a gated public `add`. A duck-typed memory whose
  `add` does not gate would silently weaken admission; only
  `HaruMemory` is contract-tested in that role.
- **Dict-shape couplings are invisible to the import graph**:
  `haru_planning.tasks_from_verdict` (verdict dict),
  `haru_external.external_document_from_page` (page dict),
  checkpoint/backup JSON formats (`haru-memory-v1`,
  `haru-backup-v1`), and Ultra Seal manifest/ledger formats. Changing
  those shapes breaks consumers without any import error; the strict
  restore validators are the mitigation, contract-tested.
- **Test-only edges**: `tests/test_haru_*.py` and
  `examples/haru_*_demo.py` import HARU modules directly; no other
  repository code does. Removing HARU would not break Fire Ocean
  modules (only package-level import cost via `__init__.py` remains
  either way).
