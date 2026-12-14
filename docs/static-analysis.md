# Static analysis (ruff + mypy)

Status snapshot: 2026-12-14 (JST), local working tree, version
0.1.0. Other HARU modules were being edited concurrently while
these numbers were taken, so counts for modules outside the
"clean subset" below will drift; re-run before acting on them.

Tools used for this snapshot (installed in a throwaway venv, not
vendored): ruff 0.17.7, mypy 2.4.1 (compiled), Python 3.12.3.
Both are also declared in the `dev` extra in `pyproject.toml`
(`ruff>=0.8,<1`, `mypy>=1.10,<3`). Analysis targets the declared
floor, Python 3.10 (`requires-python = ">=3.10"`), regardless of
the interpreter running the tools.

## How to run

```sh
python -m pip install -e ".[dev]"

# Everything this config currently gates (HARU + Ultra Seal).
# Currently RED: see "Remaining findings".
ruff check fire_ocean/haru_*.py fire_ocean/ultra_seal.py
mypy            # file list comes from [tool.mypy] files

# Clean subset (green at snapshot time; suitable as a CI gate now):
ruff check fire_ocean/haru_independent.py fire_ocean/haru_signed.py \
           fire_ocean/haru_eval.py fire_ocean/haru_graph_adapter.py \
           fire_ocean/ultra_seal.py
mypy fire_ocean/haru_independent.py fire_ocean/haru_signed.py \
     fire_ocean/haru_eval.py fire_ocean/haru_graph_adapter.py \
     fire_ocean/ultra_seal.py
```

Notes:

- Running mypy on a subset prints a benign
  `note: unused section(s): module = [...]` line because
  `warn_unused_configs` is on and the strict override enumerates
  every HARU module. Exit code is still 0 when clean. The warning
  is kept deliberately: it catches typos in that enumerated list.
- Do not run `ruff check .` expecting green: the whole repo is at
  ~1,307 findings under these rules (766 of them E501 in legacy
  code/tests/examples). Adoption is scoped, below.

## Config rationale (`pyproject.toml`)

Ruff (`[tool.ruff]`, `target-version = "py310"`,
`line-length = 88` — the HARU modules already sit at ~88, with a
single E501):

| Rule set | Why |
|---|---|
| `E` | pycodestyle errors, incl. E501 line length |
| `F` | pyflakes: unused imports/variables, undefined names |
| `I` | import sorting (`known-first-party = ["fire_ocean"]`) |
| `UP` | pyupgrade to the py310 floor: `X \| None`, `collections.abc` imports, unquoted annotations |
| `B` | bugbear: mutable defaults, `zip()` without `strict=`, unused loop variables, etc. |
| `SIM` | simplifications, e.g. SIM105 `contextlib.suppress` |

One ignore: `SIM102` (collapsible nested `if`). In the HARU
checkers the nested form mirrors separate spec clauses and the
inner condition carries the explanatory comment; collapsing buys
nothing. Revisit if that stops being true.

Mypy (`[tool.mypy]`):

- `files = "fire_ocean/haru_*.py,fire_ocean/ultra_seal.py"` — a
  bare `mypy` checks exactly the gated modules.
- Strict override (`strict = true`: `disallow_untyped_defs`,
  `disallow_any_generics`, `warn_return_any`,
  `warn_unused_ignores`, `strict_equality`, `extra_checks`, …)
  for every HARU module plus `ultra_seal`. Modules are enumerated
  because mypy override patterns only allow `*` as a whole dotted
  component (`fire_ocean.haru_*` is rejected with a warning).
  **Adding a HARU module means adding it to this list.**
- `follow_imports = "silent"` — imported legacy modules are read
  for signatures, so call-site errors in HARU code are reported,
  but errors *inside* legacy modules are not. Without this, mypy
  on the five clean modules reported 120 errors in 21 files, only
  7 of them in the modules asked about. Explicitly listed files
  are always fully checked, so HARU modules importing each other
  are still cross-checked in a bare `mypy` run. Remove this once
  `files` covers the whole package.
- `ignore_missing_imports = true` — missing stubs / a minimal
  environment must not drown HARU findings. Trade-off: a typo'd
  third-party import is missed by mypy (ruff `F` still catches
  undefined names). Tighten per-module if a stubbed dependency
  becomes load-bearing.
- `python_version = "3.10"`, `show_error_codes = true`.

## Before / after

"Owned" = `haru_independent`, `haru_signed`, `haru_eval`,
`haru_graph_adapter`, `ultra_seal` (the modules fixed in this
pass). "All scoped" = `haru_*.py` + `ultra_seal.py` (20 files).

| Check | Before | After |
|---|---|---|
| ruff, owned | 113 | **0** |
| ruff, all scoped | 343 | 229 |
| mypy (strict), owned | 35 | **0** |
| mypy (strict), all scoped | 111 | 76 |

The ruff "before" uses the final config (with `SIM102` ignored);
with no ignore the initial count was 340 all-scoped / 116 owned.
All-scoped numbers moved during the snapshot due to concurrent
edits (a transient `F821` undefined name in `haru_context` appeared
and was resolved by its owner before the final count).

### Fixes made in the owned modules

- Ruff autofixes (safe fixes only): `Optional[X]`/`Union[...]`
  → `X | None` / `X | Y` (UP045/UP007), `typing.Callable/Iterable/
  Sequence/Mapping` → `collections.abc` (UP035), redundant
  `.encode("utf-8")` → `.encode()` (UP012). No behaviour change;
  all five modules already use `from __future__ import
  annotations`, and `X | Y` is valid at the py310 floor.
- `haru_signed`: SIM105 — best-effort `os.fchmod` now uses
  `contextlib.suppress(AttributeError, OSError)`.
- `ultra_seal`: every bare `dict` annotation → `dict[str, Any]`
  (16 `type-arg` errors); `Ledger.entries` local annotated.
  `load_manifest` now raises `UltraSealError` for non-dict JSON
  (previously `AttributeError` from `.get` on a list/str — a real
  robustness bug, now consistent with the wrong-format error).
- `haru_independent`: `_is_int` is now `TypeGuard[int]`, which
  lets mypy narrow span offsets (cleared 6 `operator` + 4
  `arg-type`); `_as_tuple` → `tuple[Any, ...] | None`.
- `haru_graph_adapter`: `Triple(...)` call sites narrow
  `str | None` fields explicitly. A manually constructed
  incomplete "fact" still raises `ValueError` from
  `to_native_triple` (same failure type as the native
  constructor) instead of inventing a field or dropping silently.
- `haru_eval`: dataset `cases` value narrowed through a local so
  the `list` branch and dict branch agree on type.

Tests for the edited modules: `test_haru_independent`,
`test_haru_signed`, `test_haru_eval`, `test_haru_graph_adapter`,
`test_ultra_seal` — 201 passed. Full suite not run in this pass.

## Remaining findings (coordinator's queue)

Not fixed here: these live in modules owned by other concurrent
work. Counts are the final snapshot above.

### Ruff, all scoped: 229

Mostly mechanical pyupgrade churn, safe to autofix per module
when its owner is ready: UP045 ×175, UP037 ×19, UP007 ×12,
UP035 ×7, UP012 ×1 (217 of 229 are `--fix`-able; 7 fixes are
marked unsafe — review those). By file: `haru_provenance` 35,
`haru_gate` 27, `haru_learning` 25, `haru_language` 24,
`haru_memory` 24, `haru_knowledge` 17, `haru_api` 15,
`haru_ops` 15, `haru_planning` 13, `haru_external` 9,
`haru_context`/`haru_structure`/`haru_types` 7 each,
`haru_backward` 3, `haru_reason` 1.

Worth a human look first (not style):

- `B905` `zip()` without `strict=` ×3 (`haru_gate` ×2,
  `haru_memory` ×1): silent truncation if lengths can diverge —
  decide `strict=True` vs an explicit `strict=False` with reason.
- `F401` unused imports ×2 in `haru_gate` (`re`,
  `claim_object_key` — the latter may be a deliberate re-export;
  if so, say so in `__all__`/a noqa with reason).
- `F841` unused variable `text` in `haru_language:1011` —
  confirm the assignment isn't a dropped check.
- `B007` unused loop variable `index` in `haru_gate`;
  `E501` one long line in `haru_language:22`;
  `I001` unsorted imports ×3 (`haru_api`, `haru_backward`,
  `haru_memory`); `SIM105` ×3 (`haru_external`, `haru_ops` ×2 —
  note one suppresses bare `Exception`, review before converting);
  `SIM108` ×1 (`haru_provenance`).

### Mypy strict, all scoped: 76

By code: `arg-type` 21, `type-arg` 17, `operator` 11,
`assignment` 8, `no-any-return` 4, `no-untyped-def` 3,
`unused-ignore` 2, `union-attr` 2, `type-var` 2,
`no-untyped-call` 2, `no-redef` 2, `var-annotated` 1,
`call-overload` 1. By file: `haru_gate` 25, `haru_provenance`
15, `haru_external` 9, `haru_learning` 6, `haru_language` 6,
`haru_memory` 4, `haru_context` 4, `haru_structure` 2, and 1
each in `haru_api`, `haru_backward`, `haru_knowledge`,
`haru_planning`, `haru_types`. (`haru_ops`, `haru_reason` and
the five owned modules are already mypy-clean.)

Suggested order, cheapest/highest-yield first:

1. `haru_gate._is_int` → `TypeGuard[int]` (same fix as
   `haru_independent`): expected to clear ~9 `operator` + 4
   `arg-type` span-offset errors.
2. Bare generics (`type-arg` ×17: `tuple` in gate/context/
   structure/types, `dict` in language/learning/planning) —
   annotate as `tuple[Any, ...]` / `dict[str, Any]` or better.
3. `haru_external`: `**dict[str, str]` splatted into
   `ExternalIngestResult` (7 `arg-type`) — type the dict as
   `dict[str, Any]` or construct fields explicitly.
4. `haru_provenance` cluster (~lines 455–551): `no-redef`,
   `union-attr`, `operator`, `assignment` around reused
   `own`/`roots` variables. Needs the owner's eye — may be mere
   annotation widening, may be a real logic slip; do not blanket
   `type: ignore`.
5. `haru_learning`: enum-or-str fields (`FailureOrigin | str`
   etc.) — narrow at construction or widen the dataclass fields
   deliberately; plus one `var-annotated`, one `no-untyped-def`.
6. `haru_api`/`haru_backward`: `list[Observation]` vs
   `list[str | Observation]` invariance — `Sequence[...]` on the
   callee side is the usual fix.
7. Leftovers: 2 `unused-ignore` (delete them), 3
   `no-untyped-def` (language/learning/memory; memory's also
   causes the 2 `no-untyped-call`), `no-any-return` ×4.

Known robustness note spotted while annotating (not a static
finding, not changed): `ultra_seal.Ledger.entries()` will raise
`AttributeError` downstream in `verify_chain` if a ledger line is
valid JSON but not an object. Decide whether that should be a
broken-chain result or an `UltraSealError`.

## CI suggestion (not applied)

`.github/workflows/ci.yml` was intentionally not edited in this
pass. Suggested addition once the coordinator agrees: a separate
job that gates on the clean subset now and reports (not gates)
the full scoped run, tightening to a hard gate when the queue
above reaches zero.

```yaml
  static-analysis:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7
      - uses: actions/setup-python@v7
        with:
          python-version: "3.12"
      - run: python -m pip install "ruff>=0.8,<1" "mypy>=1.10,<3" numpy
      # Hard gate: modules already clean.
      - run: >-
          ruff check fire_ocean/haru_independent.py
          fire_ocean/haru_signed.py fire_ocean/haru_eval.py
          fire_ocean/haru_graph_adapter.py fire_ocean/ultra_seal.py
      - run: >-
          mypy fire_ocean/haru_independent.py
          fire_ocean/haru_signed.py fire_ocean/haru_eval.py
          fire_ocean/haru_graph_adapter.py fire_ocean/ultra_seal.py
      # Report-only until the remaining queue is cleared; then
      # drop continue-on-error and the subset commands above.
      - run: ruff check fire_ocean/haru_*.py fire_ocean/ultra_seal.py
        continue-on-error: true
      - run: mypy
        continue-on-error: true
```

Pin exact tool versions in CI if a ruff/mypy release ever turns
the gate red without a code change; the ranges in the `dev`
extra are for local use.

## Expanding beyond HARU

Widen one module at a time: annotate it, add it to
`[tool.mypy] files` and the strict override list, fix its ruff
findings, then move on. Expect legacy modules to need real work
(whole-repo ruff ≈1,307; mypy with normal import following found
134 errors in 26 files when checking all HARU modules, most of
them in legacy dependencies). Only remove
`follow_imports = "silent"` when `files` covers the package.
