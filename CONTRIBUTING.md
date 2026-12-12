# Contributing to Fire Ocean

Fire Ocean is a personal research prototype. Contributions, issues, and
adversarial evaluations are welcome, but please keep the project's
measurement discipline:

## Setup

```bash
pip install -e ".[dev]"
python -m pytest tests/ -q
```

Python 3.10–3.13 are tested in CI. The only runtime dependency is
numpy.

## Ground rules

- **Fixture vs. real world stay separate.** Small-fixture success is
  not evidence of real-environment validity. Report the two apart,
  and state what remains unverified.
- **Do not overclaim.** This is not AGI and not a production system.
  Negative results are reported with the same prominence as positive
  ones.
- **Frozen evaluation.** `docs/evaluation-freeze.md` lists files
  whose sha256 is checked by tests
  (`fire_ocean/web_cycle.py`, `fire_ocean/adversarial.py`,
  `fire_ocean/heldout_attacks.py`, `fire_ocean/truth_discovery.py`,
  `fire_ocean/comparison.py`). Changing them fails the freeze test on
  purpose: unfreeze explicitly in that document instead of drifting
  silently. The held-out attack set must not be used to tune the
  defense.
- **No secrets in the repo.** API keys (e.g. Google CSE) come from
  environment variables only. `.env` and `*.key` are gitignored;
  keep it that way.
- **Behavior changes need tests.** New behavior gets a test; changed
  behavior gets its test updated in the same change, with the reason
  stated.

## Layout

- `fire_ocean/` — the package (graph, reservoir, model, web cycle,
  sources, evaluation, adversarial fixtures).
- `examples/` — runnable demos and evaluation scripts.
- `tests/` — consolidated test files (`test_core.py`,
  `test_web.py`, `test_adversarial.py`, `test_evaluation.py`,
  `test_weakness.py`).
- `docs/evaluation-freeze.md` — the frozen evaluation contract.

## License

GPL-3.0. By contributing you agree your contribution is licensed
under the same terms.
