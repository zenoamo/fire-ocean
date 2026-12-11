# Stage 8 — Continual Learning Foundations

Status: initial additive implementation on `stage8/continual-learning`.

Stage 8 adds a reviewable learning loop without changing the existing Stage 7
knowledge cycle or the frozen adversarial evaluation implementation.

## Modules

- `fire_ocean/memory.py`: append-only JSONL episodic memory. Each episode
  retains its timestamp, source, text and tags. Malformed records fail closed.
- `fire_ocean/metacognition.py`: transparent evidence bookkeeping. Evidence
  quantity, independent-source count and contradictions remain separate.
  Its score is a heuristic, not a calibrated probability or truth verdict.
- `fire_ocean/discovery.py`: deterministic queue of questions ranked by
  uncertainty multiplied by expected information gain. Candidates are
  questions, never asserted facts.
- `fire_ocean/learning_eval.py`: paired baseline/candidate accuracy gate with
  a minimum sample requirement and explicit regression tolerance.
- `fire_ocean/continual.py`: coordinator that records observations, queues
  questions and evaluates proposed changes. It does not silently modify the
  relation graph or deploy a candidate.

## Minimal example

```python
from fire_ocean.continual import ContinualLearner

learner = ContinualLearner("data/episodes.jsonl")
cycle = learner.observe(
    "Reservoir state was reversible in this experiment.",
    source="experiment:run-001",
    tags=("reservoir", "reversibility"),
)
print(cycle.assessment.status)

learner.ask_about(
    "reservoir state",
    "depends_on",
    uncertainty=0.8,
    expected_information_gain=0.7,
)
print(learner.discovery.next_candidates())
```

## Safety and scientific boundaries

1. An observation is stored as an episode; it is not automatically a fact.
2. A confidence heuristic does not establish correctness.
3. Discovery creates questions; evidence must be collected and assessed before
   graph ingestion.
4. Evaluation acceptance means only that the candidate passed the configured
   fixture. It is not proof of general improvement.
5. No self-modifying code, automatic deployment, or autonomous external
   actions are introduced by this stage.
6. Keep the Stage 7 evaluation freeze intact. Any future change to frozen
   files requires an explicit unfreeze record and a fresh comparison run.

## Tests

Run the additive tests with:

```bash
pytest -q tests/test_stage8.py
```

Run the full existing suite before proposing integration with the main
knowledge cycle. This initial connector session can create commits on GitHub,
but cannot execute the repository's Python test suite; test results must be
recorded from a Python environment with the project dependencies installed.
