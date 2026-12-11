# Stage 8 — Continual Learning Foundations

Status: additive implementation on branch stage8/continual-learning. This is a
research foundation, not a production deployment or an autonomous AGI system.

## Architecture

- Episodic memory: SQLite with WAL journaling, full synchronous commits,
  foreign-key enforcement, busy timeout, schema versioning and integrity check.
  Observations retain source, timestamp, original text and tags.
- Discovery queue: persisted in the same database; candidate questions survive
  process restarts and are deterministically ranked.
- Metacognition: validates evidence counts and reports a transparent heuristic.
  The score is not calibrated and cannot establish truth.
- Evaluation: paired baseline/candidate comparison with minimum sample count,
  regression tolerance and per-item win/loss/tie counts.
- Coordinator: validates evidence metadata before committing an observation.
  It never writes claims into the existing relation graph and never deploys
  code changes automatically.

## Quick start

Use a dedicated SQLite database path. Do not point the new SQLite store at a
file containing JSONL records from an earlier prototype.

\`\`\`python
from fire_ocean import ContinualLearner

learner = ContinualLearner("data/fire_ocean_memory.sqlite3")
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
\`\`\`

## Persistence and operations

SQLite is chosen for atomic transactions and concurrent access without adding
a third-party runtime dependency. Back up the database using SQLite's backup
API or while the application is stopped; do not copy only the main database
file while WAL writes are active. Monitor database size and run
EpisodicMemory.integrity_check() during maintenance.

The current search implementation performs a case-folded scan in Python.
That is suitable for an initial prototype but should be replaced by a measured
index/search strategy before very large memory stores are deployed.

## Scientific and safety boundaries

1. An observation is an episode, not an automatically verified fact.
2. Source independence is supplied by the caller; this module does not infer it.
3. Discovery produces questions, never asserted facts.
4. Passing the configured evaluation gate is not proof of statistical
   significance or generalization. Keep a genuinely held-out evaluation set.
5. No self-modifying code, automatic deployment, or autonomous external
   actions are introduced.
6. Existing Stage 7 evaluation freeze files remain unchanged.
7. The store does not currently encrypt sensitive data at rest or implement
   retention/deletion policies. Do not store secrets or sensitive personal
   information in this research database.

## Tests

\`\`\`bash
python -m pip install -e ".[dev]"
python -m pytest tests/test_stage8.py -q
python -m pytest tests/ -q
\`\`\`

CI runs the complete test suite on Python 3.10–3.13. Merge only after the PR
checks pass and the behavior has been reviewed against the frozen evaluation.
