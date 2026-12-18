"""One research cycle across the existing Fire Ocean layers.

The cycle stores observations, traces the graph, fits competing
hypotheses on the training slice, freezes predictions, executes a
synthetic oracle, and writes an experiment journal.  It does not
accept a hypothesis, does not write ``discovered_rules``, and does
not retune the acceptance gate.

Held-out triples are not added to the graph and are not passed to
candidate search.  ``run_identification`` scores them only after
ranking.  The synthetic oracle is used only at execution time.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from .active_identification import SyntheticOracle, run_identification
from .evidence_trace import summarize_graph
from .graph import RelationGraph, Triple
from .limit_diagnosis import TRAIN_CONSISTENCY, WORD_LENGTH
from .memory import EpisodicMemory
from .memory_reversibility import roundtrip
from .records import SCHEMA_VERSION, envelope
from .reasoning_log import ReasoningLog
from .structure_search import SearchConfig
from .version import __version__


LAYERS = (
    "observation",
    "knowledge",
    "reasoning",
    "hypothesis",
    "evaluation",
    "active_identification",
    "memory",
    "orchestration",
)
_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


class CycleFailure(Exception):
    """A named layer stopped.  Later layers are not run."""

    def __init__(self, layer: str, message: str) -> None:
        self.layer = layer
        self.message = message
        super().__init__(message)


def run_research_cycle(
    train: list[Triple],
    held: list[Triple],
    entities: list[str],
    *,
    seed: int,
    experiment_id: str,
    dataset_id: str,
    journal_dir: str | Path,
    oracle_triples: list[Triple] | None = None,
    source: str = "synthetic",
    memory_path: str | Path | None = None,
    execute_limit: int = 4,
    fault_at: str | None = None,
) -> dict:
    """Run the cycle and write ``journal_dir/<experiment_id>.json``.

    A second call with the same id does not overwrite the file.
    ``hypothesis_accepted`` stays false.  Pipeline completion is not
    acceptance.
    """
    if fault_at is not None and fault_at not in LAYERS:
        raise ValueError(f"fault_at must name a layer, got {fault_at!r}")
    if isinstance(execute_limit, bool) or not isinstance(execute_limit, int) \
            or execute_limit < 0:
        raise ValueError("execute_limit must be a non-negative integer")
    _check_id(experiment_id)
    directory = Path(journal_dir)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{experiment_id}.json"
    if path.exists():
        return {
            "schema_version": SCHEMA_VERSION,
            "system_version": __version__,
            "experiment_id": experiment_id,
            "pipeline_status": "duplicate",
            "hypothesis_accepted": False,
            "persisted": False,
            "journal_path": str(path),
            "failure": {
                "layer": "orchestration",
                "error_type": "DuplicateExperiment",
                "message": "this experiment_id is already stored",
            },
        }
    state = _blank(
        experiment_id=experiment_id, seed=seed, dataset_id=dataset_id,
        source=source, journal_path=str(path))
    log = ReasoningLog()
    graph = RelationGraph()
    try:
        _guard("observation", fault_at)
        observations = _observe(state, train, held, source)
        _guard("knowledge", fault_at)
        _store_graph(state, graph, observations, log)
        _guard("reasoning", fault_at)
        _reason(state, graph, log)
        _guard("hypothesis", fault_at)
        _check_gate()
        identification = run_identification(
            train, list(entities), seed=seed, experiment_id=experiment_id,
            oracle=None if oracle_triples is None else SyntheticOracle(oracle_triples),
            held=held, execute_limit=execute_limit)
        _hypothesis_layer(state, identification)
        _guard("evaluation", fault_at)
        _evaluation_layer(state, identification)
        _guard("active_identification", fault_at)
        _active_layer(state, graph, identification, source)
        _guard("memory", fault_at)
        _memory_layer(state, log, seed, memory_path, experiment_id)
        _guard("orchestration", fault_at)
        state["pipeline_status"] = "completed"
        if any(item["status"] == "unmeasured" for item in state["layers"]):
            state["pipeline_status"] = "incomplete"
    except CycleFailure as exc:
        _fail(state, exc.layer, "CycleFailure", exc.message)
    except Exception as exc:
        layer = state["current_layer"]
        _fail(state, layer, type(exc).__name__, str(exc)[:500])
    state["hypothesis_accepted"] = False
    state["reasoning_log"] = log.records
    state.pop("current_layer", None)
    _persist(state, path)
    return state


def load_experiment(path: str | Path) -> dict:
    """Read one journal.  A corrupt file raises and is not repaired."""
    text = Path(path).read_text(encoding="utf-8")
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError("experiment journal is not valid JSON") from exc
    if not isinstance(payload, dict) or payload.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("experiment journal schema is not version 1")
    return payload


def comparable(report: dict) -> dict:
    """Drop wall-clock fields and experiment ids so two runs can be compared."""
    def walk(value):
        if isinstance(value, dict):
            return {
                key: walk(item)
                for key, item in value.items()
                if key not in {
                    "created_at", "prediction_timestamp", "journal_path",
                    "episode_id", "observed_at", "experiment_id",
                }
            }
        if isinstance(value, list):
            return [walk(item) for item in value]
        return value
    kept = walk(report)
    # A duplicate-experiment report carries no records; comparing it
    # must not raise.
    kept["records"] = [
        item for item in kept.get("records", [])
        if isinstance(item, dict)
        and item.get("record_type") not in {"Experiment", "ExperimentResult"}
    ]
    return kept


def _blank(*, experiment_id, seed, dataset_id, source, journal_path) -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "system_version": __version__,
        "experiment_id": experiment_id,
        "seed": seed,
        "dataset_id": dataset_id,
        "source": source,
        "pipeline_status": "running",
        "hypothesis_accepted": False,
        "persisted": False,
        "journal_path": journal_path,
        "current_layer": "observation",
        "failure": None,
        "layers": [{"name": name, "status": "pending", "detail": {}} for name in LAYERS],
        "records": [],
        "discovered_rules": [],
        "supported_emitted": False,
        "gate": {
            "train_consistency": TRAIN_CONSISTENCY,
            "word_length": WORD_LENGTH,
            "min_conditional": SearchConfig().min_conditional,
            "min_coverage": SearchConfig().min_coverage,
            "min_answered": SearchConfig().min_answered,
            "margin": SearchConfig().margin,
        },
    }


def _layer(state: dict, name: str) -> dict:
    state["current_layer"] = name
    for item in state["layers"]:
        if item["name"] == name:
            return item
    raise CycleFailure(name, "layer is not in the cycle")


def _guard(name: str, fault_at: str | None) -> None:
    if fault_at == name:
        raise CycleFailure(name, "injected fault")


def _fail(state: dict, layer: str, error_type: str, message: str) -> None:
    state["pipeline_status"] = "failed"
    state["failure"] = {
        "layer": layer, "error_type": error_type, "message": message}
    found = False
    for item in state["layers"]:
        if item["name"] == layer and not found:
            item["status"] = "failed"
            item["detail"]["error_type"] = error_type
            item["detail"]["message"] = message
            found = True
        elif found and item["status"] == "pending":
            item["status"] = "not_run"


def _add_record(cycle: dict, **kwargs) -> dict:
    record = envelope(**kwargs)
    cycle["records"].append(record)
    return record


def _check_id(experiment_id: str) -> None:
    if not isinstance(experiment_id, str) or _ID_RE.fullmatch(experiment_id) is None:
        raise ValueError("experiment_id must be a short safe token")


def _check_gate() -> None:
    config = SearchConfig()
    if (WORD_LENGTH != 3 or TRAIN_CONSISTENCY != 0.999
            or config.min_conditional != 1.0 or config.min_coverage != 0.5
            or config.min_answered != 3 or config.margin != 0.05):
        raise CycleFailure("hypothesis", "the frozen acceptance gate changed")


def _observe(state, train, held, source: str) -> list[Triple]:
    layer = _layer(state, "observation")
    train_rows = _require_triples(train, "train")
    held_rows = _require_triples(held, "held")
    overlap = {(item.subject, item.relation, item.obj) for item in train_rows} \
        & {(item.subject, item.relation, item.obj) for item in held_rows}
    if overlap:
        raise CycleFailure(
            "observation", "a training triple is also in the held-out list")
    seen: dict[tuple[str, str], str] = {}
    duplicates = 0
    conflicts = 0
    for item in train_rows:
        key = (item.subject, item.relation)
        previous = seen.get(key)
        if previous is None:
            seen[key] = item.obj
        elif previous == item.obj:
            duplicates += 1
        else:
            conflicts += 1
        _add_record(
            state, record_id=f"obs-{len(state['records']):04d}",
            record_type="Observation", experiment_id=state["experiment_id"],
            seed=state["seed"], dataset_id=state["dataset_id"], source=source,
            state="observed",
            payload={
                "subject": item.subject, "relation": item.relation,
                "obj": item.obj, "inferred": False,
                "split": "train",
            })
    for item in held_rows:
        _add_record(
            state, record_id=f"obs-{len(state['records']):04d}",
            record_type="Observation", experiment_id=state["experiment_id"],
            seed=state["seed"], dataset_id=state["dataset_id"],
            source="held-out-unfetched", state="unfetched",
            payload={
                "subject": item.subject, "relation": item.relation,
                "obj": item.obj, "inferred": False, "split": "held",
                "note": "listed for later scoring; not stored as a fact",
            })
    layer["status"] = "completed"
    layer["detail"] = {
        "train_count": len(train_rows),
        "held_count": len(held_rows),
        "duplicate_train_keys": duplicates,
        "conflicting_train_keys": conflicts,
        "held_stored_as_facts": 0,
    }
    return train_rows


def _require_triples(items, label: str) -> list[Triple]:
    if not isinstance(items, list):
        raise CycleFailure("observation", f"{label} must be a list of triples")
    rows = []
    for item in items:
        if not isinstance(item, Triple):
            raise CycleFailure("observation", f"{label} contains a non-triple")
        if item.inferred:
            raise CycleFailure(
                "observation", f"{label} contains an inferred triple")
        rows.append(item)
    return rows


def _store_graph(state, graph: RelationGraph, train: list[Triple],
                 log: ReasoningLog) -> None:
    layer = _layer(state, "knowledge")
    for item in train:
        graph.add(item)
    summary = summarize_graph(graph)
    if summary["inferred_edges"] != 0 or summary["causal_claim"] is not False:
        raise CycleFailure("knowledge", "observed facts were stored as inferences")
    entities = sorted(graph.entities)
    relations = sorted(graph.relations)
    for name in entities:
        _add_record(
            state, record_id=f"ent-{name}", record_type="Entity",
            experiment_id=state["experiment_id"], seed=state["seed"],
            dataset_id=state["dataset_id"], source=state["source"],
            state="observed", payload={"name": name})
    for name in relations:
        _add_record(
            state, record_id=f"rel-{name}", record_type="Relation",
            experiment_id=state["experiment_id"], seed=state["seed"],
            dataset_id=state["dataset_id"], source=state["source"],
            state="observed", payload={"name": name})
    log.append("knowledge", summary)
    layer["status"] = "completed"
    layer["detail"] = summary


def _reason(state, graph: RelationGraph, log: ReasoningLog) -> None:
    layer = _layer(state, "reasoning")
    target = graph.stored()[0].obj if graph.stored() else ""
    explanation = graph.backward_paths(target) if target else None
    payload = {
        "target": target,
        "path_count": 0 if explanation is None else len(explanation.paths),
        "causal_claim": False if explanation is None else explanation.causal_claim,
        "inferred_cycle_count": layer_detail_cycles(graph),
    }
    if explanation is not None and explanation.causal_claim:
        raise CycleFailure("reasoning", "an explanation claimed causation")
    log.append("reasoning", payload)
    _add_record(
        state, record_id="trace-backward", record_type="ReasoningTrace",
        experiment_id=state["experiment_id"], seed=state["seed"],
        dataset_id=state["dataset_id"], source="relation-graph",
        state="recorded", payload=payload)
    layer["status"] = "completed"
    layer["detail"] = payload


def layer_detail_cycles(graph: RelationGraph) -> int:
    return int(summarize_graph(graph)["inferred_cycle_count"])


def _hypothesis_layer(state, identification: dict) -> None:
    layer = _layer(state, "hypothesis")
    if identification.get("status") != "measured":
        layer["status"] = "unmeasured"
        layer["detail"] = {
            "reason": identification.get("reason", "identification was not measured")}
        state["discovered_rules"] = []
        state["supported_emitted"] = False
        return
    state["discovered_rules"] = list(identification["discovered_rules"])
    state["supported_emitted"] = bool(identification["supported_emitted"])
    if state["discovered_rules"] or state["supported_emitted"]:
        raise CycleFailure(
            "hypothesis", "the cycle emitted support or a discovered rule")
    names = sorted({
        pair["hypothesis_id_a"] for pair in identification["pairs"]} | {
        pair["hypothesis_id_b"] for pair in identification["pairs"]})
    for name in names:
        _add_record(
            state, record_id=f"hyp-{_slug(name)}", record_type="Hypothesis",
            experiment_id=state["experiment_id"], seed=state["seed"],
            dataset_id=state["dataset_id"], source="structure-search",
            state=identification["audit_status"],
            payload={"hypothesis_id": name, "accepted": False})
    for index, pair in enumerate(identification["pairs"]):
        _add_record(
            state, record_id=f"cmp-{index:04d}",
            record_type="HypothesisComparison",
            experiment_id=state["experiment_id"], seed=state["seed"],
            dataset_id=state["dataset_id"], source="active-identification",
            state="compared", payload=pair)
    layer["status"] = "completed"
    layer["detail"] = {
        "audit_status": identification["audit_status"],
        "pair_count": len(identification["pairs"]),
        "identifiability": identification["identifiability"],
        "commitment": "withheld",
    }


def _evaluation_layer(state, identification: dict) -> None:
    layer = _layer(state, "evaluation")
    if identification.get("status") != "measured":
        layer["status"] = "unmeasured"
        layer["detail"] = {"reason": identification.get("reason")}
        return
    metrics = identification["metrics"]
    payload = {
        "prediction_accuracy": metrics["prediction_accuracy"],
        "prediction_coverage": metrics["prediction_coverage"],
        "identifiability_improvement": metrics["identifiability_improvement"],
        "score_kind": metrics["score_kind"],
        "held_out_rows": [
            {
                "hypothesis_id_a": pair["hypothesis_id_a"],
                "hypothesis_id_b": pair["hypothesis_id_b"],
                "held_out_consistency_a": pair["held_out_consistency_a"],
                "held_out_consistency_b": pair["held_out_consistency_b"],
            }
            for pair in identification["pairs"]
        ],
        "note": "held-out consistency is attached after candidate ranking",
    }
    _add_record(
        state, record_id="eval-cycle", record_type="EvaluationResult",
        experiment_id=state["experiment_id"], seed=state["seed"],
        dataset_id=state["dataset_id"], source="active-identification",
        state="measured", payload=payload)
    layer["status"] = "completed"
    layer["detail"] = payload


def _active_layer(state, graph: RelationGraph, identification: dict,
                  source: str) -> None:
    layer = _layer(state, "active_identification")
    if identification.get("status") != "measured":
        layer["status"] = "unmeasured"
        layer["detail"] = {"reason": identification.get("reason")}
        return
    for candidate in identification["candidates"]:
        _add_record(
            state, record_id=candidate["candidate_id"],
            record_type="ObservationCandidate",
            experiment_id=state["experiment_id"], seed=state["seed"],
            dataset_id=state["dataset_id"], source="active-identification",
            state=candidate["state"],
            payload={
                "conditions": candidate["conditions"],
                "priority": candidate["priority"],
                "reason": candidate["reason"],
                "score_kind": candidate["score_kind"],
                "predictions": candidate["predictions"],
                "outcome": candidate["outcome"],
                "observation_source": candidate["source"],
            })
        if candidate["state"] == "EXECUTED" and candidate["outcome"] is not None:
            graph.add(Triple(
                candidate["conditions"]["subject"],
                candidate["conditions"]["relation"],
                candidate["outcome"]))
            _add_record(
                state, record_id=f"acq-{candidate['candidate_id']}",
                record_type="Evidence",
                experiment_id=state["experiment_id"], seed=state["seed"],
                dataset_id=state["dataset_id"], source=source,
                state="acquired", parent_id=candidate["candidate_id"],
                payload={
                    "subject": candidate["conditions"]["subject"],
                    "relation": candidate["conditions"]["relation"],
                    "obj": candidate["outcome"],
                    "inferred": False,
                })
    for prediction in identification["frozen_predictions"]:
        _add_record(
            state, record_id=prediction["prediction_id"],
            record_type="Prediction",
            experiment_id=state["experiment_id"], seed=state["seed"],
            dataset_id=state["dataset_id"], source="prediction-ledger",
            state=prediction["prediction_status"],
            parent_id=prediction["candidate_id"], payload=prediction)
    layer["status"] = "completed"
    layer["detail"] = {
        "metrics": identification["metrics"],
        "state_history": identification["state_history"],
        "comparisons": identification["comparisons"],
        "graph_edges_after_acquisition": len(graph),
    }


def _memory_layer(state, log: ReasoningLog, seed: int,
                  memory_path, experiment_id: str) -> None:
    layer = _layer(state, "memory")
    reservoir = roundtrip(seed=seed, steps=3, n_per_block=4)
    log.append("reservoir", {
        "verdict": reservoir["verdict"],
        "hypothesis_score_used": reservoir["hypothesis_score_used"],
    })
    episode_id = None
    if memory_path is not None:
        memory = EpisodicMemory(memory_path)
        text = (
            f"experiment {experiment_id} seed {seed} "
            f"pipeline {state['pipeline_status']}"
        )
        episode = memory.append(
            text, source="research-cycle", tags=("research-cycle", experiment_id))
        episode_id = episode.episode_id
        if memory.search(experiment_id) == []:
            raise CycleFailure("memory", "the episode was not readable after append")
    _add_record(
        state, record_id="mem-cycle", record_type="MemoryRecord",
        experiment_id=state["experiment_id"], seed=state["seed"],
        dataset_id=state["dataset_id"], source="research-cycle",
        state="recorded",
        payload={
            "reasoning_log_length": len(log.records),
            "episode_id": episode_id,
            "reservoir_verdict": reservoir["verdict"],
            "float_tolerance_used": reservoir["float_tolerance_used"],
            "features_used": reservoir["features_used"],
            "hypothesis_score_used": reservoir["hypothesis_score_used"],
        })
    layer["status"] = "completed"
    layer["detail"] = {
        "episode_id": episode_id,
        "reservoir": reservoir,
        "reasoning_log_length": len(log.records),
    }


def _persist(state: dict, path: Path) -> None:
    orchestration = _layer(state, "orchestration")
    result = envelope(
        record_id=f"result-{state['experiment_id']}",
        record_type="ExperimentResult",
        experiment_id=state["experiment_id"], seed=state["seed"],
        dataset_id=state["dataset_id"], source=state["source"],
        state=state["pipeline_status"],
        payload={
            "hypothesis_accepted": False,
            "failure": state["failure"],
            "layers": [item["name"] + ":" + item["status"] for item in state["layers"]],
        })
    experiment = envelope(
        record_id=f"exp-{state['experiment_id']}",
        record_type="Experiment",
        experiment_id=state["experiment_id"], seed=state["seed"],
        dataset_id=state["dataset_id"], source=state["source"],
        state=state["pipeline_status"],
        payload={
            "dataset_id": state["dataset_id"],
            "system_version": __version__,
            "schema_version": SCHEMA_VERSION,
        })
    state["records"].extend([experiment, result])
    if state["failure"] and state["failure"]["layer"] == "orchestration":
        orchestration["status"] = "failed"
    elif orchestration["status"] in {"pending", "not_run"}:
        orchestration["status"] = "completed"
        orchestration["detail"] = {"wrote_journal": True}
    state["persisted"] = True
    temporary = path.with_suffix(".json.tmp")
    try:
        temporary.write_text(
            json.dumps(state, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8")
        temporary.replace(path)
    except OSError as exc:
        state["pipeline_status"] = "failed"
        state["persisted"] = False
        orchestration["status"] = "failed"
        state["failure"] = {
            "layer": "orchestration",
            "error_type": type(exc).__name__,
            "message": "the journal could not be written",
        }
        return
    state["journal_path"] = str(path)


def _slug(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", name)
    return cleaned[:80] or "unnamed"


def _cmd_status() -> int:
    config = SearchConfig()
    print(f"fire-ocean {__version__}")
    print("schema", SCHEMA_VERSION)
    print("layers", ", ".join(LAYERS))
    print(
        "gate",
        f"train_consistency={TRAIN_CONSISTENCY}",
        f"word_length={WORD_LENGTH}",
        f"min_conditional={config.min_conditional}",
        f"min_coverage={config.min_coverage}",
        f"min_answered={config.min_answered}",
        f"margin={config.margin}",
    )
    print("external_observation", "not_implemented")
    print("hypothesis_acceptance_by_this_cycle", "disabled")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    from .heldout_families import make_bitflip_world, make_cycle_world
    from .representation_holdout import random_split
    if args.world == "cycle":
        world = make_cycle_world(args.seed, n=6)
    elif args.world == "bitflip":
        world = make_bitflip_world(args.seed, dim=2)
    else:
        raise SystemExit(f"unknown world {args.world}")
    train, held = random_split(world.task, args.seed, 0.5)
    report = run_research_cycle(
        train, held, world.entities, seed=args.seed,
        experiment_id=args.experiment_id,
        dataset_id=f"synthetic-{world.family}-n{len(world.entities)}",
        journal_dir=args.journal_dir, oracle_triples=world.task,
        source="synthetic", execute_limit=4)
    print(report["journal_path"])
    print(report["pipeline_status"])
    print("hypothesis_accepted", report["hypothesis_accepted"])
    if report["pipeline_status"] == "completed":
        return 0
    if report["pipeline_status"] == "duplicate":
        return 2
    return 1


def _cmd_show(args: argparse.Namespace) -> int:
    report = load_experiment(args.path)
    print(report["experiment_id"], report["pipeline_status"])
    for layer in report["layers"]:
        print(layer["name"], layer["status"])
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fire Ocean v0.1 research cycle")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("status", help="バージョン、レイヤー、凍結したゲートを表示する")
    run = sub.add_parser("run", help="合成世界で研究サイクルを1回実行する")
    run.add_argument("--seed", type=int, default=400)
    run.add_argument("--world", choices=("cycle", "bitflip"), default="cycle")
    run.add_argument("--experiment-id", default=None)
    run.add_argument("--journal-dir", default="examples/v01_runs")
    show = sub.add_parser("show", help="保存した実験ジャーナルを読む")
    show.add_argument("path")
    args = parser.parse_args(argv)
    if args.command == "status":
        return _cmd_status()
    if args.command == "run":
        if args.experiment_id is None:
            args.experiment_id = f"{args.world}-seed-{args.seed}"
        return _cmd_run(args)
    return _cmd_show(args)


if __name__ == "__main__":
    raise SystemExit(main())
