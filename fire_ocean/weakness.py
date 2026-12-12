"""Measurements against the limits named in the autonomy rounds.

Nothing here is a claim of general intelligence.  The hypothesis
class, the acceptance gate, the information-gain estimator, and
the evidence book are human-designed.  What is measured is which
of those pieces predict held-out observations, which priors can
be removed, and which failures remain.

The probe split and the self-improvement test worlds are not
inputs to selection.  ``select_configuration`` does not take
them.
"""

from __future__ import annotations

from dataclasses import dataclass

from .autonomy2 import active_sparse_observation, select_schema
from .evidence_book import (EvidenceBook, binary_association,
                            intervention_report)
from .generalization import make_group_shift_world
from .heldout_families import (make_bitflip_world, make_cycle_world,
                               make_random_maps, make_reflection_world,
                               make_torus_world)
from .structure_search import (SearchConfig, SearchResult,
                               cross_search, observe_eig,
                               observe_random, prior_ablation,
                               score_observations, search_structure,
                               split_three)
from .text_transfer import run_text_transfer


TRAIN_FRAC = 0.6
VAL_FRAC = 0.2


def _eval_world(world, seed: int,
                config: SearchConfig | None = None) -> SearchResult:
    train, val, probe = split_three(
        world.task, seed, TRAIN_FRAC, VAL_FRAC)
    return search_structure(
        train, val, probe, world.entities, config=config, seed=seed)


def _old_schema_accuracy(world, seed: int) -> float:
    train, val, probe = split_three(
        world.task, seed, TRAIN_FRAC, VAL_FRAC)
    choice = select_schema(train + val, world.entities, probe, seed=seed)
    if not probe:
        return 0.0
    return sum(p == q.obj for p, q in zip(choice.predictions, probe)) \
        / len(probe)


def structure_report(seeds: range | tuple = tuple(range(8))
                     ) -> dict[str, dict[str, float]]:
    """Predictive search versus the block/cyclic/composition menu."""
    makers = {
        "bitflip": make_bitflip_world,
        "torus": make_torus_world,
        "cycle": make_cycle_world,
        "reflection": make_reflection_world,
        "random": make_random_maps,
    }
    out: dict[str, dict[str, float]] = {}
    for name, maker in makers.items():
        accepted = acc = cond = cov = old = gap = 0.0
        cond_when = when_n = 0.0
        details: dict[str, float] = {}
        for seed in seeds:
            result = _eval_world(maker(seed), seed)
            accepted += float(result.accepted)
            acc += result.test_accuracy
            cond += result.test_conditional
            cov += result.test_coverage
            gap += result.posterior_gap
            old += _old_schema_accuracy(maker(seed), seed)
            if result.test_coverage > 0:
                cond_when += result.test_conditional
                when_n += 1
            if result.accepted:
                details[result.detail] = details.get(result.detail, 0) + 1
        n = float(len(tuple(seeds)))
        out[name] = {
            "accepted_rate": accepted / n,
            "accuracy": acc / n,
            "conditional": cond / n,
            "conditional_when_answering":
                cond_when / when_n if when_n else 0.0,
            "coverage": cov / n,
            "posterior_gap": gap / n,
            "old_schema_accuracy": old / n,
        }
        if name == "bitflip":
            out[name]["detail_2x2x2_rate"] = details.get("2x2x2", 0) / n
        if name == "torus":
            out[name]["detail_4x4_rate"] = details.get("4x4", 0) / n
        if name == "cycle":
            out[name]["detail_8_rate"] = details.get("8", 0) / n
    return out


def ablation_report(seed: int = 0) -> dict[str, dict[str, float]]:
    group = make_group_shift_world(
        seed, n_entities=18, n_groups=3)
    bit = make_bitflip_world(seed)
    out = {}
    for name, world in (("group", group), ("bitflip", bit)):
        train, val, probe = split_three(
            world.task, seed, TRAIN_FRAC, VAL_FRAC)
        out[name] = {
            key: value["accuracy"]
            for key, value in prior_ablation(
                train + val, probe, world.entities, seed=seed).items()
        }
    return out


def observation_report(seeds: range | tuple = (0, 1, 2),
                       budgets: tuple[int, ...] = (4, 8)
                       ) -> dict[str, dict[str, float]]:
    """Information gain versus random and the existing cover/bridge rule.

    The score is posterior translation accuracy on the sealed probe.
    Gain of zero falls back to a coverage rule; that is not counted
    as information gain.
    """
    out: dict[str, dict[str, float]] = {}
    for budget in budgets:
        totals = {"eig": 0.0, "random": 0.0, "cover_bridge": 0.0}
        for seed in seeds:
            world = make_bitflip_world(seed)
            train, val, probe = split_three(
                world.task, seed, TRAIN_FRAC, VAL_FRAC)
            pool = train + val
            chosen = {
                "eig": observe_eig(pool, world.entities, budget),
                "random": observe_random(pool, budget, seed),
                "cover_bridge": active_sparse_observation(
                    pool, world.entities, budget, seed=seed),
            }
            probe_keys = {(t.subject, t.relation) for t in probe}
            for name, observed in chosen.items():
                assert not ({(t.subject, t.relation) for t in observed}
                            & probe_keys)
                totals[name] += score_observations(
                    observed, probe, world.entities)["accuracy"]
        n = float(len(tuple(seeds)))
        out[f"budget_{budget}"] = {k: v / n for k, v in totals.items()}
    return out


@dataclass
class SelectionLog:
    chosen: SearchConfig
    scores: dict[str, float]
    validation_seeds: tuple[int, ...]
    proposals: tuple[str, ...]


def _worlds(seed: int):
    return (
        ("bitflip", make_bitflip_world(seed), seed),
        ("torus", make_torus_world(seed), seed),
        ("cycle", make_cycle_world(seed), seed),
        ("reflection", make_reflection_world(seed), seed),
        ("random", make_random_maps(seed), seed),
    )


def _validation_score(config: SearchConfig, seed: int) -> float:
    """Mean validation utility.  Probe triples are not passed in."""
    total = 0.0
    n = 0
    for _name, world, world_seed in _worlds(seed):
        train, val, _probe = split_three(
            world.task, world_seed, TRAIN_FRAC, VAL_FRAC)
        result = search_structure(
            train, val, [], world.entities, config=config, seed=world_seed)
        total += result.val_utility if result.accepted else 0.0
        n += 1
    return total / n


def select_configuration(validation_seed: int,
                         initial: SearchConfig | None = None
                         ) -> SelectionLog:
    """Pick a config from validation worlds only.

    The initial config may use only cyclic groups.  A proposal is
    kept when its validation score is strictly higher.  One
    proposal disables every structural family; that regression is
    part of the log and is not selected when its score is lower.
    """
    initial = initial or SearchConfig(max_factors=1)
    candidates: list[tuple[str, SearchConfig]] = [
        ("initial_cyclic_only", initial),
        ("all_abelian_groups", SearchConfig()),
        ("no_structure", SearchConfig(
            use_translation=False, use_block=False,
            use_merge=False, use_composition=False)),
    ]
    scores = {name: _validation_score(config, validation_seed)
              for name, config in candidates}
    # Higher validation score wins.  A tie keeps the initial
    # config, so an equal score is not recorded as an improvement.
    _best_name, best_config = max(
        candidates,
        key=lambda item: (
            scores[item[0]], item[0] == "initial_cyclic_only"))
    return SelectionLog(
        chosen=best_config,
        scores=scores,
        validation_seeds=(validation_seed,),
        proposals=tuple(name for name, _config in candidates),
    )


def evaluate_configuration(config: SearchConfig,
                           test_seeds: tuple[int, ...]
                           ) -> dict[str, float]:
    """Score a frozen config.  Not used by ``select_configuration``."""
    acc = cond = accepted = 0.0
    n = 0
    for seed in test_seeds:
        for maker in (make_bitflip_world, make_torus_world):
            result = _eval_world(maker(seed), seed, config)
            acc += result.test_accuracy
            cond += result.test_conditional
            accepted += float(result.accepted)
            n += 1
    return {
        "accuracy": acc / n,
        "conditional": cond / n,
        "accepted_rate": accepted / n,
        "n": float(n),
    }


def self_improvement_report(validation_seeds: tuple[int, ...] = (0, 1),
                            test_seeds: tuple[int, ...] = (10, 11)
                            ) -> dict[str, dict[str, float]]:
    if set(validation_seeds) & set(test_seeds):
        raise ValueError("validation seeds and test seeds overlap")
    out: dict[str, dict[str, float]] = {}
    for seed in validation_seeds:
        log = select_configuration(seed)
        if seed in test_seeds:
            raise ValueError("test seed used during selection")
        chosen_factors = -1 if log.chosen.max_factors is None \
            else log.chosen.max_factors
        out[f"val_seed_{seed}"] = {
            "initial": log.scores["initial_cyclic_only"],
            "all_abelian_groups": log.scores["all_abelian_groups"],
            "no_structure": log.scores["no_structure"],
            "chose_all_groups": 1.0 if chosen_factors < 0 else 0.0,
            "rejected_no_structure": 1.0 if log.scores["no_structure"]
            < log.scores["all_abelian_groups"] else 0.0,
        }
        frozen = evaluate_configuration(log.chosen, test_seeds)
        # Same test seeds for both runs: the second call repeats the
        # measurement.  Stored once under the run so a reader can see
        # that selection differed or not.  The test worlds are not
        # an argument of select_configuration.
        out[f"val_seed_{seed}"].update({
            f"test_{key}": value for key, value in frozen.items()
        })
    return out


def demonstration_intervention() -> dict:
    """A correlation that an intervention removes.

    Rain and umbrella move together in the observational table.
    Forcing the umbrella on, while rain still varies, removes the
    association.  The report's causal flag stays false either way.
    """
    observational = (
        [{"rain": 1, "umbrella": 1} for _ in range(4)]
        + [{"rain": 0, "umbrella": 0} for _ in range(4)])
    intervened = [
        {"rain": 1, "umbrella": 1},
        {"rain": 1, "umbrella": 1},
        {"rain": 0, "umbrella": 1},
        {"rain": 0, "umbrella": 1},
    ]
    report = intervention_report(
        observational, intervened, "rain", "umbrella", "umbrella")
    report["observational_phi"] = binary_association(
        observational, "rain", "umbrella")
    return report


def contradiction_demonstration() -> dict[str, float]:
    book = EvidenceBook()
    for copy in range(5):
        book.add("term", "is_a", "wrong", source_id="a",
                 copy_id=str(copy))
    book.add("term", "is_a", "right", source_id="b", copy_id="0")
    tied = book.predict("term", "is_a")
    book.add("term", "is_a", "right", source_id="c", copy_id="0")
    decided = book.predict("term", "is_a")
    return {
        "duplicates_ignored": float(book.duplicates_ignored),
        "support_wrong": float(book.independent_support(
            "term", "is_a", "wrong")),
        "support_right_after_third": float(book.independent_support(
            "term", "is_a", "right")),
        "tied_abstained": 1.0 if tied[0] is None else 0.0,
        "decided_right": 1.0 if decided[0] == "right" else 0.0,
        "n_contradictions": float(len(book.contradictions())),
        "causal_claim": 1.0 if book.causal_claim else 0.0,
    }


def run_weakness(structure_seeds: tuple[int, ...] = tuple(range(8)),
                 observation_seeds: tuple[int, ...] = (0, 1, 2),
                 validation_seeds: tuple[int, ...] = (0, 1),
                 test_seeds: tuple[int, ...] = (10, 11)
                 ) -> dict:
    return {
        "structure": structure_report(structure_seeds),
        "ablation": ablation_report(0),
        "observation": observation_report(observation_seeds),
        "self_improvement": self_improvement_report(
            validation_seeds, test_seeds),
        "text": run_text_transfer(),
        "evidence": contradiction_demonstration(),
        "intervention": demonstration_intervention(),
        "cross_search_cycle_seed0": _cycle_cross_note(),
    }


def _cycle_cross_note() -> dict[str, float]:
    """Two-fold validation on the cycle is a recorded negative.

    Halving the already-held-out training pool leaves too few edges
    to identify Z_n, so ``cross_search`` abstains where a single
    train/validation split accepts.  The stricter protocol is not
    used for selection; it is here so that failure stays visible.
    """
    world = make_cycle_world(0)
    train, val, probe = split_three(
        world.task, 0, TRAIN_FRAC, VAL_FRAC)
    single = search_structure(train, val, probe, world.entities, seed=0)
    crossed = cross_search(train + val, probe, world.entities, seed=0)
    return {
        "single_split_accepted": 1.0 if single.accepted else 0.0,
        "single_split_accuracy": single.test_accuracy,
        "two_fold_accepted": 1.0 if crossed.accepted else 0.0,
        "two_fold_accuracy": crossed.test_accuracy,
    }


def format_weakness(results: dict) -> str:
    lines = [
        "Weakness elimination (not a generality claim)",
        "",
        "Structure search vs the existing schema menu",
        "(mean over seeds 0-7; accuracy counts abstention as wrong;",
        "conditional-when-answering ignores seeds that abstained",
        "on every probe query):",
    ]
    for name, row in results["structure"].items():
        if row["coverage"] > 0:
            conditional = f"{row['conditional_when_answering']:.3f}"
        else:
            conditional = "n/a"
        lines.append(
            f"  {name}: accepted {row['accepted_rate']:.3f}, "
            f"accuracy {row['accuracy']:.3f}, "
            f"conditional|answered {conditional}, "
            f"coverage {row['coverage']:.3f}, "
            f"old schema {row['old_schema_accuracy']:.3f}")
    lines.append("")
    lines.append("Prior ablation (probe accuracy):")
    for name, row in results["ablation"].items():
        rendered = ", ".join(f"{k} {v:.3f}" for k, v in row.items())
        lines.append(f"  {name}: {rendered}")
    lines.append("")
    lines.append("Active observation on bitflip (probe accuracy):")
    for name, row in results["observation"].items():
        lines.append(
            f"  {name}: eig {row['eig']:.3f}, "
            f"random {row['random']:.3f}, "
            f"cover/bridge {row['cover_bridge']:.3f}")
    lines.append("")
    lines.append("Self-improvement (validation seeds only for selection):")
    for name, row in results["self_improvement"].items():
        lines.append(
            f"  {name}: initial {row['initial']:.3f}, "
            f"all groups {row['all_abelian_groups']:.3f}, "
            f"no structure {row['no_structure']:.3f}, "
            f"chose all {row['chose_all_groups']:.0f}, "
            f"test accuracy {row['test_accuracy']:.3f}")
    text = results["text"]
    lines.extend([
        "",
        "Real-prose transfer (gold used only as a score):",
        f"  observations {text['split']['n_observations']:.0f}, "
        f"subject overlap {text['split']['subject_overlap']:.0f}, "
        f"min_support {text['split']['min_support']:.0f}",
        f"  test memory utility {text['test_memory_gold']['utility']:.3f}, "
        f"abstain {text['test_memory_gold']['abstain_rate']:.3f}, "
        f"unsupported {text['test_memory_gold']['unsupported']:.0f}",
        f"  test majority utility {text['test_majority_gold']['utility']:.3f}, "
        f"abstain {text['test_majority_gold']['abstain_rate']:.3f}",
        "",
        "Evidence:",
        f"  duplicate copies ignored "
        f"{results['evidence']['duplicates_ignored']:.0f}, "
        f"tie abstained {results['evidence']['tied_abstained']:.0f}, "
        f"third source decided right "
        f"{results['evidence']['decided_right']:.0f}",
        f"  intervention survives "
        f"{results['intervention']['survives_intervention']}, "
        f"causal_claim {results['intervention']['causal_claim']}",
        "",
        "Two-fold validation on the cycle (negative):",
        f"  single split accepted "
        f"{results['cross_search_cycle_seed0']['single_split_accepted']:.0f} "
        f"accuracy {results['cross_search_cycle_seed0']['single_split_accuracy']:.3f}; "
        f"two-fold accepted "
        f"{results['cross_search_cycle_seed0']['two_fold_accepted']:.0f} "
        f"accuracy {results['cross_search_cycle_seed0']['two_fold_accuracy']:.3f}",
    ])
    return "\n".join(lines)
