"""Stage 2 demo: online learning, concept formation, curiosity.

Run: python examples/stage2_demo.py
All numbers are on the synthetic relational dataset (latent groups
supplied by the experimenter); see README Stage 2 for caveats.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fire_ocean import FireOcean, Triple, purity_score
from fire_ocean.dataset import ENTITIES, OBJECTS, RELATIONS, make_dataset


def streaming():
    print("== 1. Online continual learning (RLS readout) ==")
    type_triples, train, test = make_dataset(seed=0)
    batch = FireOcean(n_per_block=128)
    batch.observe(type_triples)
    batch.train_readout(train, entities=OBJECTS)
    print(f"batch ridge held-out accuracy: {batch.accuracy(test):.3f}")

    model = FireOcean(n_per_block=128)
    model.observe(type_triples)
    model.enable_online(OBJECTS, forgetting=1.0)
    rng = np.random.default_rng(0)
    order = rng.permutation(len(train))
    correct = [model.learn_online(train[i]) for i in order]
    for lo in range(0, len(correct), 30):
        window = correct[lo:lo + 30]
        print(f"  prequential accuracy samples {lo + 1}-{lo + len(window)}: "
              f"{np.mean(window):.3f}")
    print(f"RLS one-pass held-out accuracy: "
          f"{model.online_accuracy(test):.3f}")

    # Distribution shift: every answer rotates by one group mid-stream.
    shifted_train = [Triple(t.subject, t.relation,
                            OBJECTS[(OBJECTS.index(t.obj) + 1) % 8])
                     for t in train]
    shifted_test = [Triple(t.subject, t.relation,
                           OBJECTS[(OBJECTS.index(t.obj) + 1) % 8])
                    for t in test]
    for forgetting in (1.0, 0.98):
        model = FireOcean(n_per_block=128)
        model.observe(type_triples)
        model.enable_online(OBJECTS, forgetting=forgetting)
        for _ in range(3):
            for i in order:
                model.learn_online(train[i])
        marks = {}
        seen = 0
        for _ in range(3):
            for i in order:
                model.learn_online(shifted_train[i])
                seen += 1
                if seen in (40, 80, 120):
                    marks[seen] = model.online_accuracy(shifted_test)
        print(f"shift, forgetting={forgetting}: new-mapping accuracy "
              + ", ".join(f"@{n} {acc:.3f}" for n, acc in marks.items())
              + f"; old-mapping accuracy after: "
                f"{model.online_accuracy(test):.3f}")


def concepts():
    print("\n== 2. Concept formation (k-means over context states) ==")
    # No type triples observed: groups must be recovered from the
    # relational profile alone.
    _, train, _ = make_dataset(seed=0)
    model = FireOcean(n_per_block=128)
    model.observe(train)
    assignments = model.form_concepts(ENTITIES, RELATIONS, k=8, seed=0)
    pred = [int(assignments[e].split("_")[1]) for e in ENTITIES]
    true = [i // 5 for i in range(len(ENTITIES))]
    rng = np.random.default_rng(100)
    shuffled = [purity_score(rng.permutation(true), pred)
                for _ in range(20)]
    print(f"concept purity vs latent groups: "
          f"{purity_score(true, pred):.3f}")
    print(f"shuffled-label control purity: {np.mean(shuffled):.3f} "
          f"+/- {np.std(shuffled):.3f}")
    sizes = [pred.count(c) for c in range(8)]
    print(f"cluster sizes: {sizes}")


def _active_run(seed, strategy, budget=80, init=8):
    type_triples, train, test = make_dataset(seed=seed)
    model = FireOcean(n_per_block=128)
    model.observe(type_triples)
    model.enable_online(OBJECTS, forgetting=1.0)
    rng = np.random.default_rng(seed)
    remaining = list(range(len(train)))
    for i in rng.choice(remaining, size=init, replace=False):
        model.learn_online(train[int(i)])
        remaining.remove(int(i))
    history = {init: model.online_accuracy(test)}
    while max(history) < budget:
        if strategy == "curiosity":
            pick = max(remaining, key=lambda i: model.uncertainty(
                train[i].subject, train[i].relation))
        else:
            pick = remaining[int(rng.integers(len(remaining)))]
        model.learn_online(train[pick])
        remaining.remove(pick)
        history[max(history) + 1] = model.online_accuracy(test)
    return history


def curiosity():
    print("\n== 3. Curiosity-driven active observation ==")
    print("held-out accuracy vs observations (mean +/- std, 8 seeds)")
    runs = {s: [_active_run(seed, s) for seed in range(8)]
            for s in ("curiosity", "random")}
    for n in (8, 16, 24, 32, 48, 64, 80):
        cells = []
        for strategy in ("curiosity", "random"):
            values = [run[n] for run in runs[strategy]]
            cells.append(f"{strategy} {np.mean(values):.3f} "
                         f"+/- {np.std(values):.3f}")
        print(f"  n={n:3d}: " + " | ".join(cells))


def zero_weight():
    print("\n== 4. Learning without weight updates ==")
    type_triples, train, test = make_dataset(seed=0)
    model = FireOcean(n_per_block=128)
    model.observe(type_triples)
    model.observe(train)

    def acc(fn):
        return float(np.mean([fn(t.subject, t.relation) == t.obj
                              for t in test]))

    print(f"trajectory matching (k=1): "
          f"{acc(lambda s, r: model.predict_trajectory(s, r, train)[0]):.3f}")
    print(f"trajectory matching (k=5): "
          f"{acc(lambda s, r: model.predict_trajectory(s, r, train, k=5)[0]):.3f}")
    print(f"symbolic peer analogy:     "
          f"{acc(lambda s, r: model.predict_symbolic(s, r)[0]):.3f}")
    print(f"combined zero-weight:      "
          f"{acc(lambda s, r: model.predict_zero_weight(s, r, train)[0]):.3f}")

    # Harder: no type triples, so no peer rule and no group context.
    bare = FireOcean(n_per_block=128)
    bare.observe(train)
    print(f"trajectory only, no type observed: "
          f"{float(np.mean([bare.predict_trajectory(t.subject, t.relation, train)[0] == t.obj for t in test])):.3f}")
    print("(trained batch readout was 0.900; chance 0.125)")


if __name__ == "__main__":
    streaming()
    concepts()
    curiosity()
    zero_weight()
