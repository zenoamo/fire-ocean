"""Synthetic relational dataset with latent entity groups.

40 entities in 8 latent groups of 5.  Observed ``type`` triples reveal
each entity's group; the task triples map (entity, relation) to the
canonical entity of a relation-shifted group.  Held-out triples are
unseen (entity, relation) combinations whose answer is nevertheless
determined by the observed graph context -- so a model must combine
symbolic context with the readout, not memorize pairs.  Majority-class
accuracy is 1/8 = 0.125.  The group structure is supplied by the
experimenter; this is a controlled test, not discovered semantics.
"""

from __future__ import annotations

import numpy as np

from .graph import Triple

ENTITIES = [f"e{i}" for i in range(40)]
RELATIONS = ["r0", "r1", "r2", "r3"]
_OFFSETS = [0, 1, 3, 5]
OBJECTS = [f"g{i}" for i in range(8)]


def make_dataset(seed: int = 0, n_test: int = 40
                 ) -> tuple[list[Triple], list[Triple],
                            list[Triple]]:
    """Return (type_triples, train_triples, test_triples).

    ``n_test`` must be within [0, 160] (40 entities x 4 relations).
    """
    if not 0 <= n_test <= len(ENTITIES) * len(RELATIONS):
        raise ValueError(
            f"n_test must be in [0, {len(ENTITIES) * len(RELATIONS)}]")
    type_triples = [Triple(s, "type", f"g{i // 5}")
                    for i, s in enumerate(ENTITIES)]
    task = [Triple(s, RELATIONS[j], f"g{(i // 5 + _OFFSETS[j]) % 8}")
            for i, s in enumerate(ENTITIES) for j in range(4)]
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(task))
    test = [task[i] for i in idx[:n_test]]
    train = [task[i] for i in idx[n_test:]]
    return type_triples, train, test
