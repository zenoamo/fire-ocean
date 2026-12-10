import pytest

from fire_ocean.evolve import CHOICES, AgentConfig, evolve


def test_mutation_stays_within_discrete_choices():
    import numpy as np
    rng = np.random.default_rng(0)
    config = AgentConfig()
    for _ in range(50):
        config = config.mutate(rng)
        for name, choices in CHOICES.items():
            assert getattr(config, name) in choices


def test_evolution_refuses_overlapping_validation_and_test_seeds():
    with pytest.raises(ValueError):
        evolve(validation_seeds=(0, 100), test_seeds=range(5),
               generations=1, population=2, budget=16)


def test_evolution_logs_every_variant():
    result = evolve(validation_seeds=(100,), test_seeds=range(5),
                    generations=2, population=3, budget=32)
    assert len(result.log) == 6
    assert result.best_validation_score >= \
        result.default_validation_score - 1e-9
    assert any(record.survived for record in result.log)
    assert all(0.0 <= record.validation_score <= 1.0
               for record in result.log)
