from fire_ocean.cycle import FireOceanAgent, RelationalWorld


def test_minimal_prior_predictor_never_uses_symbolic_rule():
    world = RelationalWorld(seed=0)
    agent = FireOceanAgent(world.entities, world.relations,
                           world.objects, seed=0, predictor="minimal")
    agent.run(world, budget=32, checkpoints=(32,))
    methods = {agent.predict(t.subject, t.relation).method
               for t in world.test}
    assert all("symbolic" not in method for method in methods)
    # Concepts are still formed by the system itself.
    assert set(agent.concepts) == set(world.entities)
