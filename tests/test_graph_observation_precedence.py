from fire_ocean.graph import RelationGraph, Triple


def test_observation_supersedes_prior_inference():
    graph = RelationGraph()
    inferred = Triple("a", "rel", "b", inferred=True, confidence=0.4)
    observed = Triple("a", "rel", "b", inferred=False, confidence=1.0)

    graph.add(inferred)
    graph.add(observed)

    assert len(graph) == 1
    assert graph.outgoing("a") == [observed]
    assert graph.backward_paths("b").paths == ((observed,),)
    assert graph.observations == [inferred, observed]


def test_later_inference_does_not_downgrade_observation():
    graph = RelationGraph()
    observed = Triple("a", "rel", "b")
    inferred = Triple("a", "rel", "b", inferred=True, confidence=0.5)

    graph.add(observed)
    graph.add(inferred)

    assert graph.outgoing("a") == [observed]
    assert graph.backward_paths("b").paths == ((observed,),)
