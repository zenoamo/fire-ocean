from fire_ocean.cycle import FireOceanAgent, RelationalWorld
from fire_ocean.dialogue import DialogueAgent


def _dialogue():
    world = RelationalWorld(seed=0)
    agent = FireOceanAgent(world.entities, world.relations,
                           world.objects, seed=0)
    return world, agent, DialogueAgent(agent)


def test_abstains_before_observing_anything():
    _, _, dialogue = _dialogue()
    reply = dialogue.respond("e2のr2は？")
    assert reply.understood and reply.abstained
    assert reply.text == "わからない"


def test_teach_by_telling_one_shot_recall():
    _, _, dialogue = _dialogue()
    dialogue.respond("e5のtypeはg0")
    reply = dialogue.respond("e5のtypeは？")
    assert not reply.abstained
    assert reply.predicted == "g0"


def test_english_templates():
    _, _, dialogue = _dialogue()
    dialogue.respond("the type of e5 is g0")
    reply = dialogue.respond("what is type of e5?")
    assert reply.predicted == "g0"


def test_unparseable_utterance_is_reported_honestly():
    _, _, dialogue = _dialogue()
    reply = dialogue.respond("今日の天気は？")
    # Parses as a template question about an unknown entity/relation;
    # the agent must abstain rather than invent an answer.
    assert reply.abstained or not reply.understood
    reply = dialogue.respond("こんにちは、元気ですか")
    assert not reply.understood


def test_taught_fact_helps_later_questions():
    world, agent, dialogue = _dialogue()
    agent.run(world, budget=64, checkpoints=(64,))
    # Teach e5's type; peer analogy can then use it.
    dialogue.respond("e5のtypeはg0")
    reply = dialogue.ask("e5", "r2")
    assert reply.predicted is not None
