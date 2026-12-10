"""Stage 5 demo: minimal grounded dialogue.

Run: python examples/stage5_demo.py
Template questions/statements in Japanese and English, answered
from the relation graph + trajectory memory, with abstention
(「わからない」) when self-scored uncertainty is high.  Not an LLM.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fire_ocean.cycle import FireOceanAgent, RelationalWorld
from fire_ocean.dialogue import DialogueAgent


def main():
    world = RelationalWorld(seed=0)
    agent = FireOceanAgent(world.entities, world.relations,
                           world.objects, seed=0)
    dialogue = DialogueAgent(agent)

    print("== before observing anything ==")
    for utterance in ["e2のr2は？", "what is r1 of e7?"]:
        print(f"  > {utterance}")
        print(f"  < {dialogue.respond(utterance).text}")

    print("== after a 64-observation autonomous cycle ==")
    agent.run(world, budget=64, checkpoints=(64,))
    for utterance in ["e2のr2は？", "what is r1 of e7?",
                      "今日の天気は？"]:
        print(f"  > {utterance}")
        print(f"  < {dialogue.respond(utterance).text}")

    print("== teach by telling (one-shot, no weight update) ==")
    # e5's true group is g0 (entities e0-e9); tell it explicitly.
    for utterance in ["e5のtypeはg0", "e5のr2は？"]:
        print(f"  > {utterance}")
        print(f"  < {dialogue.respond(utterance).text}")

    print("== measured QA on held-out queries ==")
    answered, abstained = [], []
    for triple in world.test:
        reply = dialogue.ask(triple.subject, triple.relation)
        bucket = abstained if reply.abstained else answered
        bucket.append(reply.predicted == triple.obj)
    print(f"  coverage: {len(answered)}/{len(world.test)} answered")
    if answered:
        print(f"  accuracy when answering: {np.mean(answered):.3f}")
    if abstained:
        print(f"  would-be accuracy when abstaining: "
              f"{np.mean(abstained):.3f}")


if __name__ == "__main__":
    main()
