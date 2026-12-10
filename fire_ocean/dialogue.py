"""Stage 5: minimal grounded dialogue (not an LLM, not AGI).

Template parsing of simple Japanese/English questions and statements
over the relation graph, answered from the zero-weight cycle agent:

- Question:  「e2のr2は？」 / "what is r2 of e2?"
- Statement: 「e5のtypeはg1」 / "the type of e5 is g1"

Answers come from observed triples when available, otherwise from
zero-weight prediction (trajectory matching + symbolic rearrangement).
When the agent's self-scored uncertainty is high it abstains
(「わからない」) instead of guessing.  Statements are stored as an
episode + graph edge -- one-shot learning by telling, with no weight
update anywhere.  Anything outside the templates is not understood
and is reported as such; there is no language model here.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .cycle import FireOceanAgent
from .graph import Triple

_QUESTION_JP = re.compile(r"^(\w+)の(\w+)は[？?]?$")
_STATEMENT_JP = re.compile(r"^(\w+)の(\w+)は(\w+)$")
_QUESTION_EN = re.compile(r"^what is (?:the )?(\w+) of (\w+)\??$",
                          re.IGNORECASE)
_STATEMENT_EN = re.compile(r"^(?:the )?(\w+) of (\w+) is (\w+)$",
                           re.IGNORECASE)


@dataclass
class DialogueReply:
    text: str
    understood: bool
    abstained: bool = False
    uncertainty: float | None = None
    predicted: str | None = None


class DialogueAgent:
    """Grounded QA + teach-by-telling over a FireOceanAgent."""

    def __init__(self, agent: FireOceanAgent,
                 abstain_threshold: float = 0.45) -> None:
        self.agent = agent
        self.abstain_threshold = float(abstain_threshold)

    def _known(self, subject: str, relation: str) -> str | None:
        for triple in self.agent.episodes:
            if triple.subject == subject and triple.relation == relation:
                return triple.obj
        return None

    def ask(self, subject: str, relation: str) -> DialogueReply:
        known = self._known(subject, relation)
        if known is not None:
            return DialogueReply(f"{subject}の{relation}は{known}です",
                                 understood=True, uncertainty=0.0,
                                 predicted=known)
        prediction = self.agent.predict(subject, relation)
        if prediction.uncertainty > self.abstain_threshold:
            return DialogueReply(
                "わからない", understood=True, abstained=True,
                uncertainty=prediction.uncertainty,
                predicted=prediction.obj)
        return DialogueReply(
            f"{subject}の{relation}は{prediction.obj}だと思います",
            understood=True, uncertainty=prediction.uncertainty,
            predicted=prediction.obj)

    def teach(self, subject: str, relation: str, obj: str) -> DialogueReply:
        """Store a told fact as episode + graph edge (one-shot)."""
        self.agent.observe(Triple(subject, relation, obj))
        return DialogueReply(f"覚えました：{subject}の{relation}は{obj}",
                             understood=True, predicted=obj)

    def respond(self, text: str) -> DialogueReply:
        """Parse one utterance; report honestly if not understood."""
        text = text.strip().rstrip("。")
        match = _STATEMENT_JP.match(text)
        if match:
            return self.teach(*match.groups())
        match = _QUESTION_JP.match(text)
        if match:
            return self.ask(*match.groups())
        match = _STATEMENT_EN.match(text)
        if match:
            relation, subject, obj = match.groups()
            return self.teach(subject, relation, obj)
        match = _QUESTION_EN.match(text)
        if match:
            relation, subject = match.groups()
            return self.ask(subject, relation)
        return DialogueReply("その言い方はわかりません",
                             understood=False)
