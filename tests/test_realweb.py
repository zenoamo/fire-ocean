"""Real-web observational evaluation: separation guarantees.

Offline: a fake source stands in for the network.  The point of
these tests is the separation contract -- observational counts
only, no ground truth, no verdict, nothing shared with the
fixture scorecards.
"""

import dataclasses
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fire_ocean.realweb import (RealWebObservation,
                                format_realweb_observation,
                                run_realweb_observation)
from fire_ocean.web_cycle import Page


def _fake_source(term):
    return [Page(f"https://example.org/{term}",
                 f"{term}は分類Aの一種である。"),
            Page(f"https://other.example.net/{term}",
                 f"{term}は分類Bの一種である。")]


def test_observational_counts_with_fake_source():
    observation = run_realweb_observation(["用語A", "用語B"],
                                          source=_fake_source)
    assert observation.terms_processed == 2
    assert observation.terms_with_pages == 2
    assert observation.pages_fetched == 4
    assert observation.triples_added == 4
    # is_a single-valued at equal effective support: both claims
    # of each pair are withdrawn as contested (abstention), so
    # every added triple is flagged and none survives.
    assert observation.contradictions_flagged == 4
    assert observation.triples_surviving == 0
    assert observation.source_breakdown_added == {
        "example.org": 2, "other.example.net": 2}
    assert sum(observation.source_breakdown_surviving.values()) == 0


def test_no_verdict_or_accuracy_fields():
    field_names = {f.name for f in dataclasses.fields(RealWebObservation)}
    assert not field_names & {"passed", "verdict", "accuracy",
                              "threshold", "score"}
    text = format_realweb_observation(
        run_realweb_observation(["用語A"], source=_fake_source))
    assert "NO ground truth" in text
    assert "Overall" not in text


def test_realweb_module_does_not_import_fixture_evaluation():
    path = os.path.join(os.path.dirname(__file__), "..",
                        "fire_ocean", "realweb.py")
    with open(path, encoding="utf-8") as fh:
        source_text = fh.read()
    assert "from .evaluate" not in source_text
    assert "from .adversarial" not in source_text
    assert "import evaluate" not in source_text
    assert "import adversarial" not in source_text
