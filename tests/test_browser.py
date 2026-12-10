"""Fire Ocean Browser session logic (offline, fixture source injected)."""

from fire_ocean.browser import BrowserSession
from fire_ocean.web_cycle import simulated_web_source


def _session():
    return BrowserSession(source=simulated_web_source,
                          source_label="simulated fixture [test]",
                          allow_fixture_fallback=False)


def test_human_and_agent_share_search_history():
    session = _session()
    human = session.human_search("ゼロ知識証明")
    agent = session.agent_search("構造蒸留")
    assert human.results and agent.results
    history = session.state()["history"]
    assert [(h["who"], h["query"]) for h in history] == [
        ("human", "ゼロ知識証明"), ("agent", "構造蒸留")]


def test_provenance_records_who_found_it():
    session = _session()
    session.human_learn("ゼロ知識証明")
    session.agent_learn("構造蒸留")
    prov = session.cycle.provenance
    assert prov[("ゼロ知識証明", "is_a", "暗号技術")].contributors == ["human"]
    assert prov[("構造蒸留", "is_a", "知識抽出手法")].contributors == ["agent"]
    stats = session.state()["source_stats"]
    assert stats  # source monoculture is visible in provenance stats


def test_human_correction_overrides_agent_triple():
    session = _session()
    session.agent_learn("ゼロ知識証明")
    assert "機械学習" in session.cycle.graph.objects("ゼロ知識証明", "is_a")
    session.human_mark_wrong("ゼロ知識証明", "is_a", "機械学習")
    assert "機械学習" not in session.cycle.graph.objects(
        "ゼロ知識証明", "is_a")
    # Blocked: re-learning from the web does not resurrect it.
    session.agent_learn("ゼロ知識証明")
    assert "機械学習" not in session.cycle.graph.objects(
        "ゼロ知識証明", "is_a")


def test_human_teach_outranks_web_in_correction():
    session = _session()
    session.agent_learn("構造蒸留")  # web says is_a 知識抽出手法 (support 2)
    session.human_teach("構造蒸留", "is_a", "幻覚対策")
    session.cycle.correct_contradictions()
    assert session.cycle.graph.objects("構造蒸留", "is_a") == ["幻覚対策"]


def test_agent_surfaces_unknown_terms_and_audit_log():
    session = _session()
    result = session.agent_encounter(
        "「ゼロ知識証明」と「構造蒸留」について調べたい")
    assert result["unknown_terms"] == ["ゼロ知識証明", "構造蒸留"]
    assert len(result["corrections"]) == 2
    steps = {e["step"] for e in session.state()["audit_log"]}
    assert {"encounter", "browser-search", "correct"} <= steps


def test_fixture_fallback_is_labeled():
    session = BrowserSession(source=lambda term: [],
                             source_label="real source [test]")
    record = session.human_search("ゼロ知識証明")
    assert record.results  # fixture knew it
    assert "FALLBACK" in record.source_label
