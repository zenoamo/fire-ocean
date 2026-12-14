"""Web layer: browser session, real-source adapters, stage 7 knowledge cycle, real-web observation separation, prose extraction.

Consolidated 2026-12-11 from: test_browser.py, test_sources.py, test_stage7.py, test_realweb.py, test_prose_extract.py.
Test bodies are unchanged; section banners mark the original files.
"""


# --- formerly test_browser.py: Fire Ocean Browser session logic (offline, fixture source injected). ---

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
    assert prov[("ゼロ知識証明", "is_a", "暗号技術")].contributors == ["human-found"]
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


# --- formerly test_sources.py: Real-source adapters, tested offline with fake openers / local files. ---

import io
import json
import tempfile
from urllib.parse import urlsplit
from pathlib import Path

from fire_ocean.sources import (LocalCorpusSource, MultiSource,
                                WikidataSource, WikipediaSource,
                                WiktionarySource, bulk_ingest, clean_text,
                                fetch_url_text)
from fire_ocean.web_cycle import KnowledgeCycle, Page, seed_graph


class _Response(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def _opener(payloads):
    """Fake urlopen dispatching on URL substrings; counts calls."""
    calls = []

    def open_url(request, timeout=None):
        url = request.full_url
        calls.append(url)
        for needle, payload in payloads.items():
            if needle in url:
                body = payload if isinstance(payload, bytes) else \
                    json.dumps(payload).encode()
                return _Response(body)
        raise OSError(f"unexpected URL {url}")

    open_url.calls = calls
    return open_url


def test_clean_text_strips_wikitext_markup():
    assert clean_text("[[機械学習|ML]]は{{要出典}}[[人工知能]]の一種である"
                      "<ref>出典</ref>") == "MLは人工知能の一種である"
    assert clean_text("== 概要 ==\n'''太字'''") == "概要\n太字"


def test_wikipedia_source_search_extract_cache_and_offline():
    opener = _opener({
        "list=search": {"query": {"search": [{"title": "ゼロ知識証明"}]}},
        "prop=extracts": {"query": {"pages": {"1": {
            "title": "ゼロ知識証明",
            "extract": "ゼロ知識証明は[[暗号技術]]の一種である。"}}}},
    })
    with tempfile.TemporaryDirectory() as tmp:
        source = WikipediaSource(cache_dir=Path(tmp), min_interval=0,
                                 opener=opener)
        pages = source("ゼロ知識証明")
        assert len(pages) == 1
        assert pages[0].text == "ゼロ知識証明は暗号技術の一種である。"
        assert urlsplit(pages[0].source).hostname == "ja.wikipedia.org"
        calls = len(opener.calls)
        source("ゼロ知識証明")  # second time: cache, no new requests
        assert len(opener.calls) == calls
        assert source.cache_hits >= 2
    offline = WikipediaSource(
        cache_dir=Path(tempfile.mkdtemp()), min_interval=0,
        opener=lambda req, timeout=None: (_ for _ in ()).throw(OSError()))
    assert offline("ゼロ知識証明") == []


def test_wikidata_relations_normalized_to_graph_vocabulary():
    opener = _opener({
        "wbsearchentities": {"search": [{"id": "Q1"}]},
        "ids=Q1": {"entities": {"Q1": {"claims": {
            "P31": [{"mainsnak": {"datavalue": {"value": {"id": "Q2"}}}}],
            "P366": [{"mainsnak": {"datavalue": {"value": {"id": "Q3"}}}}],
        }}}},
        "ids=Q2": {"entities": {
            "Q2": {"labels": {"ja": {"value": "暗号技術"}}},
            "Q3": {"labels": {"ja": {"value": "認証"}}}}},
    })
    source = WikidataSource(cache_dir=Path(tempfile.mkdtemp()),
                            min_interval=0, opener=opener)
    pages = source("ゼロ知識証明")
    assert len(pages) == 1
    assert "ゼロ知識証明は暗号技術の一種である。" in pages[0].text
    assert "ゼロ知識証明は認証に使われる。" in pages[0].text
    assert urlsplit(pages[0].source).hostname == "www.wikidata.org"


def test_wiktionary_and_url_fetcher_and_multisource():
    opener = _opener({"wiktionary": {"query": {"pages": {"1": {
        "extract": "蒸留は[[液体]]を分離する方法である。"}}}}})
    wiktionary = WiktionarySource(cache_dir=Path(tempfile.mkdtemp()),
                                  min_interval=0, opener=opener)
    assert wiktionary("蒸留")[0].text == "蒸留は液体を分離する方法である。"
    page = fetch_url_text(
        "https://example.com/x",
        opener=lambda req, timeout=None: _Response(
            "<html><script>evil()</script><body>"
            "<p>XはYの一種である。</p></body></html>".encode()))
    assert page.text == "XはYの一種である。"
    multi = MultiSource([("a", lambda t: [Page("https://a.example", "x")]),
                         ("broken", lambda t: 1 / 0),
                         ("b", lambda t: [Page("https://b.example", "y")])])
    assert [p.source for p in multi("term")] == [
        "https://a.example", "https://b.example"]
    assert "a + broken + b" in multi.label


def test_local_corpus_source_directory_and_jsonl_streaming():
    with tempfile.TemporaryDirectory() as tmp:
        Path(tmp, "用語A.txt").write_text(
            "用語Aは概念の一種である。", encoding="utf-8")
        source = LocalCorpusSource(tmp)
        assert len(source) == 1
        assert source("用語A")[0].text == "用語Aは概念の一種である。"
        assert source("無い用語") == []
        jsonl = Path(tmp, "corpus.jsonl")
        jsonl.write_text(
            json.dumps({"title": "用語B", "text": "用語Bは道具に使われる。"},
                       ensure_ascii=False) + "\n"
            + json.dumps({"title": "用語C", "text": "用語Cは数学と関係する。"},
                         ensure_ascii=False) + "\n",
            encoding="utf-8")
        source = LocalCorpusSource(jsonl)
        assert source.titles() == ["用語B", "用語C"]
        assert source("用語C")[0].text == "用語Cは数学と関係する。"


def test_bulk_ingest_reports_scale():
    cycle = KnowledgeCycle(seed_graph())
    report = bulk_ingest(cycle, ["ゼロ知識証明", "構造蒸留", "未知の用語"])
    assert report.terms_processed == 3
    assert report.terms_learned == 2
    assert report.triples_added == 8
    assert report.contradictions_corrected == 2
    assert report.elapsed_seconds >= 0


def test_google_cse_unconfigured_reports_unavailable(monkeypatch=None):
    import os
    saved = {k: os.environ.pop(k, None)
             for k in ("GOOGLE_CSE_API_KEY", "GOOGLE_CSE_CX")}
    try:
        from fire_ocean.sources import GoogleCSESource
        source = GoogleCSESource()
        assert not source.available
        assert "unavailable" in source.status
        assert "GOOGLE_CSE_API_KEY" in source.status
        assert source("ゼロ知識証明") == []
    finally:
        for k, v in saved.items():
            if v is not None:
                os.environ[k] = v


def test_google_cse_configured_parses_results():
    from fire_ocean.sources import GoogleCSESource
    opener = _opener({"customsearch": {"items": [
        {"title": "ゼロ知識証明とは",
         "snippet": "ゼロ知識証明は暗号技術の一種である。",
         "link": "https://example.com/zk"}]}})
    source = GoogleCSESource(api_key="test-key", cx="test-cx",
                             opener=opener)
    assert source.available
    pages = source("ゼロ知識証明")
    assert pages[0].source == "https://example.com/zk"
    assert "暗号技術の一種" in pages[0].text
    # API key travels in a header, never in the URL (logs/caches).
    assert "test-key" not in opener.calls[0]


def test_duckduckgo_fallback_parses_and_caches():
    from fire_ocean.sources import DuckDuckGoSource
    raw = (b"<a href='//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fzk' "
           b"class='result-link'>ZK</a><td class='result-snippet'>"
           b'\xe3\x82\xbc\xe3\x83\xad\xe7\x9f\xa5\xe8\xad\x98\xe8\xa8\xbc'
           b'\xe6\x98\x8e\xe3\x81\xaf\xe6\x9a\x97\xe5\x8f\xb7\xe6\x8a\x80'
           b'\xe8\xa1\x93\xe3\x81\xae\xe4\xb8\x80\xe7\xa8\xae\xe3\x81\xa7'
           b'\xe3\x81\x82\xe3\x82\x8b\xe3\x80\x82</td>')
    opener = _opener({"duckduckgo": raw})
    with tempfile.TemporaryDirectory() as tmp:
        source = DuckDuckGoSource(cache_dir=Path(tmp), min_interval=0,
                                  opener=opener)
        assert "fallback" in source.status
        pages = source("ゼロ知識証明")
        assert pages[0].source == "https://example.com/zk"
        assert "暗号技術の一種" in pages[0].text
        source("ゼロ知識証明")
        assert len(opener.calls) == 1 and source.cache_hits == 1


# --- formerly test_stage7.py: Stage 7: web knowledge cycle (simulated web, offline, deterministic). ---

from unittest import mock

from fire_ocean.graph import RelationGraph
from fire_ocean.web_cycle import (KnowledgeCycle, Page, extract_triples,
                                  seed_graph, wikipedia_source)

ENCOUNTER = ("「リザバーコンピューティング」と「ゼロ知識証明」と"
             "「構造蒸留」と transformer について調べたい")
CONTEXTS = [
    "リザバーコンピューティングはニューラルネットワークの一種である。",
    "リザバーコンピューティングは時系列予測に使われる。",
    "ゼロ知識証明は暗号技術の一種である。",
    "ゼロ知識証明は認証に使われる。",
    "構造蒸留は知識抽出手法の一種である。",
    "構造蒸留は幻覚検出に使われる。",
    "A transformer is a kind of neural network.",
    "A transformer is used for translation.",
]


def test_extract_triples_japanese_and_english():
    triples = extract_triples(
        "ゼロ知識証明は暗号技術の一種である。"
        "ゼロ知識証明は認証に使われる。"
        "A transformer is a kind of neural network. "
        "A transformer is related to attention. "
        "この文からは抽出できない。")
    got = {(t.subject, t.relation, t.obj) for t in triples}
    assert got == {
        ("ゼロ知識証明", "is_a", "暗号技術"),
        ("ゼロ知識証明", "used_for", "認証"),
        ("transformer", "is_a", "neural network"),
        ("transformer", "related_to", "attention"),
    }


def test_detect_unknown_terms_skips_known_and_fragments():
    cycle = KnowledgeCycle(seed_graph())
    terms = cycle.detect_unknown_terms(ENCOUNTER)
    assert terms == ["リザバーコンピューティング", "ゼロ知識証明",
                     "構造蒸留", "transformer"]
    # Known concepts are not reported as unknown.
    assert cycle.detect_unknown_terms(
        "機械学習とニューラルネットワーク") == []


def test_full_cycle_learns_verifies_and_corrects():
    cycle = KnowledgeCycle(seed_graph())
    report = cycle.run_cycle(ENCOUNTER, CONTEXTS)
    assert len(report.unknown_terms) == 4
    assert all(r.triples_added for r in report.learned)
    assert report.triples_added == 14
    # Misleading pages poison two is_a answers before correction.
    assert report.verification_before.accuracy == 0.75
    assert len(report.corrections) == 2
    removed = {(c.removed.subject, c.removed.obj)
               for c in report.corrections}
    assert removed == {("ゼロ知識証明", "機械学習"),
                       ("構造蒸留", "蒸留酒")}
    assert report.verification_after.accuracy == 1.0
    # Corrected triples are gone from the graph but kept in provenance.
    assert ("ゼロ知識証明", "is_a", "機械学習") not in cycle.graph
    prov = cycle.provenance[("ゼロ知識証明", "is_a", "機械学習")]
    assert prov.status == "removed" and prov.support == 1
    kept = cycle.provenance[("ゼロ知識証明", "is_a", "暗号技術")]
    assert kept.status == "active" and kept.support == 2
    assert kept.confidence > prov.confidence
    # Audit log covers every step of the cycle.
    steps = {e.step for e in cycle.audit_log}
    assert {"encounter", "lookup", "extract+add", "verify",
            "correct"} <= steps


def test_new_terms_attach_to_existing_concepts():
    cycle = KnowledgeCycle(seed_graph())
    report = cycle.learn_term("リザバーコンピューティング")
    assert "ニューラルネットワーク" in report.attached_to
    assert cycle.graph.objects(
        "リザバーコンピューティング", "is_a") == ["ニューラルネットワーク"]


def test_unknown_term_with_no_pages_learns_nothing():
    cycle = KnowledgeCycle(seed_graph())
    report = cycle.learn_term("存在しない用語")
    assert report.pages_fetched == 0
    assert report.triples_added == []


def test_contradiction_with_preexisting_graph_is_corrected():
    graph = RelationGraph()
    graph.add_triple("X", "is_a", "正しい分類")
    source = lambda term: [Page("sim://bad", "Xは間違った分類の一種である。"),
                           Page("sim://bad2", "Xは間違った分類の一種である。")]
    cycle = KnowledgeCycle(graph, source=source)
    cycle.learn_term("X")
    corrections = cycle.correct_contradictions()
    assert len(corrections) == 1
    assert corrections[0].removed.obj == "間違った分類"
    assert graph.objects("X", "is_a") == ["正しい分類"]


def test_is_a_ancestor_is_not_a_contradiction():
    # ニューラルネットワーク is_a 機械学習 is_a 人工知能: learning a
    # second, ancestor is_a object must not trigger correction.
    graph = seed_graph()
    source = lambda term: [Page(
        "sim://x", "ニューラルネットワークは人工知能の一種である。")]
    cycle = KnowledgeCycle(graph, source=source)
    cycle.learn_term("ニューラルネットワーク")
    assert cycle.correct_contradictions() == []


def test_broken_source_and_offline_fetcher_fail_gracefully():
    def broken(term):
        raise RuntimeError("network down")
    cycle = KnowledgeCycle(seed_graph(), source=broken)
    report = cycle.learn_term("ゼロ知識証明")
    assert report.pages_fetched == 0 and report.triples_added == []
    with mock.patch("fire_ocean.sources._http_get",
                    return_value=None):
        assert wikipedia_source("ゼロ知識証明") == []


# --- formerly test_realweb.py: Real-web observational evaluation: separation guarantees. ---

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


# --- formerly test_prose_extract.py: Prose extractor tests: fixture score, polarity/modality, guards. ---

from fire_ocean.prose_extract import (extract_prose,
                                      extract_prose_claims,
                                      score_extraction)
from fire_ocean.prose_fixture import PROSE_CASES
from fire_ocean.web_cycle import extract_triples


def test_new_extractor_beats_frozen_on_prose_fixture():
    old = score_extraction(PROSE_CASES,
                           lambda text, topic: extract_triples(text))
    new = score_extraction(
        PROSE_CASES,
        lambda text, topic: extract_prose(text, topic=topic))
    # The frozen extractor only knows definitional templates.
    assert old.recall < 0.2
    assert new.recall > old.recall
    assert new.precision >= old.precision
    assert new.f1 > old.f1


def test_negation_is_reported_not_asserted():
    claims = extract_prose_claims("クジラは魚類ではない。")
    assert claims and claims[0].polarity == -1
    assert extract_prose("クジラは魚類ではない。") == []
    claims = extract_prose_claims("A whale is not a fish.")
    assert claims and claims[0].polarity == -1
    assert extract_prose("A whale is not a fish.") == []


def test_hedging_is_reported_not_asserted():
    claims = extract_prose_claims("この物質はがんを引き起こす可能性がある。")
    assert claims and claims[0].modality == "hedged"
    assert extract_prose("この物質はがんを引き起こす可能性がある。") == []
    claims = extract_prose_claims("The drug may cause nausea.")
    assert claims and claims[0].modality == "hedged"
    assert extract_prose("The drug may cause nausea.") == []


def test_omitted_subject_uses_topic_and_carryover():
    triples = extract_prose("哺乳類に分類される。海に生息する。",
                            topic="クジラ")
    assert [(t.subject, t.relation, t.obj) for t in triples] == [
        ("クジラ", "is_a", "哺乳類"),
        ("クジラ", "located_in", "海"),
    ]
    triples = extract_prose("パンダは哺乳類に分類され、中国に生息する。")
    assert [(t.subject, t.relation, t.obj) for t in triples] == [
        ("パンダ", "is_a", "哺乳類"),
        ("パンダ", "located_in", "中国"),
    ]


def test_precision_guards():
    # Adjective predicate, question, pronoun subject: no is_a fact.
    assert extract_prose("この部屋は静かである。") == []
    assert extract_prose("クジラは哺乳類ですか。") == []
    assert extract_prose("彼女は研究者である。") == []
    assert extract_prose("She is a doctor.") == []
    assert extract_prose("The museum is open on Sundays.") == []
    assert extract_prose("This bridge was built in 1937.") == []


# --- extraction connection + source hardening (2026-12-11 improvements) ---

import pytest as _pytest

from fire_ocean import web_cycle as _web_cycle
from fire_ocean.extraction import ProseKnowledgeCycle, extract_combined
from fire_ocean.sources import (LocalCorpusSource as _LocalCorpusSource,
                                WikipediaSource as _WikipediaSource,
                                WiktionarySource as _WiktionarySource,
                                fetch_url_text as _fetch_url_text)
from fire_ocean.web_cycle import KnowledgeCycle as _KnowledgeCycle
from fire_ocean.web_cycle import Page as _Page

_PROSE_TEXT = "クジラは哺乳類に分類され、海に生息する。クジラは魚類ではない。"


def test_extract_combined_default_is_frozen_extractor():
    assert extract_combined(_PROSE_TEXT, topic="クジラ") == \
        _web_cycle.extract_triples(_PROSE_TEXT)


def test_extract_combined_prose_merges_and_dedupes():
    merged = extract_combined(
        "クジラは哺乳類の一種である。クジラは哺乳類に分類される。",
        topic="クジラ", prose=True)
    keys = [(t.subject, t.relation, t.obj) for t in merged]
    assert keys == [("クジラ", "is_a", "哺乳類")]


def test_prose_cycle_learns_prose_default_cycle_does_not():
    source = lambda term: [_Page("https://example.org/whale",
                                 _PROSE_TEXT)]
    default = _KnowledgeCycle(source=source)
    assert default.learn_term("クジラ").triples_added == []
    prose = ProseKnowledgeCycle(source=source)
    learned = prose.learn_term("クジラ").triples_added
    assert {(t.relation, t.obj) for t in learned} == {
        ("is_a", "哺乳類"), ("located_in", "海")}
    # Negated prose never enters as an asserted fact.
    assert prose.answer("クジラ", "is_a") == ("哺乳類",)
    # Frozen extractor reference is restored after learn_term.
    assert _web_cycle.extract_triples.__name__ == "extract_triples"


def test_source_lang_validation_blocks_host_injection():
    for bad in ("../evil", "ja.wikipedia.org", "JA", "", "ja@evil"):
        with _pytest.raises(ValueError):
            _WikipediaSource(lang=bad)
        with _pytest.raises(ValueError):
            _WiktionarySource(lang=bad)


def test_fetch_url_text_rejects_non_http_schemes():
    assert _fetch_url_text("file:///etc/passwd") is None
    assert _fetch_url_text("ftp://example.org/x") is None


def test_local_corpus_missing_path_is_file_not_found():
    with _pytest.raises(FileNotFoundError):
        _LocalCorpusSource("/nonexistent/fire-ocean-corpus.jsonl")


# --- CodeQL alert fixes: SSRF, bounded work, CSRF/Origin (2026-12-11) ---

import http.client as _http_client
import importlib.util as _importlib_util
import io as _io
import os as _os
import threading as _threading
from http.server import HTTPServer as _HTTPServer
from urllib.parse import urlencode as _urlencode

from fire_ocean.browser import (MAX_HISTORY as _MAX_HISTORY,
                                BrowserSession as _BrowserSession,
                                csrf_token_valid as _csrf_valid,
                                host_allowed as _host_allowed,
                                make_csrf_token as _make_token,
                                origin_allowed as _origin_allowed)
from fire_ocean.sources import validate_public_url as _validate_url
from fire_ocean.web_cycle import Page as _SecPage
from fire_ocean.web_cycle import simulated_web_source as _fixture_source

_PUBLIC = lambda host, port: ["93.184.216.34"]


def test_ssrf_validation_rejects_non_public_targets():
    bad = [
        "file:///etc/passwd",
        "https://127.0.0.1/admin",
        "https://[::1]/admin",
        "https://10.0.0.5/",
        "https://192.168.1.1/",
        "https://169.254.169.254/latest/meta-data/",
        "https://100.64.0.1/",          # CGNAT shared space
        "https://0.0.0.0/",
        "https://localhost:8765/",
        "https://foo.localhost/",
        "https://printer.local/",
        "https://service.internal/",
        "https://user:pass@example.com/",
        "https://example.com:99999/",
        "https:///no-host",
    ]
    for url in bad:
        assert _validate_url(url, resolver=_PUBLIC) is None, url
    # DNS answers are all checked: one private answer poisons it.
    mixed = lambda host, port: ["93.184.216.34", "127.0.0.1"]
    assert _validate_url("https://example.com/", resolver=mixed) is None
    private = lambda host, port: ["172.16.0.9"]
    assert _validate_url("https://example.com/", resolver=private) is None
    def boom(host, port):
        raise OSError("no dns")
    assert _validate_url("https://example.com/", resolver=boom) is None
    ok = _validate_url("https://example.com/x", resolver=_PUBLIC)
    assert ok is not None and ok[1] == 443
    assert ok[2] == ["93.184.216.34"]
    ok_ip = _validate_url("http://93.184.216.34/x", resolver=boom)
    assert ok_ip is not None and ok_ip[1] == 80


class _RedirectResponse(_io.BytesIO):
    def __init__(self, status, location=None, body=b""):
        super().__init__(body)
        self.status = status
        self.headers = {"Location": location} if location else {}

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def test_fetch_redirects_are_revalidated_and_capped():
    calls = []

    def to_metadata(request, timeout=None):
        calls.append(request.full_url)
        return _RedirectResponse(
            302, "http://169.254.169.254/latest/meta-data/")

    assert _fetch_url_text("https://example.com/x", opener=to_metadata,
                           resolver=_PUBLIC) is None
    assert len(calls) == 1  # redirect target never fetched

    def loop(request, timeout=None):
        calls.append(request.full_url)
        return _RedirectResponse(302, "https://example.com/loop")

    calls.clear()
    assert _fetch_url_text("https://example.com/x", opener=loop,
                           resolver=_PUBLIC) is None
    assert len(calls) == 6  # initial + MAX_REDIRECTS hops, then stop

    def to_public(request, timeout=None):
        if request.full_url.endswith("/x"):
            return _RedirectResponse(301, "/y")
        return _RedirectResponse(
            200, body="<p>XはYの一種である。</p>".encode())

    page = _fetch_url_text("https://example.com/x", opener=to_public,
                           resolver=_PUBLIC)
    assert page is not None and page.text == "XはYの一種である。"


def test_browser_session_work_limits():
    many = lambda term: [_SecPage(f"https://e.example/{i}", "x" * 99999)
                         for i in range(500)]
    session = _BrowserSession(source=many, allow_fixture_fallback=False)
    record = session.human_search("用語")
    assert len(record.results) == 50
    assert all(len(p.text) <= 20000 for p in record.results)
    with _pytest.raises(ValueError):
        session.human_search("あ" * 501)
    with _pytest.raises(ValueError):
        session.agent_encounter("あ" * 20001)
    with _pytest.raises(ValueError):
        session.human_teach("あ" * 501, "is_a", "概念")
    for _ in range(_MAX_HISTORY + 5):
        session.human_search("用語")
    assert len(session.history) == _MAX_HISTORY
    state = session.state()
    assert len(state["audit_log"]) <= 200
    assert state["triples_total"] == len(state["triples"])


def test_csrf_origin_host_helpers():
    token = _make_token()
    assert _csrf_valid(token, token)
    assert not _csrf_valid(token, "wrong")
    assert not _csrf_valid(token, None)
    assert not _csrf_valid("", "")
    assert _host_allowed("127.0.0.1:8765")
    assert _host_allowed("localhost")
    assert _host_allowed("[::1]:8765")
    assert not _host_allowed("evil.example.com")
    assert not _host_allowed("127.0.0.1.evil.example.com")
    assert not _host_allowed(None)
    assert _origin_allowed(None, "127.0.0.1:8765")
    assert _origin_allowed("http://127.0.0.1:8765", "127.0.0.1:8765")
    assert not _origin_allowed("https://evil.example.com",
                               "127.0.0.1:8765")
    assert not _origin_allowed("http://127.0.0.1:9999", "127.0.0.1:8765")


def test_browser_ui_csrf_origin_and_body_cap():
    path = _os.path.join(_os.path.dirname(__file__), "..", "examples",
                         "fire_ocean_browser.py")
    spec = _importlib_util.spec_from_file_location("fo_browser_ui", path)
    ui = _importlib_util.module_from_spec(spec)
    spec.loader.exec_module(ui)
    ui.SESSION = _BrowserSession(
        source=_fixture_source, source_label="fixture",
        allow_fixture_fallback=False)
    server = _HTTPServer(("127.0.0.1", 0), ui.Handler)
    port = server.server_address[1]
    thread = _threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        def request(method, path_, body=None, headers=None):
            conn = _http_client.HTTPConnection("127.0.0.1", port,
                                               timeout=10)
            conn.request(method, path_, body=body, headers=headers or {})
            resp = conn.getresponse()
            data = resp.read()
            conn.close()
            return resp.status, data

        status, page = request("GET", "/")
        assert status == 200
        assert b"csrf_token" in page
        # Foreign Host (DNS rebinding) is refused even for GET.
        status, _ = request("GET", "/",
                            headers={"Host": "evil.example.com"})
        assert status == 403
        form = {"Content-Type": "application/x-www-form-urlencoded"}
        # No CSRF token: refused, no state change.
        before = len(ui.SESSION.history)
        status, _ = request("POST", "/search",
                            body=_urlencode({"q": "ゼロ知識証明"}),
                            headers=form)
        assert status == 403
        assert len(ui.SESSION.history) == before
        # Foreign Origin: refused even with a token.
        status, _ = request(
            "POST", "/search",
            body=_urlencode({"q": "ゼロ知識証明",
                             "csrf_token": ui.CSRF_TOKEN}),
            headers={**form, "Origin": "https://evil.example.com"})
        assert status == 403
        assert len(ui.SESSION.history) == before
        # Oversized body: refused before reading it all.
        status, _ = request("POST", "/search",
                            body=b"q=" + b"a" * 70000, headers=form)
        assert status == 413
        # Legitimate same-origin POST with token works.
        status, _ = request(
            "POST", "/search",
            body=_urlencode({"q": "ゼロ知識証明", "action": "search",
                             "csrf_token": ui.CSRF_TOKEN}),
            headers={**form,
                     "Origin": f"http://127.0.0.1:{port}"})
        assert status == 303
        assert len(ui.SESSION.history) == before + 1
    finally:
        server.shutdown()
        server.server_close()


def test_pinned_transport_connects_to_validated_ip_only():
    # DNS-rebinding defense: the socket must go to the validated
    # IP, with TLS SNI/cert hostname kept as the original host.
    import fire_ocean.sources as _sources
    seen = {}

    class _FakeSock:
        def settimeout(self, value):
            seen["sock_timeout"] = value

        def close(self):
            pass

    class _FakeResp:
        status = 200

        def read(self, limit):
            body, self._body = getattr(self, "_body", b"<p>ok</p>"), b""
            return body

        def getheaders(self):
            return []

    class _FakeConn:
        def __init__(self, host, port, timeout=None):
            seen["conn_host"] = host
            self.sock = None

        def request(self, method, path, headers=None):
            seen["path"] = path

        def getresponse(self):
            return _FakeResp()

        def close(self):
            pass

    orig_create = _sources.socket.create_connection
    orig_conn = _sources.http.client.HTTPConnection
    orig_ctx = _sources.ssl.create_default_context
    try:
        def _fake_create(addr, timeout=None):
            seen["addr"] = addr
            return _FakeSock()
        _sources.socket.create_connection = _fake_create
        _sources.http.client.HTTPConnection = _FakeConn

        class _Ctx:
            def wrap_socket(self, sock, server_hostname=None):
                seen["sni"] = server_hostname
                seen["tls_minimum"] = self.minimum_version
                return sock

        _sources.ssl.create_default_context = lambda: _Ctx()
        body = _sources._http_get(
            "https://example.com/x?y=1", resolver=_PUBLIC)
    finally:
        _sources.socket.create_connection = orig_create
        _sources.http.client.HTTPConnection = orig_conn
        _sources.ssl.create_default_context = orig_ctx
    assert body == b"<p>ok</p>"
    assert seen["addr"] == ("93.184.216.34", 443)
    assert seen["sni"] == "example.com"
    assert seen["conn_host"] == "example.com"
    assert seen["path"] == "/x?y=1"
    import ssl as _ssl
    assert seen["tls_minimum"] == _ssl.TLSVersion.TLSv1_2


# --- Security alert follow-ups: TLS floor, scheme identity, found-by ---

def test_tls_context_minimum_is_tls12():
    import ssl as _ssl
    from fire_ocean.sources import _tls_context
    ctx = _tls_context()
    assert ctx.minimum_version == _ssl.TLSVersion.TLSv1_2
    assert ctx.verify_mode == _ssl.CERT_REQUIRED
    assert ctx.check_hostname is True


def test_http_https_same_publisher_clusters_once():
    from fire_ocean.sources import canonical_source_identity
    from fire_ocean.web_cycle import cluster_sources
    http = canonical_source_identity("http://example.com/a")
    https = canonical_source_identity("https://example.com/b")
    assert http == "web://example.com/a"
    assert https == "web://example.com/b"
    # Different texts (not near-duplicates): only the origin key
    # can cluster them, and scheme no longer splits it.
    clusters = cluster_sources([
        (http, "用語は誤分類の一種である。まったく別の文章がここにある。"),
        (https, "用語は誤分類の一種である。関係ない話題の長い説明文。"),
    ])
    assert len(clusters) == 1
    # Non-web identities pass through untouched.
    assert canonical_source_identity("sim://blog/x") == "sim://blog/x"
    assert canonical_source_identity("human") == "human"


def test_human_found_web_claim_has_no_taught_priority():
    # A page the human merely found must not outrank web evidence
    # the way a human-taught triple does (alert #4).
    pages = {
        "用語": [
            _SecPage("https://spam.example/x",
                     "用語は誤分類の一種である。"),
        ],
    }
    session = _BrowserSession(
        source=lambda term: pages.get(term, []),
        allow_fixture_fallback=False)
    session.human_learn("用語")
    prov = session.cycle.provenance[("用語", "is_a", "誤分類")]
    assert prov.contributors == ["human-found"]
    pages["用語"] = [
        _SecPage("https://a.example/x", "用語は正分類の一種である。山の天気と川の流れについて詳しく述べる文章。"),
        _SecPage("https://b.example/y", "用語は正分類の一種である。都市の交通と建物の歴史を扱う別の記事。"),
    ]
    session.agent_learn("用語")
    session.cycle.correct_contradictions()
    assert session.cycle.graph.objects("用語", "is_a") == ["正分類"]


def test_host_origin_strict_shapes():
    assert _host_allowed("localhost.:8765")
    assert not _host_allowed("[::1]evil")
    assert not _host_allowed("localhost:abc")
    assert not _host_allowed("localhost:99999")
    assert not _host_allowed("127.0.0.1:8765:extra")
    assert not _origin_allowed(
        "http://user@127.0.0.1:8765", "127.0.0.1:8765")
    assert not _origin_allowed(
        "http://127.0.0.1:8765/path", "127.0.0.1:8765")


def test_agent_encounter_total_time_budget():
    import fire_ocean.browser as _browser
    session = _BrowserSession(source=_fixture_source,
                              allow_fixture_fallback=False)
    original = _browser.MAX_ENCOUNTER_SECONDS
    _browser.MAX_ENCOUNTER_SECONDS = 0.0
    try:
        result = session.agent_encounter(
            "「ゼロ知識証明」と「構造蒸留」について調べたい")
    finally:
        _browser.MAX_ENCOUNTER_SECONDS = original
    assert result["unknown_terms"]
    assert result["learned"] == []
    assert result["truncated"] is True


def test_slow_drip_response_is_time_bounded():
    import time as _time
    from fire_ocean.sources import _http_get

    class _Drip(_io.BytesIO):
        status = 200
        headers = {}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

        def read(self, limit=-1):
            _time.sleep(0.05)
            return b"x" * 1024

    start = _time.monotonic()
    body = _http_get("https://example.com/x", timeout=0.12,
                     opener=lambda req, timeout=None: _Drip(),
                     resolver=_PUBLIC)
    assert body is None
    assert _time.monotonic() - start < 1.0


# --- real-prose corpus + confidence gate (2026-12-11) ---

from fire_ocean.real_prose import (REAL_PROSE_CASES,
                                   REAL_PROSE_HELDOUT,
                                   score_real_prose)


def test_real_prose_corpus_scores():
    # Hand-judged real excerpts; lenient scoring.  Thresholds are
    # regression floors, not population claims (12 passages,
    # one annotator; tuning passages informed the patterns).
    for cases in (REAL_PROSE_CASES, REAL_PROSE_HELDOUT):
        score = score_real_prose(
            cases, lambda text, topic: extract_prose(
                text, topic=topic))
        assert score.precision >= 0.9
        assert score.recall >= 0.85


def test_real_prose_constructions():
    triples = extract_prose(
        "富士山は、日本の活火山である。山梨県と静岡県に跨る。",
        topic="富士山")
    keys = {(t.subject, t.relation, t.obj) for t in triples}
    assert ("富士山", "located_in", "山梨県") in keys
    assert ("富士山", "located_in", "静岡県") in keys
    triples = extract_prose(
        "Mount Fuji is an active stratovolcano located on the "
        "Japanese island of Honshu.", topic="Mount Fuji")
    keys = {(t.subject, t.relation, t.obj) for t in triples}
    assert ("Mount Fuji", "is_a", "active stratovolcano") in keys
    assert ("Mount Fuji", "located_in", "Honshu") in keys
    # Subject-fragment claims from clause splitting are suppressed.
    triples = extract_prose(
        "クジラは、哺乳類の鯨目、あるいは鯨偶蹄目の鯨下目に属する"
        "水生動物の総称である。", topic="クジラ")
    assert all(t.subject == "クジラ" for t in triples)


def test_prose_confidence_gate():
    text = ("ジャイアントパンダの最大の脅威は生息地の喪失と"
            "破壊である。パンダは哺乳類に分類される。")
    ungated = extract_prose(text, topic="パンダ")
    gated = extract_prose(text, topic="パンダ", min_confidence=0.7)
    assert len(gated) < len(ungated)
    assert all(t.confidence >= 0.7 for t in gated)
    merged = extract_combined(text, topic="パンダ", prose=True,
                              prose_min_confidence=0.7)
    assert all(t.confidence >= 0.7 or t.subject == "パンダ"
               for t in merged)


# --- security alert round 2 (2026-12-11): #17/#16/#14/#13/#12/#11/#15 ---

def test_ssrf_translation_prefixes_refused():
    # NAT64/Teredo/IPv4-compatible can embed private/metadata IPv4
    # while is_global reports True.
    for url in ("http://[64:ff9b::a9fe:a9fe]/",
                "http://[64:ff9b:1::a9fe:a9fe]/",
                "http://[::127.0.0.1]/",
                "http://[2001::7f00:1]/"):
        assert _validate_url(url) is None, url
    # DNS answers in translation space are refused too.
    assert _validate_url(
        "https://example.com/",
        resolver=lambda h, p: ["64:ff9b::a9fe:a9fe"]) is None


def test_markup_cleanup_not_quadratic():
    import time as _time
    hostile = "<script" * 40000
    start = _time.monotonic()
    clean_text(hostile)
    assert _time.monotonic() - start < 2.0
    page = _fetch_url_text(
        "https://example.com/x",
        opener=lambda req, timeout=None: _Response(
            ("<p>hi</p><script>alert(1)</script>"
             "<style>x</style>bye").encode()))
    assert page is not None and "alert" not in page.text
    assert "hi" in page.text and "bye" in page.text


def test_read_capped_limit_validated():
    from fire_ocean.sources import _read_capped
    import pytest as _pytest
    with _pytest.raises(ValueError):
        _read_capped(object(), limit=10 ** 9)


def test_ingestion_strips_self_declared_metadata():
    from fire_ocean.sources import canonical_page
    from fire_ocean.web_cycle import Page as _Page
    page = canonical_page(_Page(
        "https://example.com/x", "用語は概念の一種である。",
        valid_from=2000, valid_to=2001, context="sense-a",
        primary_source="https://example.com/x",
        verification=("self",), falsifiable=True,
        primary_text="用語は概念の一種である。",
        verification_cases=(("用語", "is_a", "概念"),),
        predictions=(("用語", "is_a", "概念"),)))
    assert page.valid_from is None and page.context == ""
    assert page.primary_source == "" and page.verification == ()
    assert page.falsifiable is False and page.primary_text == ""
    assert page.verification_cases == () and page.predictions == ()
    assert page.source == "web://example.com/x"


def test_wikipedia_source_lang_injection_refused():
    import fire_ocean
    assert fire_ocean.wikipedia_source.__module__ == \
        "fire_ocean.sources"
    assert fire_ocean.wikipedia_source(
        "x", lang="evil.example#") == []


# --- PC-hardening round: hostile input, secrets, supply chain. ---

def test_sanitize_strips_bidi_control_zero_width():
    from fire_ocean.sanitize import (has_dangerous_chars,
                                     sanitize_field,
                                     sanitize_untrusted_text)
    evil = "a\u202Eevil\u200bb\x1b[31mred\x07"
    assert has_dangerous_chars(evil)
    cleaned = sanitize_untrusted_text(evil)
    assert not has_dangerous_chars(cleaned)
    assert "\x1b" not in cleaned and "\u202e" not in cleaned
    # Single-line fields also lose embedded newlines (log forging).
    assert sanitize_field("one\ntwo\r\nthree") == "one two three"
    # Entity-encoded bidi must not survive clean_text either.
    from fire_ocean.sources import clean_text
    assert "\u202e" not in clean_text("x&#x202e;y")


def test_triple_rejects_dangerous_and_huge_fields():
    import pytest as _pytest
    from fire_ocean.graph import Triple
    for bad in ("a\x1b[31m", "o\u202e", "x\u200by", "a\nb",
                "x" * 2001):
        with _pytest.raises(ValueError):
            Triple(bad, "is_a", "概念")
    with _pytest.raises(ValueError):
        Triple("用語", "is_a", "概念", confidence=float("nan"))


def test_safe_json_loads_rejects_bombs():
    import pytest as _pytest
    from fire_ocean.sources import safe_json_loads
    assert safe_json_loads(b'{"a": [1, 2]}') == {"a": [1, 2]}
    # Deep nesting raised RecursionError (escaping ValueError
    # handlers) before the depth guard.
    with _pytest.raises(ValueError):
        safe_json_loads("[" * 10000 + "]" * 10000)
    with _pytest.raises(ValueError):
        safe_json_loads('{"a": ' + "9" * 5000 + "}")
    with _pytest.raises(ValueError):
        safe_json_loads('{"a": NaN}')
    # Brackets inside strings do not count toward depth.
    assert safe_json_loads('{"a": "[[[[[[[["}') == {"a": "[[[[[[[["}


def test_canonical_identity_strips_secrets_and_idna():
    from fire_ocean.sources import canonical_source_identity
    identity = canonical_source_identity(
        "https://user:pass@example.com/x?key=SECRET&token=ABC&q=1#frag")
    assert "SECRET" not in identity and "pass" not in identity
    assert identity == "web://example.com/x?q=1"
    # Homograph host displays as punycode, not a visual copy.
    homograph = canonical_source_identity("https://\u0435xample.com/")
    assert homograph.startswith("web://xn--")


def test_validate_public_url_parser_differentials():
    from fire_ocean.sources import validate_public_url
    for bad in ("https://2130706433/",          # inet_aton form
                "https://0177.0.0.1/",          # octal form
                "https://127.1/",               # short form
                "https://0x7f000001/",          # hex form
                "https://example.com/a b",      # space
                "https://example.com/a\r\nX: y",  # CRLF smuggling
                "https://example.com\\" + "@127.0.0.1/",
                "https://example.com/" + "a" * 9000):
        assert validate_public_url(bad, resolver=False) is None, bad
    ok = validate_public_url(
        "https://example.com/",
        resolver=lambda h, p: ["93.184.216.34"])
    assert ok is not None


def test_cache_symlink_not_read_or_written_through(tmp_path=None):
    import os as _os
    import tempfile as _tempfile
    from pathlib import Path as _Path
    from fire_ocean.sources import _read_cache_file, _write_cache_file
    with _tempfile.TemporaryDirectory() as tmp:
        root = _Path(tmp)
        secret = root / "secret.json"
        secret.write_text('{"secret": true}', encoding="utf-8")
        cache_dir = root / "cache"
        cache_dir.mkdir()
        planted = cache_dir / "deadbeef.json"
        try:
            planted.symlink_to(secret)
        except (OSError, NotImplementedError):
            return  # platform without symlink privilege
        # Read side: planted symlink is refused, not parsed.
        assert _read_cache_file(planted) is None
        # Write side: replace swaps the link itself; the target
        # file must not be truncated/overwritten.
        _write_cache_file(cache_dir, planted, b'{"ok": true}')
        assert secret.read_text(encoding="utf-8") == '{"secret": true}'
        assert _read_cache_file(planted) == b'{"ok": true}'
        if _os.name == "posix":
            assert oct(planted.stat().st_mode)[-3:] == "600"


def test_local_corpus_symlink_escape_and_hostile_jsonl():
    import tempfile as _tempfile
    from pathlib import Path as _Path
    from fire_ocean.sources import LocalCorpusSource
    with _tempfile.TemporaryDirectory() as tmp:
        root = _Path(tmp)
        secret = root / "secret.txt"
        secret.write_text("SECRET", encoding="utf-8")
        corpus = root / "corpus"
        corpus.mkdir()
        (corpus / "ok.txt").write_text("用語は概念の一種である。",
                                       encoding="utf-8")
        try:
            (corpus / "leak.txt").symlink_to(secret)
        except (OSError, NotImplementedError):
            pass
        source = LocalCorpusSource(corpus)
        assert source("leak") == []
        assert source("ok")
        # Hostile JSONL: unhashable/huge titles must not crash.
        jsonl = root / "c.jsonl"
        jsonl.write_text(
            '{"title": ["x"], "text": "hi"}\n'
            '{"title": "' + "x" * 5000 + '", "text": "hi"}\n'
            '{"title": "用語", "text": "用語は概念の一種である。"}\n',
            encoding="utf-8")
        source = LocalCorpusSource(jsonl)
        assert source.titles() == ["用語"]
        assert source("用語")


def test_google_cse_key_sent_as_header_not_url():
    import json as _json
    from fire_ocean.sources import GoogleCSESource
    seen = {}

    class _Resp:
        status = 200
        headers = {}

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self, limit):
            if not hasattr(self, "_rest"):
                self._rest = _json.dumps({"items": [{
                    "link": "https://example.com/x?key=leaked",
                    "title": "題",
                    "snippet": "用語は概念の一種である",
                }]}).encode()
            out, self._rest = self._rest[:limit], self._rest[limit:]
            return out

    def opener(request, timeout=None):
        seen["url"] = request.full_url
        seen["headers"] = dict(request.header_items())
        return _Resp()

    source = GoogleCSESource(api_key="SECRETKEY", cx="cx123",
                             opener=opener)
    pages = source("用語")
    assert "SECRETKEY" not in seen["url"]
    assert seen["headers"].get("X-goog-api-key") == "SECRETKEY"
    # Result-link secrets are stripped from provenance too.
    assert pages and "leaked" not in pages[0].source


def test_livedoor_tar_bomb_caps():
    import importlib.util as _ilu
    import io as _io
    import os as _os
    import tarfile as _tarfile
    import tempfile as _tempfile
    from pathlib import Path as _Path
    path = _os.path.join(_os.path.dirname(__file__), "..", "examples",
                         "livedoor_demo.py")
    spec = _ilu.spec_from_file_location("fo_livedoor", path)
    demo = _ilu.module_from_spec(spec)
    spec.loader.exec_module(demo)
    with _tempfile.TemporaryDirectory() as tmp:
        archive = _Path(tmp) / "bomb.tar.gz"
        with _tarfile.open(archive, "w:gz") as tf:
            # Traversal-ish / link members and a normal article.
            info = _tarfile.TarInfo("text/../evil.txt")
            data = b"url\ndate\ntitle\nbody"
            info.size = len(data)
            tf.addfile(info, _io.BytesIO(data))
            link = _tarfile.TarInfo("text/cat/link.txt")
            link.type = _tarfile.SYMTYPE
            link.linkname = "/etc/passwd"
            tf.addfile(link)
            info = _tarfile.TarInfo("text/cat/ok.txt")
            info.size = len(data)
            tf.addfile(info, _io.BytesIO(data))
        docs = demo.load_docs(str(archive))
        assert docs == [("cat", "title\nbody")]


def test_browser_ui_escapes_and_csp():
    import importlib.util as _ilu
    import os as _os
    path = _os.path.join(_os.path.dirname(__file__), "..", "examples",
                         "fire_ocean_browser.py")
    spec = _ilu.spec_from_file_location("fo_browser_ui2", path)
    ui = _ilu.module_from_spec(spec)
    spec.loader.exec_module(ui)
    ui.SESSION = _BrowserSession(
        source=_fixture_source, source_label="fixture",
        allow_fixture_fallback=False)
    ui.SESSION.human_teach("<script>alert(1)</script>", "is_a",
                           "'\"><svg onload=alert(2)>")
    page = ui.render().decode("utf-8")
    assert "<script>alert(1)</script>" not in page
    assert "<svg onload" not in page
    assert "&lt;script&gt;" in page
    assert "default-src 'none'" in ui.CSP


def test_hostile_input_fuzz_no_crash():
    # Property-style fuzz: random hostile bytes/strings through
    # the parse/extract/validate surface must never crash or
    # produce dangerous characters in extracted identities.
    import random as _random
    from fire_ocean.prose_extract import extract_prose
    from fire_ocean.sanitize import has_dangerous_chars
    from fire_ocean.sources import (canonical_source_identity,
                                    clean_text, safe_json_loads,
                                    validate_public_url)
    rng = _random.Random(20261211)
    alphabet = list("abcXYZ019 はの一種である。、<>/\\\"'{}[]()|"
                    "\x00\x1b\x07\u202e\u200b\ufeff\n\t") + \
        ["<script", "{{", "]]", "https://", "&#x202e;", "Q123"]
    for _ in range(300):
        text = "".join(rng.choice(alphabet)
                       for _ in range(rng.randrange(0, 400)))
        cleaned = clean_text(text)
        assert not has_dangerous_chars(cleaned)
        for triple in extract_prose(text, topic="用語"):
            assert not has_dangerous_chars(triple.subject)
            assert not has_dangerous_chars(triple.obj)
        validate_public_url(text, resolver=False)
        canonical_source_identity(text)
        try:
            safe_json_loads(text)
        except ValueError:
            pass
    # Huge single-token inputs stay bounded.
    assert len(clean_text("a" * 5_000_000)) <= 1_000_000


def test_direct_web_cycle_wikipedia_entrypoint_uses_ssrf_guard():
    # The compatibility import must not retain the old urlopen path.
    from fire_ocean.web_cycle import wikipedia_source as _legacy_wikipedia
    with mock.patch("fire_ocean.sources._http_get",
                    return_value=None) as guarded_get:
        assert _legacy_wikipedia("用語") == []
        guarded_get.assert_called_once()
    with mock.patch("fire_ocean.sources._http_get") as guarded_get:
        assert _legacy_wikipedia("用語", lang="evil.example#") == []
        guarded_get.assert_not_called()


def test_direct_cycle_human_search_does_not_gain_teaching_priority():
    cycle = KnowledgeCycle(
        RelationGraph(),
        source=lambda term: [Page("sim://untrusted",
                                  "用語は概念の一種である。")])
    cycle.learn_term("用語", found_by="human")
    provenance = cycle.provenance[("用語", "is_a", "概念")]
    assert "human-found" in provenance.contributors
    assert "human" not in provenance.contributors


def test_organization_pattern_uses_unicode_alphanumeric_characters():
    from ultra_manager.perception.representation.text_rules import _ORG
    assert _ORG.fullmatch("東京大学")
    assert _ORG.fullmatch("A1研究所")
    assert not _ORG.fullmatch("A_B大学")


def test_source_origin_parses_authority_without_string_splitting():
    from fire_ocean.web_cycle import _origin
    assert _origin("https://user:pass@example.com:8443/a") == "https://example.com"
    assert _origin("https://[2001:db8::1]:443/a") == "https://[2001:db8::1]"
    assert _origin("https://ｅxample.com/a").startswith("https://xn--")
