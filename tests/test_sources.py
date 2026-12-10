"""Real-source adapters, tested offline with fake openers / local files."""

import io
import json
import tempfile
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
        assert "ja.wikipedia.org" in pages[0].source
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
    assert "wikidata.org" in pages[0].source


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
    assert "key=test-key" in opener.calls[0]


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
