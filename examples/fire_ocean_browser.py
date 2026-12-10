"""Fire Ocean Browser UI: human and Fire Ocean search together.

Run: python examples/fire_ocean_browser.py [--port 8765] [--fixture]

Dependency-free stdlib http.server UI over BrowserSession.  By
default searches hit the real Japanese Wikipedia API (massive
information or it is meaningless); --fixture forces the simulated
corpus, clearly labeled, for offline demos.  If the real source
returns nothing and the fixture knows the term, the fallback is
labeled in the history and audit log.
"""

import argparse
import html
import os
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fire_ocean.browser import BrowserSession
from fire_ocean.web_cycle import simulated_web_source

SESSION: BrowserSession | None = None
LAST_RESULTS: list = []


def render() -> bytes:
    state = SESSION.state()
    esc = html.escape
    history = "".join(
        f"<li>[{esc(h['who'])}] {esc(h['query'])} "
        f"({h['n_results']} results, {esc(h['source_label'])})</li>"
        for h in state["history"])
    results = "".join(
        f"<li><b>{esc(p.source)}</b><br>{esc(p.text[:500])}</li>"
        for p in LAST_RESULTS)
    triples = "".join(
        f"<li>{esc(t['subject'])} -[{esc(t['relation'])}]-&gt; "
        f"{esc(t['obj'])} (conf {t['confidence']:.2f}, "
        f"found by {esc(', '.join(t['found_by']) or 'seed')}) "
        f"<form method='post' action='/wrong' style='display:inline'>"
        f"<input type='hidden' name='s' value='{esc(t['subject'])}'>"
        f"<input type='hidden' name='r' value='{esc(t['relation'])}'>"
        f"<input type='hidden' name='o' value='{esc(t['obj'])}'>"
        f"<button>wrong</button></form></li>"
        for t in state["triples"])
    audit = "".join(
        f"<li>[{esc(e['step'])}] {esc(e['detail'])}</li>"
        for e in state["audit_log"])
    page = f"""<!DOCTYPE html><html lang="ja"><head><meta charset="utf-8">
<title>Fire Ocean Browser</title></head><body>
<h1>Fire Ocean Browser</h1>
<p>Search source: <b>{esc(state['source_label'])}</b></p>
<p>Available sources: {esc(', '.join(
    a['label'] for a in state['available_sources']))}</p>
<h2>Search (human)</h2>
<form method="post" action="/search">
<input name="q" size="40" placeholder="用語">
<button name="action" value="search">search</button>
<button name="action" value="learn">search + add to graph</button>
</form>
<h2>Agent encounter</h2>
<form method="post" action="/encounter">
<input name="text" size="60" placeholder="未知の用語を含む文">
<button>agent reads &amp; looks up unknowns</button>
</form>
<h2>Teach / confirm (human)</h2>
<form method="post" action="/teach">
<input name="s" placeholder="subject">
<input name="r" placeholder="relation">
<input name="o" placeholder="object">
<button>teach</button>
</form>
<h2>Last results</h2><ul>{results}</ul>
<h2>Search history (shared)</h2><ul>{history}</ul>
<h2>Graph triples</h2><ul>{triples}</ul>
<h2>Audit log</h2><ul>{audit}</ul>
</body></html>"""
    return page.encode("utf-8")


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        body = render()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        global LAST_RESULTS
        length = int(self.headers.get("Content-Length", 0))
        form = parse_qs(self.rfile.read(length).decode("utf-8"))
        get = lambda k: form.get(k, [""])[0].strip()
        if self.path == "/search" and get("q"):
            if get("action") == "learn":
                SESSION.human_learn(get("q"))
            LAST_RESULTS = SESSION.history[-1].results \
                if SESSION.history else []
            if get("action") != "learn":
                LAST_RESULTS = SESSION.human_search(get("q")).results
        elif self.path == "/encounter" and get("text"):
            SESSION.agent_encounter(get("text"))
            LAST_RESULTS = (SESSION.history[-1].results
                            if SESSION.history else [])
        elif self.path == "/teach" and get("s") and get("r") and get("o"):
            SESSION.human_teach(get("s"), get("r"), get("o"))
        elif self.path == "/wrong" and get("s"):
            SESSION.human_mark_wrong(get("s"), get("r"), get("o"))
        self.send_response(303)
        self.send_header("Location", "/")
        self.end_headers()

    def log_message(self, *args):
        pass


def main():
    global SESSION
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--fixture", action="store_true",
                        help="use simulated corpus (offline demo only)")
    args = parser.parse_args()
    if args.fixture:
        SESSION = BrowserSession(
            source=simulated_web_source,
            source_label="simulated fixture [offline demo]",
            allow_fixture_fallback=False)
    else:
        SESSION = BrowserSession()  # real Wikipedia by default
    print(f"Fire Ocean Browser: http://127.0.0.1:{args.port}/ "
          f"(source: {SESSION.source_label})")
    HTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
