"""Active learning (hard-positive mining) + decoupled span + real corpus pool.

Local only, nothing pushed. Sealed held-out NOT read/run.
(1) Pool: livedoor news corpus ldcc-20140209 (Rondhuit distribution;
    articles copyright livedoor, research use, NOT redistributed/committed).
    ~12k sentences sampled. Teacher silver vs abstained pool.
(2) Mining: rank teacher-abstained by student P(asserted); precision@K
    measured on labeled sets (oracle simulation, labeled as such);
    real-pool yield estimated from that precision.
(3) Span decoupling: silver-span tagger vs gold-span tagger
    (template+boundary-train gold; hand40 excluded = eval) vs
    particle-chunking proposer (teacher-independent) vs chunker-distilled
    tagger trained on pool pseudo-spans. Modality fixed.
"""
from __future__ import annotations
import collections, json, random, re, sys, tarfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "silver-hardneg"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "learned-candidates"))
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import pipeline as pl          # noqa: E402  (sets prev.CLASSES, seed rng)
import experiment as prev      # noqa: E402

rng = random.Random(11)
HERE = Path(__file__).parent

# ---------- 1. livedoor pool ----------
def livedoor_sentences(target=12000):
    tar = HERE / "corpus/ldcc.tar.gz"
    by_cat = collections.defaultdict(list)
    with tarfile.open(tar) as tf:
        for m in tf.getmembers():
            parts = m.name.split("/")
            if len(parts) != 3 or not m.name.endswith(".txt"):
                continue
            if parts[2] in ("LICENSE.txt",):
                continue
            raw = tf.extractfile(m).read().decode("utf-8", "ignore")
            lines = raw.splitlines()
            body = "".join(lines[3:])  # url, date, title, body...
            for s in re.split(r"(?<=[。！？])", body):
                s = " ".join(s.split()).strip()
                if (10 <= len(s) <= 80 and s.endswith("。")
                        and re.search(r"[ぁ-ん]", s)
                        and "http" not in s and "【" not in s
                        and not re.search(r"[A-Za-z]{6,}", s)):
                    by_cat[parts[1]].append(s)
    pool, seen = [], set()
    cats = sorted(by_cat)
    for c in cats:
        rng.shuffle(by_cat[c])
    # round-robin across categories for diversity
    idx = collections.Counter()
    while len(pool) < target:
        progressed = False
        for c in cats:
            while idx[c] < len(by_cat[c]) and by_cat[c][idx[c]] in seen:
                idx[c] += 1
            if idx[c] < len(by_cat[c]):
                s = by_cat[c][idx[c]]; idx[c] += 1
                seen.add(s); pool.append((c, s)); progressed = True
                if len(pool) >= target:
                    break
        if not progressed:
            break
    return pool, {c: len(v) for c, v in by_cat.items()}

# ---------- chunking span proposer (teacher-independent) ----------
STOP_LEAD = re.compile(r"^(?:[^、。]{0,12}[、])")
def clean_np(s):
    s = STOP_LEAD.sub("", s)
    s = re.sub(r"^(?:しかし|そして|また|なお|一方|そのため|このため|特に|現在|今後|今回|当日|同日|同社|同氏)[、]?", "", s)
    # keep last noun-ish chunk: drop leading modifiers ending in の/な/た/る+名詞 is hard; keep tail after last 、
    if "、" in s:
        s = s.split("、")[-1]
    return s.strip(" 「」『』・")

def chunk_spans(text):
    """Particle-structure spans, applied regardless of teacher assertion."""
    t = text.rstrip("。")
    subj = obj = None
    m = re.search(r"^(.{1,30}?)(?:は|が|も)(?=[^はがも])", t)
    if m:
        subj = clean_np(m.group(1))
    m = re.search(r"([^、。]{1,24}?)を(?=[^を])", t)
    if m:
        cand = clean_np(m.group(1))
        # object NP usually short; take tail after particles
        cand = re.split(r"[はがにへとで]", cand)[-1]
        obj = cand if 1 <= len(cand) <= 16 else None
    if subj and not (1 <= len(subj) <= 16):
        subj = subj[-16:]
    return subj, obj

class ChunkTagger:
    def tag(self, text):
        s, o = chunk_spans(text)
        spans = {}
        if s: spans["S"] = s
        if o: spans["O"] = o
        return spans, 0.7

def main():
    # replicate previous data sequence exactly
    train_t = prev.generate(prev.train_templates(), 1500)
    prev.generate(prev.train_templates(), 400)
    dev_unseen = prev.generate(prev.unseen_templates(), 400)
    hand = [dict(text=t, modality=m, spans=pl.spans_of(t, s, o), subj=s, obj=o)
            for t, m, s, o in prev.HAND]
    boundary_train, boundary_test = pl.to_data(pl.b_train), pl.to_data(pl.b_test)
    real_prev = pl.real_sentences()
    synth = pl.synth_diverse(2500)
    silver_prev, _ = pl.make_silver(real_prev + [d["text"] for d in synth])

    pool_pairs, cat_counts = livedoor_sentences(12000)
    pool = [s for _, s in pool_pairs]
    pool_cats = collections.Counter(c for c, _ in pool_pairs)
    silver_pool, abst_pool_n = pl.make_silver(pool)
    silver_texts = {d["text"] for d in silver_pool}
    abstained = [s for s in pool if s not in silver_texts]
    print(f"pool {len(pool)} cats={dict(pool_cats)}")
    print(f"teacher silver {len(silver_pool)} "
          f"{collections.Counter(d['modality'] for d in silver_pool)} "
          f"abstained {len(abstained)}")

    # modality models
    def train_nb(data, weights=None):
        return pl.WNB().fit(data, weights)
    g_data = silver_prev + train_t + boundary_train
    g_w = [1.0]*(len(silver_prev)+len(train_t)) + [10.0]*len(boundary_train)
    nb_prev = train_nb(g_data, g_w)                       # previous best g
    new_data = silver_pool + train_t + boundary_train
    new_w = [1.0]*(len(silver_pool)+len(train_t)) + [10.0]*len(boundary_train)
    nb_new = train_nb(new_data, new_w)                    # pool-expanded
    both_data = silver_prev + silver_pool + train_t + boundary_train
    both_w = [1.0]*(len(silver_prev)+len(silver_pool)+len(train_t)) + [10.0]*len(boundary_train)
    nb_both = train_nb(both_data, both_w)

    # ---------- 2. hard-positive mining (labeled oracle simulation) ----
    # labeled pool disjoint from eval: fresh synth-diverse + fresh templates
    lab_synth = pl.synth_diverse(2000)
    lab_tmpl = prev.generate(prev.train_templates() + prev.unseen_templates(), 1000)
    labeled = [dict(text=d["text"], modality=d["gold_modality"],
                    subj=d["subj"], obj=d["obj"]) for d in lab_synth] + lab_tmpl
    lab_abst, lab_silver = [], 0
    for d in labeled:
        if pl.silver_label(d["text"]) is None:
            lab_abst.append(d)
        else:
            lab_silver += 1
    hard_pos = [d for d in lab_abst if d["modality"] == "asserted"]
    base_rate = len(hard_pos) / len(lab_abst) if lab_abst else 0
    def rank_key(d):
        p = nb_new.predict_proba(d["text"])
        return p.get("asserted", 0.0)
    ranked = sorted(lab_abst, key=rank_key, reverse=True)
    mining = {"labeled_pool": len(labeled), "teacher_abstained": len(lab_abst),
              "hard_positives_in_abstained": len(hard_pos),
              "base_rate_random": round(base_rate, 3), "precision_at_k": {}}
    for k in (50, 100, 300):
        top = ranked[:k]
        prec = sum(1 for d in top if d["modality"] == "asserted") / len(top)
        mining["precision_at_k"][k] = round(prec, 3)
    print("mining:", mining)

    # active-learning value: oracle-label top-K vs random-K, retrain modality
    def oracle_rows(rows):
        return [dict(text=d["text"], modality=d["modality"],
                     spans=pl.spans_of(d["text"], d["subj"], d["obj"]),
                     subj=d["subj"], obj=d["obj"]) for d in rows]
    active_results = {}
    for k in (100, 300):
        for name, rows in (("topk", ranked[:k]),
                           ("random", rng.sample(lab_abst, k))):
            data = new_data + oracle_rows(rows)
            w = new_w + [10.0]*k
            nb = train_nb(data, w)
            active_results[f"{name}{k}"] = {
                sname: prev.evaluate(ds, lambda t, nb=nb: prev.hybrid_system(t, nb, ChunkTagger(), 0.6))
                for sname, ds in (("unseen", dev_unseen), ("hand", hand),
                                  ("boundary", boundary_test))}
    print("active:", json.dumps(active_results, ensure_ascii=False))

    # real-pool mining: rank abstained, categorize top-300, estimate yield
    real_ranked = sorted(abstained,
                         key=lambda t: nb_new.predict_proba(t).get("asserted", 0),
                         reverse=True)
    top300 = real_ranked[:300]
    def categorize(t):
        s, o = chunk_spans(t)
        if re.search(r"たい|ほしい|たいな", t): return "wish-cue"
        if re.search(r"ない|なかった|ません", t): return "negation-cue"
        if re.search(r"らしい|そうだ|という|とみられる|見込み", t): return "hearsay/hedge-cue"
        if re.search(r"たら|れば|なら|場合", t): return "conditional-cue"
        if s and o: return "assertable-shape (subj+obj chunk)"
        if s: return "subj-only chunk"
        return "no chunk"
    top_cats = collections.Counter(categorize(t) for t in top300)
    est_yield = mining["precision_at_k"][300] * 300
    print("real top300 categories:", dict(top_cats),
          "estimated hard positives ~", round(est_yield))

    # ---------- 3. span decoupling (modality fixed = nb_new) ----------
    silver_span_data = [d for d in silver_pool + silver_prev if d["spans"]]
    rng.shuffle(silver_span_data)
    tag_silver = prev.Tagger().fit(silver_span_data[:4000], epochs=4)
    gold_span_data = [d for d in train_t + boundary_train if d["spans"]]
    tag_gold = prev.Tagger().fit(gold_span_data * 3, epochs=4)
    # chunker-distilled: pseudo-spans on pool (teacher-independent)
    pseudo = []
    for t in pool[:6000]:
        s, o = chunk_spans(t)
        if s and o:
            pseudo.append(dict(text=t, modality="asserted",
                               spans=pl.spans_of(t, s, o), subj=s, obj=o))
    tag_distill = prev.Tagger().fit(pseudo[:4000], epochs=4)
    print(f"span train: silver {min(4000,len(silver_span_data))} "
          f"gold {len(gold_span_data)}x3 pseudo {len(pseudo)}")

    # span-only recovery on gold-asserted eval items (modality oracle)
    def span_recovery(data, tagger):
        rows = [d for d in data if d["modality"] == "asserted"]
        ok = 0
        for d in rows:
            spans, _ = tagger.tag(d["text"])
            if prev.match(spans.get("S"), d["subj"]) and prev.match(spans.get("O"), d["obj"]):
                ok += 1
        return f"{ok}/{len(rows)}"
    span_cmp = {}
    for name, tg in (("silver_span", tag_silver), ("gold_span", tag_gold),
                     ("chunker", ChunkTagger()), ("chunker_distilled", tag_distill)):
        span_cmp[name] = {sname: span_recovery(ds, tg) for sname, ds in
                          (("unseen", dev_unseen), ("hand", hand),
                           ("boundary_asserted_none", boundary_test))}
    print("span-only recovery:", span_cmp)

    # ---------- 4. combined ----------
    eval_sets = {"unseen": dev_unseen, "hand": hand, "boundary": boundary_test}
    systems = {
        "prev_best_g_hybrid(silver-span)": (nb_prev, tag_silver),
        "pool_modality+silver_span": (nb_new, tag_silver),
        "pool_modality+gold_span": (nb_new, tag_gold),
        "pool_modality+chunker": (nb_new, ChunkTagger()),
        "pool_modality+chunker_distilled": (nb_new, tag_distill),
        "both_silver_modality+chunker": (nb_both, ChunkTagger()),
    }
    combined = {}
    for name, (nb, tg) in systems.items():
        combined[name] = {
            sname: prev.evaluate(ds, lambda t, nb=nb, tg=tg:
                                 prev.hybrid_system(t, nb, tg, 0.6))
            for sname, ds in eval_sets.items()}
        for sname, ds in eval_sets.items():
            combined[name][sname]["asserted_preds"] = sum(
                1 for d in ds if prev.hybrid_system(d["text"], nb, tg, 0.6)["modality"] == "asserted")
    for sname in eval_sets:
        print(f"\n== {sname} ==")
        for name, res in combined.items():
            r = res[sname]
            print(f"{name:38s} mod={r['modality_acc']:.3f} rec={r['recovery']} "
                  f"forb={r['forbidden']} conf={r['confident_errors']} abst={r['abstain']}")

    results = {
        "pool": {"sentences": len(pool), "by_category": dict(pool_cats),
                 "available_by_category": cat_counts,
                 "teacher_silver": len(silver_pool),
                 "silver_modality": dict(collections.Counter(d["modality"] for d in silver_pool)),
                 "teacher_abstained": len(abstained)},
        "mining_labeled_oracle_simulation": mining,
        "active_learning_value": active_results,
        "real_pool_top300_categories": dict(top_cats),
        "real_pool_estimated_hard_positives_in_top300": round(est_yield, 1),
        "span_only_recovery": span_cmp,
        "combined_hybrid": combined,
    }
    (HERE / "results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2))
    print("wrote results.json")

if __name__ == "__main__":
    main()
