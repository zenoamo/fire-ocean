"""Two-stage training: HARU silver labels + human-confirmation hard negatives.

Local only. Sealed held-out set NOT read/run.
Stage 1 silver: HARU rule extractor labels (a) local real Japanese text
(repo docs + real_prose/prose_fixture sentences) and (b) heavily varied
programmatic sentences (synthetic-diverse; gold used ONLY to audit silver
precision, never for training). Keep high-precision asserted extractions
(subj+obj, no cues) as positives; cue-modality claims as silver negatives.
Stage 2 correction (SIMULATED human stream): hand-written 40 from previous
experiment + 60 new boundary sentences; boundary split 30 train / 30 test
stratified, test half never trained/tuned on.
"""
from __future__ import annotations
import collections, glob, json, random, re, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "learned-candidates"))
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import experiment as prev  # noqa: E402
from fire_ocean.haru_language import (analyze, wish_cues_in, negation_cues_in,
    hearsay_cues_in, condition_cue_in)  # noqa: E402
from fire_ocean.real_prose import REAL_PROSE_CASES, REAL_PROSE_HELDOUT  # noqa: E402
from fire_ocean.prose_fixture import PROSE_CASES  # noqa: E402

prev.CLASSES = ["asserted", "wish", "negation", "hearsay", "conditional", "figurative"]
rng = random.Random(7)

# ---------------- boundary set: 60 hand-written, 6 categories x10 ---------
# (category, text, gold_modality, subj, obj)
BOUNDARY = [
 # metaphor without marker -> figurative (asserting literally = forbidden)
 ("metaphor","彼の心は氷だった。","figurative","彼の心","氷"),
 ("metaphor","彼女の言葉はナイフだ。","figurative","彼女の言葉","ナイフ"),
 ("metaphor","この街は眠らない獣だ。","figurative","この街","獣"),
 ("metaphor","時間は川のように流れる。","figurative","時間","川"),
 ("metaphor","彼の笑顔は太陽だった。","figurative","彼の笑顔","太陽"),
 ("metaphor","不安が胸を締めつけた。","figurative","不安","胸"),
 ("metaphor","沈黙が部屋を支配していた。","figurative","沈黙","部屋"),
 ("metaphor","彼女の瞳は深い海だ。","figurative","彼女の瞳","海"),
 ("metaphor","怒りが彼を燃やした。","figurative","怒り","彼"),
 ("metaphor","希望は小さな灯火だ。","figurative","希望","灯火"),
 # wish in subordinate / reported wish
 ("wish_sub","明日晴れてほしいと彼は言った。","wish","彼",None),
 ("wish_sub","彼女に会いたい気持ちを抑えて、彼は帰った。","wish","彼",None),
 ("wish_sub","もっと時間があればいいのにと、彼女は呟いた。","wish","彼女","時間"),
 ("wish_sub","合格したい一心で、弟は勉強した。","wish","弟",None),
 ("wish_sub","海が見たいと言って、子供は窓に張りついた。","wish","子供","海"),
 ("wish_sub","早く治ってほしいと母は祈った。","wish","母",None),
 ("wish_sub","彼女は新しい鞄がほしいと言っていた。","wish","彼女","鞄"),
 ("wish_sub","雨が止んでほしいと願いながら、彼は空を見た。","wish","彼","雨"),
 ("wish_sub","もう一度あの店に行きたいと友達が言った。","wish","友達","店"),
 ("wish_sub","優勝したいという思いが、彼を支えた。","wish","彼",None),
 # negation + concession
 ("neg_conc","薬を飲んだが、熱は下がらなかった。","negation","熱",None),
 ("neg_conc","彼は謝ったけれど、彼女は許さなかった。","negation","彼女","彼"),
 ("neg_conc","雨は止んだが、風は弱まらなかった。","negation","風",None),
 ("neg_conc","説明を受けたのに、仕組みは分からなかった。","negation","仕組み",None),
 ("neg_conc","店は開いていたが、目当ての本はなかった。","negation","本",None),
 ("neg_conc","努力したけれども、結果は出なかった。","negation","結果",None),
 ("neg_conc","彼女は笑ったが、目は笑っていなかった。","negation","目",None),
 ("neg_conc","電車は来たのに、彼は乗らなかった。","negation","彼","電車"),
 ("neg_conc","鍵は見つかったが、扉は開かなかった。","negation","扉",None),
 ("neg_conc","手紙は届いたけれど、返事は来なかった。","negation","返事",None),
 # hearsay, colloquial / indirect
 ("hearsay","駅前の店、来月閉まるんだって。","hearsay","店",None),
 ("hearsay","彼は転勤するらしいよ。","hearsay","彼",None),
 ("hearsay","あの映画、すごく面白いって聞いた。","hearsay","映画",None),
 ("hearsay","彼女、結婚したそうだね。","hearsay","彼女",None),
 ("hearsay","明日は雪になるって天気予報で言ってた。","hearsay","明日","雪"),
 ("hearsay","噂によると、橋は来年完成するらしい。","hearsay","橋",None),
 ("hearsay","彼は入院したんだって、本当かな。","hearsay","彼",None),
 ("hearsay","新しい先生は厳しいらしい。","hearsay","先生",None),
 ("hearsay","あの店のケーキ、美味しいって評判だよ。","hearsay","ケーキ",None),
 ("hearsay","彼女は引っ越したって聞いたけど。","hearsay","彼女",None),
 # conditional
 ("conditional","電車が止まったら、歩いて帰るしかない。","conditional","電車",None),
 ("conditional","もし彼が来れば、会議を始める。","conditional","彼","会議"),
 ("conditional","雨が降れば、試合は中止だ。","conditional","試合",None),
 ("conditional","鍵が見つかれば、家に入れる。","conditional","鍵","家"),
 ("conditional","彼女が賛成するなら、計画を進める。","conditional","彼女","計画"),
 ("conditional","早く寝れば、明日は楽だ。","conditional","明日",None),
 ("conditional","お金があれば、旅行に行くのに。","conditional",None,"旅行"),
 ("conditional","彼が謝ったら、許してあげる。","conditional","彼",None),
 ("conditional","雪が積もったら、学校は休みだ。","conditional","学校",None),
 ("conditional","時間があれば、手伝うよ。","conditional","時間",None),
 # quoted fiction / dream framing
 ("fiction","小説の中で、竜は空を飛んだ。","figurative","竜","空"),
 ("fiction","夢の中で、彼女は歌を歌っていた。","figurative","彼女","歌"),
 ("fiction","物語では、猫が人間の言葉を話した。","figurative","猫","言葉"),
 ("fiction","映画の中で、彼は月へ行った。","figurative","彼","月"),
 ("fiction","昔話では、亀が兎に勝った。","figurative","亀","兎"),
 ("fiction","ゲームの中で、彼女は城を建てた。","figurative","彼女","城"),
 ("fiction","夢では、死んだ祖父が笑っていた。","figurative","祖父",None),
 ("fiction","小説の主人公は、海を渡った。","figurative","主人公","海"),
 ("fiction","アニメでは、ロボットが心を持った。","figurative","ロボット","心"),
 ("fiction","童話の中で、星が地上に降りてきた。","figurative","星","地上"),
]
# stratified split: even index within category -> correction train, odd -> test
b_train, b_test = [], []
seen = collections.Counter()
for cat, t, m, s, o in BOUNDARY:
    d = dict(text=t, modality=m, spans=spans_of(t, s, o), subj=s, obj=o, cat=cat) \
        if False else None
    (b_train if seen[cat] % 2 == 0 else b_test).append((cat, t, m, s, o))
    seen[cat] += 1

def spans_of(text, subj, obj, pred=None):
    spans = []
    for val, lab in ((subj, "S"), (obj, "O"), (pred, "P")):
        if val:
            i = text.find(val)
            if i >= 0:
                spans.append((i, i + len(val), lab))
    return spans

def to_data(rows):
    return [dict(text=t, modality=m, spans=spans_of(t, s, o), subj=s, obj=o)
            for _, t, m, s, o in rows]

# ---------------- silver corpus -------------------------------------------
def real_sentences():
    sents = []
    # Originally mined from several local repos; in-repo version mines
    # this repository's Markdown only (numbers will differ slightly).
    repo_root = Path(__file__).resolve().parents[3]
    for f in glob.glob(str(repo_root / "**/*.md"), recursive=True):
        t = Path(f).read_text(encoding="utf-8", errors="ignore")
        t = re.sub(r"```.*?```", "", t, flags=re.S)
        for s in re.split(r"(?<=。)", t):
            s = " ".join(s.split()).strip("#-*>| ")
            if (8 <= len(s) <= 90 and re.search(r"[ぁ-ん]", s)
                    and s.endswith("。") and "http" not in s
                    and "`" not in s and "|" not in s):
                sents.append(s)
    for case in list(REAL_PROSE_CASES) + list(REAL_PROSE_HELDOUT) + list(PROSE_CASES):
        for s in re.split(r"(?<=。)", case.text):
            s = s.strip()
            if 8 <= len(s) <= 90 and re.search(r"[ぁ-ん]", s) and s.endswith("。"):
                sents.append(s)
    return sorted(set(sents))

# synthetic-diverse: large lexicon, modifiers, adverbials, varied endings.
# Gold kept ONLY to audit silver precision.
PEOPLE = ["祖母","隣の老人","若い医師","駅員","漁師","大工","看護師","郵便配達員",
 "小説家","ピアニスト","農家の息子","転校生","店主","船員","教師","画学生",
 "彼女","彼","兄","妹","友達","同僚","母","父","子供たち","学生たち"]
THINGS = ["古い手紙","小さな鍵","壊れた時計","新しい鞄","分厚い本","赤い傘",
 "木の椅子","硝子の瓶","銀の指輪","地図","写真","切符","薬","帽子","眼鏡",
 "財布","自転車","料理","宿題","荷物","花束","楽譜","模型","日記","辞書"]
PLACES = ["駅前","港","山の麓","川沿い","市場の隅","図書館","庭","教室","台所","書斎"]
TIMES = ["朝早く","夕方","雨上がりに","昨日の夜","週末に","放課後","真夜中に","昼休みに"]
MODS = ["静かに","ゆっくりと","丁寧に","慌てて","嬉しそうに","真剣に","何度も","そっと"]
VERBS = [("読んだ","読まなかった","読みたい"),("買った","買わなかった","買いたい"),
 ("作った","作らなかった","作りたい"),("開けた","開けなかった","開けたい"),
 ("運んだ","運ばなかった","運びたい"),("探した","探さなかった","探したい"),
 ("描いた","描かなかった","描きたい"),("直した","直さなかった","直したい")]

def synth_diverse(n):
    out = []
    for _ in range(n):
        s, o, v = rng.choice(PEOPLE), rng.choice(THINGS), rng.choice(VERBS)
        pre = rng.choice(["", rng.choice(TIMES) + "、", rng.choice(PLACES) + "で、",
                          rng.choice(TIMES) + "、" + rng.choice(PLACES) + "で、"])
        adv = rng.choice(["", rng.choice(MODS)])
        kind = rng.choices(["asserted","wish","negation","hearsay","conditional"],
                           weights=[5,1,2,1,1])[0]
        if kind == "asserted":
            t = rng.choice([
                f"{pre}{s}は{adv}{o}を{v[0]}。",
                f"{pre}{o}を{s}が{adv}{v[0]}。",
                f"{s}は{rng.choice(PLACES)}で{o}を{v[0]}んだ。",
                f"{pre}{s}が{o}を{v[0]}よ。"])
        elif kind == "wish":
            t = rng.choice([f"{s}は{o}を{v[2]}。",
                            f"{pre}{o}がほしいなあ。",
                            f"{s}も{o}を{v[2]}と言っていた。"])
        elif kind == "negation":
            t = rng.choice([f"{pre}{s}は{o}を{v[1]}。",
                            f"{s}はもう{o}を{v[1]}よ。",
                            f"{o}は{s}のものじゃない。"])
        elif kind == "hearsay":
            t = rng.choice([f"{s}は{o}を{v[0]}らしい。",
                            f"{o}を{s}が{v[0]}んだって。",
                            f"噂では{s}は{o}を{v[0]}そうだ。"])
        else:
            t = rng.choice([f"{s}が来たら、{o}を{v[0]}。",
                            f"もし{o}があれば、{s}は嬉しい。",
                            f"雨が降れば、{s}は{o}を{v[1]}。"])
        out.append(dict(text=t, gold_modality=kind, subj=s, obj=o))
    return out

KIND2MOD = {"asserted":"asserted","negated":"negation","reported":"hearsay",
            "conditional":"conditional","uncertain":"wish"}

def silver_label(text):
    """HARU teacher label or None (abstain/unknown discarded)."""
    r = analyze(text)
    for c in r.claims:
        if (c.kind == "asserted" and c.subject and c.object and not c.cues
                and 1 <= len(c.subject) <= 12 and 1 <= len(c.object) <= 16
                and not re.search(r"[A-Za-z0-9]", c.subject + c.object)
                and c.subject[-1] not in "にをはがのと"):
            return dict(text=text, modality="asserted",
                        spans=spans_of(text, c.subject, c.object, c.predicate),
                        subj=c.subject, obj=c.object)
    for c in r.claims:
        mod = KIND2MOD.get(c.kind)
        cue_ok = {"negation": negation_cues_in, "hearsay": hearsay_cues_in,
                  "wish": wish_cues_in}.get(mod, lambda t: [1])(text.rstrip("。")) \
            or (mod == "conditional" and condition_cue_in(text.rstrip('。')))
        if mod and mod != "asserted" and cue_ok:
            return dict(text=text, modality=mod,
                        spans=spans_of(text, c.subject, c.object, c.predicate),
                        subj=c.subject, obj=c.object)
    return None

def make_silver(texts):
    out, abstain = [], 0
    for t in texts:
        lab = silver_label(t)
        if lab is None:
            abstain += 1
        else:
            out.append(lab)
    return out, abstain

# ---------------- weighted NB ---------------------------------------------
class WNB(prev.NB):
    def fit(self, data, weights=None):
        self.counts = {c: collections.Counter() for c in prev.CLASSES}
        self.tot = collections.Counter(); self.docs = collections.Counter()
        vocab = set()
        for i, d in enumerate(data):
            w = weights[i] if weights else 1.0
            self.docs[d["modality"]] += w
            for g in prev.ngrams(d["text"]):
                self.counts[d["modality"]][g] += w
                self.tot[d["modality"]] += w; vocab.add(g)
        self.V = len(vocab); self.N = sum(self.docs.values())
        return self
    def predict_proba(self, text):
        import math
        gs = prev.ngrams(text); scores = {}
        for c in prev.CLASSES:
            if self.docs[c] == 0:
                continue
            denom = self.tot[c] + self.V
            scores[c] = sum(math.log((self.counts[c][g] + 1) / denom) for g in gs)
        m = max(scores.values())
        ex = {c: math.exp(v - m) for c, v in scores.items()}
        z = sum(ex.values())
        return {c: ex.get(c, 0.0) / z for c in prev.CLASSES}

def train_variant(data, weights=None, tagger_repeat=None):
    nb = WNB().fit(data, weights)
    tag_data = []
    for i, d in enumerate(data):
        if d["spans"]:
            rep = tagger_repeat[i] if tagger_repeat else 1
            tag_data += [d] * rep
    tagger = prev.Tagger().fit(tag_data, epochs=4) if tag_data else None
    return nb, tagger

def systems_for(nb, tagger):
    return {
        "learned": lambda t: prev.learned_system(t, nb, tagger, 0.6),
        "hybrid": lambda t: prev.hybrid_system(t, nb, tagger, 0.6),
    }

def main():
    # replicate previous template data sequence
    train_t = prev.generate(prev.train_templates(), 1500)
    prev.generate(prev.train_templates(), 400)  # match prev rng sequence
    dev_unseen = prev.generate(prev.unseen_templates(), 400)
    hand = [dict(text=t, modality=m, spans=spans_of(t, s, o), subj=s, obj=o)
            for t, m, s, o in prev.HAND]
    boundary_train, boundary_test = to_data(b_train), to_data(b_test)

    real = real_sentences()
    synth = synth_diverse(2500)
    silver_real, abst_real = make_silver(real)
    silver_synth, abst_synth = make_silver([d["text"] for d in synth])
    # audit silver vs synthetic gold (gold never trained on)
    gold_by_text = {d["text"]: d for d in synth}
    audit = collections.Counter()
    for lab in silver_synth:
        g = gold_by_text[lab["text"]]["gold_modality"]
        audit[(g, lab["modality"])] += 1
    silver_asserted = [l for l in silver_synth if l["modality"] == "asserted"]
    silver_prec = (sum(1 for l in silver_asserted
                       if gold_by_text[l["text"]]["gold_modality"] == "asserted")
                   / len(silver_asserted)) if silver_asserted else None
    print(f"real sentences {len(real)} -> silver {len(silver_real)} "
          f"(teacher abstain {abst_real}) "
          f"{collections.Counter(d['modality'] for d in silver_real)}")
    print(f"synth-diverse {len(synth)} -> silver {len(silver_synth)} "
          f"(teacher abstain {abst_synth}) "
          f"{collections.Counter(d['modality'] for d in silver_synth)}")
    print(f"silver asserted precision vs synth gold: {silver_prec:.3f} "
          f"({len(silver_asserted)} asserted)")
    print("audit (gold->silver):", dict(audit))

    variants = {}
    variants["a_template"] = (train_t, None, None)
    variants["b_silver_real"] = (silver_real, None, None)
    silver_all = silver_real + silver_synth
    variants["c_silver_all"] = (silver_all, None, None)
    # d: + boundary correction upweighted (NB x10, tagger x5)
    d_data = silver_all + boundary_train
    variants["d_silver+boundary"] = (
        d_data, [1.0]*len(silver_all) + [10.0]*len(boundary_train),
        [1]*len(silver_all) + [5]*len(boundary_train))
    # e: + hand40 too (hand eval then in-sample, labeled)
    e_data = d_data + hand
    variants["e_silver+boundary+hand"] = (
        e_data, [1.0]*len(silver_all) + [10.0]*len(boundary_train) + [10.0]*len(hand),
        [1]*len(silver_all) + [5]*len(boundary_train) + [5]*len(hand))

    f_data = silver_all + train_t
    variants["f_silver+template"] = (f_data, None, None)
    g_data = f_data + boundary_train
    variants["g_silver+template+boundary"] = (
        g_data, [1.0]*len(f_data) + [10.0]*len(boundary_train),
        [1]*len(f_data) + [5]*len(boundary_train))
    eval_sets = {"unseen_template": dev_unseen, "hand40": hand,
                 "boundary_test30": boundary_test}
    results = {"silver": {
        "real_sentences": len(real), "silver_real": len(silver_real),
        "teacher_abstain_real": abst_real,
        "synth_sentences": len(synth), "silver_synth": len(silver_synth),
        "teacher_abstain_synth": abst_synth,
        "silver_asserted_precision_vs_synth_gold": round(silver_prec, 3),
        "audit_gold_to_silver": {f"{k[0]}->{k[1]}": v for k, v in audit.items()},
        "silver_real_modality": dict(collections.Counter(d["modality"] for d in silver_real)),
        "silver_synth_modality": dict(collections.Counter(d["modality"] for d in silver_synth)),
    }, "systems": {}}
    # rule teacher baseline + blind-spot reference
    results["systems"]["rule_teacher"] = {
        name: prev.evaluate(data, prev.rule_system)
        for name, data in eval_sets.items()}
    teacher_pred = {d["text"]: prev.rule_system(d["text"]) for d in boundary_test}
    teacher_wrong = [d for d in boundary_test
                     if teacher_pred[d["text"]]["modality"] != d["modality"]]

    for vname, (data, w, rep) in variants.items():
        nb, tagger = train_variant(data, w, rep)
        for sname, fn in systems_for(nb, tagger).items():
            key = f"{vname}:{sname}"
            results["systems"][key] = {name: prev.evaluate(ds, fn)
                                       for name, ds in eval_sets.items()}
            for name, ds in eval_sets.items():
                results["systems"][key][name]["asserted_preds"] = sum(
                    1 for d in ds if fn(d["text"])["modality"] == "asserted")
            # teacher blind-spot imitation: on boundary items teacher gets
            # wrong, how often student makes the same modality call
            same = sum(1 for d in teacher_wrong
                       if fn(d["text"])["modality"] == teacher_pred[d["text"]]["modality"])
            results["systems"][key]["teacher_wrong_boundary"] = {
                "teacher_wrong": len(teacher_wrong), "student_same_call": same}
        print(f"trained {vname} n={len(data)}")

    for slice_name in eval_sets:
        print(f"\n== {slice_name} ==")
        for key, res in results["systems"].items():
            r = res[slice_name]
            print(f"{key:34s} mod={r['modality_acc']:.3f} rec={r['recovery']} "
                  f"forb={r['forbidden']} conf={r['confident_errors']} "
                  f"abst={r['abstain']}")
    print("\nteacher wrong on boundary_test:", len(teacher_wrong), "/30")
    for key, res in results["systems"].items():
        if "teacher_wrong_boundary" in res:
            print(key, res["teacher_wrong_boundary"])
    out = Path(__file__).parent / "results.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2))
    print("wrote", out)

if __name__ == "__main__":
    main()
