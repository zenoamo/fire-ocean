"""Phase 5 (clean, single load): aug + conditional-FP exclusion/downweight.
Selection: boundary-train CV + unseen/hand dev. Boundary-test once at end
for chosen config. Sealed set untouched."""
from __future__ import annotations
import collections, json, random, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bottleneck_fix import load_all, train, ev, Chunk  # noqa: E402
import active_pool as ap, pipeline as pl, experiment as prev  # noqa: E402

d = load_all()
rng = random.Random(5)
PEOPLE = "彼 彼女 少年 少女 老人 先生 母 父 兄 姉 友達 子供 男 女 王子 姫 探偵 画家 歌手 船長".split()
THINGS = "月 星 海 山 川 森 島 城 村 橋 塔 船 列車 時計 鏡 鍵 手紙 歌 夢".split()
FRAMES = ["夢の中で、{p}は{t}へ行った。", "映画の中で、{p}は{t}を見つけた。",
          "小説では、{p}が{t}を守った。", "物語では、{t}が光っていた。",
          "昔話では、{p}は{t}に勝った。", "ゲームの中で、{p}は{t}を手に入れた。",
          "アニメでは、{p}が{t}と戦った。", "童話の中で、{t}が空を飛んだ。",
          "夢では、{p}は{t}になっていた。", "劇の中で、{p}は{t}を失った。"]
METAPHORS = ["{p}の心は{t}だった。", "{p}の言葉は{t}だ。", "この街は{t}だ。",
             "{p}の笑顔は{t}だった。", "不安が{p}を締めつけた。",
             "沈黙が部屋を支配していた。", "{p}の瞳は深い{t}だ。",
             "怒りが{p}を燃やした。", "希望は小さな{t}だ。", "時間は{t}のように流れる。"]
aug = [dict(text=rng.choice(FRAMES).format(p=rng.choice(PEOPLE), t=rng.choice(THINGS)),
            modality="figurative", spans=[], subj=None, obj=None) for _ in range(240)]
aug += [dict(text=rng.choice(METAPHORS).format(p=rng.choice(PEOPLE), t=rng.choice(THINGS)),
             modality="figurative", spans=[], subj=None, obj=None) for _ in range(240)]

FP_PATTERNS = [
    ("lexical", re.compile(r"のみならず|ならびに")),
    ("quotative_to", re.compile(r"と(?:信じ|予想|思|訴え|指摘|見られ|みられ|され|言われ)")),
    ("volitional_to", re.compile(r"うと(?:する|した|狙|奔走)")),
    ("topic", re.compile(r"というと|となると|してみると|見ると|みると")),
    ("temporal", re.compile(r"していると")),
    ("discovery", re.compile(r"(?:開ける|開く|入る|出る|見る|聞く)と、?[^。]{0,30}(?:いた|あった|現れ|見えた)")),
    ("ima_nara", re.compile(r"今なら")),
    ("quoted_cond", re.compile(r"「[^」]{0,60}(?:たら|れば|なら)[^」]{0,30}」")),
]
def fp_cat(text):
    for n, p in FP_PATTERNS:
        if p.search(text):
            return n
    return None

cond_silver = [x for x in d["silver_pool"] if x["modality"] == "conditional"]
fp_texts = {x["text"] for x in cond_silver if fp_cat(x["text"])}
print("cond silver", len(cond_silver), "pattern-FP texts", len(fp_texts),
      collections.Counter(fp_cat(x["text"]) for x in cond_silver if fp_cat(x["text"])))
d_excl = dict(d, silver_pool=[x for x in d["silver_pool"]
                              if x["text"] not in fp_texts])
print("excluded", len(d["silver_pool"]) - len(d_excl["silver_pool"]))

# held-out livedoor slice (non-pool)
all_pairs, _ = ap.livedoor_sentences(40000)
pool_set = set(d["pool"])
held = [s for _, s in all_pairs if s not in pool_set][:6000]
held_cond = [s for s in held
             if (lab := pl.silver_label(s)) and lab["modality"] == "conditional"]
held_fp = [s for s in held_cond if fp_cat(s)]
print("held", len(held), "teacher-cond", len(held_cond), "pattern-FP", len(held_fp))

def cond_rate(nb, texts):
    return round(sum(1 for t in texts
                     if max(nb.predict_proba(t), key=nb.predict_proba(t).get)
                     == "conditional") / len(texts), 3) if texts else None

cats = collections.defaultdict(list)
for row in d["b_train_rows"]:
    cats[row[0]].append(row)
folds = [(pl.to_data([r for c in cats for i, r in enumerate(cats[c]) if i != k]),
          [cats[c][k] for c in cats]) for k in range(5)]

def cv_forbidden(dd, **kw):
    forb = 0
    for rest, held_rows in folds:
        nb = train(dd, boundary_rows=rest, **kw)
        for cat, t, m, s, o in held_rows:
            p = prev.hybrid_system(t, nb, Chunk(), 0.6)
            if p["modality"] == "asserted" and (
                    prev.match(p["subj"], s) or prev.match(p["obj"], o)):
                forb += 1
    return forb

configs = [
    ("baseline", d, dict()),
    ("aug x20", d, dict(extra=aug, extra_w=20.0)),
    ("excl only", d_excl, dict()),
    ("aug x20 + excl", d_excl, dict(extra=aug, extra_w=20.0)),
    ("prev0.5 aug x20 excl", d_excl, dict(prev_w=0.5, extra=aug, extra_w=20.0)),
    ("prev0.25 aug x20 excl", d_excl, dict(prev_w=0.25, extra=aug, extra_w=20.0)),
    ("prev0.5 bw20 aug x20 excl", d_excl,
     dict(prev_w=0.5, boundary_w=20, extra=aug, extra_w=20.0)),
    ("prev0.5 aug x5 excl", d_excl, dict(prev_w=0.5, extra=aug, extra_w=5.0)),
]
results = {}
for name, dd, kw in configs:
    nb = train(dd, **kw)
    ru, rh = ev(nb, d["unseen"]), ev(nb, d["hand"])
    row = dict(cv_forbidden=cv_forbidden(dd, **kw), unseen=ru["recovery"],
               unseen_forb=ru["forbidden"], hand=rh["recovery"],
               hand_forb=rh["forbidden"],
               cond_pred_patternFP=cond_rate(nb, held_fp),
               cond_pred_teacher_cond=cond_rate(nb, held_cond))
    results[name] = row
    print(name, row)

def score(r):
    return int(r["unseen"].split("/")[0]) + 4 * int(r["hand"].split("/")[0])
best = max((n for n, r in results.items() if r["cv_forbidden"] == 0),
           key=lambda n: score(results[n]))
print("CHOSEN", best, results[best])
dd, kw = [(dd, kw) for n, dd, kw in configs if n == best][0]
nb = train(dd, **kw)
print("CHOSEN boundary_test", ev(nb, d["boundary_test"]))
json.dump(results, open(Path(__file__).parent / "bottleneck_results5.json", "w"),
          ensure_ascii=False, indent=1)
