"""Phase 3: fiction/metaphor augmentation (simulated correction stream)
+ livedoor conditional FP hard negatives (pattern-relabeled, audited).
Selection on boundary-train CV + unseen/hand dev; boundary-test once at end.
"""
from __future__ import annotations
import collections, json, random, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bottleneck_fix import load_all, train, ev, Chunk  # noqa: E402
import pipeline as pl, experiment as prev  # noqa: E402
from fire_ocean.haru_language import (wish_cues_in, negation_cues_in,
    hearsay_cues_in, modality_cues_in, condition_cue_in)  # noqa: E402

d = load_all()
rng = random.Random(5)

# --- simulated correction augmentation: fiction frames + metaphor copula ---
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
aug = []
for i in range(240):
    t = rng.choice(FRAMES).format(p=rng.choice(PEOPLE), t=rng.choice(THINGS))
    aug.append(dict(text=t, modality="figurative", spans=[], subj=None, obj=None))
for i in range(240):
    t = rng.choice(METAPHORS).format(p=rng.choice(PEOPLE), t=rng.choice(THINGS))
    aug.append(dict(text=t, modality="figurative", spans=[], subj=None, obj=None))

# --- conditional FP patterns in livedoor conditional silver ---
FP_PATTERNS = [
    ("lexical_nominarazu", re.compile(r"のみならず|ならびに")),
    ("quotative_to", re.compile(r"と(?:信じ|予想|思|訴え|指摘|見られ|みられ|され|言われ)")),
    ("volitional_to", re.compile(r"うと(?:する|した|狙|奔走)")),
    ("topic_toiuto", re.compile(r"というと|となると|してみると|見ると|みると")),
    ("temporal_shiteiru_to", re.compile(r"していると|していると、|しているとき")),
    ("discovery_to_past", re.compile(r"(?:開ける|開く|入る|出る|見る|聞く)と、?[^。]{0,30}(?:いた|あった|現れ|見えた)")),
    ("ima_nara", re.compile(r"今なら")),
    ("quoted_conditional", re.compile(r"「[^」]{0,60}(?:たら|れば|なら)[^」]{0,30}」")),
]
def fp_category(text):
    for name, pat in FP_PATTERNS:
        if pat.search(text):
            return name
    return None

def relabel(text):
    """Label source: pattern rule + other-cue check (single-judge audited)."""
    if hearsay_cues_in(text) or re.search(r"と(?:信じ|予想|訴え|指摘)", text):
        return "hearsay"
    if negation_cues_in(text):
        return "negation"
    if wish_cues_in(text):
        return "wish"
    return "asserted"

cond_silver = [x for x in d["silver_pool"] if x["modality"] == "conditional"]
fp_rows, fp_cats = [], collections.Counter()
for x in cond_silver:
    c = fp_category(x["text"])
    if c:
        fp_cats[c] += 1
        fp_rows.append(dict(text=x["text"], modality=relabel(x["text"]),
                            spans=[], subj=None, obj=None))
print("conditional silver", len(cond_silver), "pattern-FP", len(fp_rows),
      dict(fp_cats), collections.Counter(r["modality"] for r in fp_rows))

# held-out livedoor slice: sentences not in pool, pattern-FP subset
import active_pool as ap
all_pairs, _ = ap.livedoor_sentences(40000)
pool_set = set(d["pool"])
held = [s for _, s in all_pairs if s not in pool_set][:6000]
held_cond = []
for s in held:
    lab = pl.silver_label(s)
    if lab and lab["modality"] == "conditional":
        held_cond.append(s)
held_fp = [s for s in held_cond if fp_category(s)]
print("heldout livedoor", len(held), "teacher-conditional", len(held_cond),
      "pattern-FP", len(held_fp))

def cond_pred_rate(nb, texts):
    if not texts:
        return None
    return round(sum(1 for t in texts
                     if max(nb.predict_proba(t), key=nb.predict_proba(t).get)
                     == "conditional") / len(texts), 3)

# CV setup
cats = collections.defaultdict(list)
for row in d["b_train_rows"]:
    cats[row[0]].append(row)
folds = []
for k in range(5):
    held_rows = [cats[c][k] for c in cats]
    rest = [r for c in cats for i, r in enumerate(cats[c]) if i != k]
    folds.append((pl.to_data(rest), held_rows))

def cv_forbidden(**kw):
    forb = 0
    for rest, held_rows in folds:
        nb = train(d, boundary_rows=rest, **kw)
        for cat, t, m, s, o in held_rows:
            p = prev.hybrid_system(t, nb, Chunk(), kw.pop("thr", 0.6) if False else 0.6)
            if p["modality"] == "asserted" and (
                    prev.match(p["subj"], s) or prev.match(p["obj"], o)):
                forb += 1
    return forb

configs = [
    ("baseline", dict()),
    ("aug x5", dict(extra=aug, extra_w=5.0)),
    ("aug x20", dict(extra=aug, extra_w=20.0)),
    ("condFP x5", dict(extra=fp_rows, extra_w=5.0)),
    ("aug x5 + condFP x5", dict(extra=aug+fp_rows, extra_w=5.0)),
    ("aug x20 + condFP x5 (mixed w approx)", dict(extra=aug+fp_rows, extra_w=10.0)),
    ("prev0.5 bw20 aug x5 condFP x5",
     dict(prev_w=0.5, boundary_w=20, extra=aug+fp_rows, extra_w=5.0)),
]
results = {}
for name, kw in configs:
    nb = train(d, **kw)
    ru, rh = ev(nb, d["unseen"]), ev(nb, d["hand"])
    row = dict(cv_forbidden=cv_forbidden(**kw),
               unseen=ru["recovery"], unseen_forb=ru["forbidden"],
               hand=rh["recovery"], hand_forb=rh["forbidden"],
               held_cond_pred_on_patternFP=cond_pred_rate(nb, held_fp),
               held_cond_pred_on_all_teacher_cond=cond_pred_rate(nb, held_cond))
    results[name] = row
    print(name, row)

# final: boundary-test ONCE for selected config (aug x5 + condFP x5)
sel = train(d, extra=aug+fp_rows, extra_w=5.0)
print("SELECTED boundary_test", ev(sel, d["boundary_test"]))
print("SELECTED unseen/hand", ev(sel, d["unseen"]), ev(sel, d["hand"]))
json.dump(results, open(Path(__file__).parent/"bottleneck_results.json", "w"),
          ensure_ascii=False, indent=1)
