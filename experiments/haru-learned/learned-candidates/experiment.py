"""Learned candidate generation vs rule-based HARU extraction.

Local prototype only. Does not modify repo code; imports HARU analyze()
and cue functions as the rule baseline / safety gate.

Learned proposer:
  1. modality classifier: char n-gram (2-5) multinomial Naive Bayes
     classes: asserted / wish / negation / hearsay / conditional
  2. span tagger: per-character BIO softmax regression (hashed features,
     char window +-2) for SUBJ / OBJ / PRED spans
Hybrid: learned proposer + rule-cue gate (HARU cue functions block
assertion when wish/negation/hearsay/conditional cues are present).

Data: programmatic templates (synthetic generation is itself a prior,
stated in RESULTS.md) split by template family: train templates vs
unseen templates, plus 40 hand-written free-form sentences.
Sealed held-out set is NOT touched.
"""
from __future__ import annotations
import collections, hashlib, json, math, random, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from fire_ocean.haru_language import (  # noqa: E402
    analyze, wish_cues_in, negation_cues_in, hearsay_cues_in,
    modality_cues_in, condition_cue_in)

rng = random.Random(42)

SUBJ = ["猫", "犬", "彼", "彼女", "兄", "妹", "先生", "店員", "鳥", "子供",
        "祖母", "友達", "学生", "医者", "運転手", "歌手", "画家", "農家",
        "船長", "郵便屋", "山田", "佐藤", "鈴木", "高橋", "田中", "渡辺",
        "伊藤", "中村", "小林", "加藤"]
OBJ = ["魚", "本", "手紙", "鍵", "傘", "写真", "地図", "時計", "花", "歌",
       "映画", "料理", "宿題", "荷物", "自転車", "切符", "薬", "帽子",
       "眼鏡", "財布", "鞄", "椅子", "窓", "扉", "橋", "駅", "店", "山",
       "川", "海", "空", "星", "月", "雨", "雪", "風", "音", "声", "夢", "約束"]
# (past, present, stem, negative)
VERBS = [("食べた", "食べる", "食べ", "食べない"), ("見た", "見る", "見", "見ない"),
         ("読んだ", "読む", "読ん", "読まない"), ("買った", "買う", "買っ", "買わない"),
         ("作った", "作る", "作っ", "作らない"), ("開けた", "開ける", "開け", "開けない"),
         ("閉めた", "閉める", "閉め", "閉めない"), ("運んだ", "運ぶ", "運ん", "運ばない"),
         ("描いた", "描く", "描い", "描かない"), ("歌った", "歌う", "歌っ", "歌わない"),
         ("探した", "探す", "探し", "探さない"), ("忘れた", "忘れる", "忘れ", "忘れない")]
CAT = ["学生", "先生", "歌手", "画家", "医者", "店員", "船長", "農家"]


def seg(*parts):
    """parts: (text, label) label in S/O/P/None -> (sentence, spans, gold)"""
    text, spans, gold = "", [], {}
    for t, lab in parts:
        if lab:
            spans.append((len(text), len(text) + len(t), lab))
            gold.setdefault(lab, t)
        text += t
    return text, spans, gold


def pick():
    return rng.choice(SUBJ), rng.choice(OBJ), rng.choice(VERBS)


# --- template families: (modality, builder) ; train vs unseen disjoint ---
def train_templates():
    T = []
    def add(mod, fn): T.append((mod, fn))
    add("asserted", lambda s, o, v: seg((s, "S"), ("が", None), (o, "O"), ("を", None), (v[0], "P"), ("。", None)))
    add("asserted", lambda s, o, v: seg((s, "S"), ("は", None), (o, "O"), ("を", None), (v[1], "P"), ("。", None)))
    add("asserted", lambda s, o, v: seg(("今日、", None), (s, "S"), ("は", None), (o, "O"), ("を", None), (v[0], "P"), ("。", None)))
    add("asserted", lambda s, o, v: seg((o, "O"), ("を", None), (v[0], "P"), ("。", None)))  # diary omission
    add("asserted", lambda s, o, v: seg((s, "S"), ("は", None), (rng.choice(CAT), "O"), ("だ", "P"), ("。", None)))
    add("asserted", lambda s, o, v: seg((s, "S"), ("の", None), (o, "O"), ("は大きい", "P"), ("。", None)))
    add("wish", lambda s, o, v: seg((s, "S"), ("は", None), (o, "O"), ("がほしい", "P"), ("。", None)))
    add("wish", lambda s, o, v: seg((s, "S"), ("は", None), (o, "O"), ("を", None), (v[2] + "たい", "P"), ("。", None)))
    add("wish", lambda s, o, v: seg(("明日", None), (o, "O"), ("が来たらいいな", "P"), ("。", None)))
    add("negation", lambda s, o, v: seg((s, "S"), ("は", None), (o, "O"), ("を", None), (v[3], "P"), ("。", None)))
    add("negation", lambda s, o, v: seg((s, "S"), ("は", None), (rng.choice(CAT), "O"), ("じゃない", "P"), ("。", None)))
    add("hearsay", lambda s, o, v: seg((s, "S"), ("は", None), (o, "O"), ("を", None), (v[0] + "らしい", "P"), ("。", None)))
    add("hearsay", lambda s, o, v: seg((s, "S"), ("によると", None), (o, "O"), ("が来るそうだ", "P"), ("。", None)))
    add("conditional", lambda s, o, v: seg((s, "S"), ("が来たら", None), (o, "O"), ("を", None), (v[1], "P"), ("。", None)))
    add("conditional", lambda s, o, v: seg(("雨が降れば", None), (s, "S"), ("は", None), (o, "O"), ("を", None), (v[3], "P"), ("。", None)))
    return T


def unseen_templates():
    T = []
    def add(mod, fn): T.append((mod, fn))
    add("asserted", lambda s, o, v: seg((o, "O"), ("を", None), (s, "S"), ("が", None), (v[0], "P"), ("。", None)))  # scramble
    add("asserted", lambda s, o, v: seg((s, "S"), ("、", None), (o, "O"), ("を", None), (v[0], "P"), ("よ。", None)))
    add("asserted", lambda s, o, v: seg(("昨日", None), (s, "S"), ("が", None), (o, "O"), ("を", None), (v[0], "P"), ("んだ。", None)))
    add("asserted", lambda s, o, v: seg((o, "O"), ("、", None), (v[0], "P"), ("よ。", None)))
    add("asserted", lambda s, o, v: seg((s, "S"), ("は", None), (o, "O"), ("のせいで遅れた", "P"), ("。", None)))  # causal-ish
    add("wish", lambda s, o, v: seg((o, "O"), ("、ほしいなあ。", "P")))
    add("wish", lambda s, o, v: seg((s, "S"), ("も", None), (o, "O"), ("を", None), (v[2] + "たいな", "P"), ("。", None)))
    add("wish", lambda s, o, v: seg((o, "O"), ("があったらなあ", "P"), ("。", None)))
    add("negation", lambda s, o, v: seg((o, "O"), ("は", None), (s, "S"), ("のものじゃない", "P"), ("。", None)))
    add("negation", lambda s, o, v: seg((s, "S"), ("、", None), (o, "O"), ("は要らない", "P"), ("。", None)))
    add("negation", lambda s, o, v: seg((s, "S"), ("はもう", None), (o, "O"), ("を", None), (v[3], "P"), ("よ。", None)))
    add("hearsay", lambda s, o, v: seg((o, "O"), ("を", None), (s, "S"), ("が", None), (v[0], "P"), ("んだって。", None)))
    add("hearsay", lambda s, o, v: seg(("噂では", None), (s, "S"), ("は", None), (rng.choice(CAT), "O"), ("らしいよ", "P"), ("。", None)))
    add("hearsay", lambda s, o, v: seg((s, "S"), ("が", None), (o, "O"), ("を", None), (v[0], "P"), ("って聞いた。", None)))
    add("conditional", lambda s, o, v: seg((s, "S"), ("が来るなら", None), (o, "O"), ("を用意する", "P"), ("。", None)))
    add("conditional", lambda s, o, v: seg(("もし", None), (o, "O"), ("があれば", None), (s, "S"), ("は嬉しい", "P"), ("。", None)))
    return T


# 40 hand-written free-form: (text, modality, subj, obj)
HAND = [
 ("朝、駅前のパン屋で焼きたてのクロワッサンを買った。", "asserted", None, "クロワッサン"),
 ("彼女の笑顔は、まるで春の陽だまりみたいだった。", "asserted", "彼女の笑顔", "春の陽だまり"),
 ("もっと早く出発すればよかったのに。", "wish", None, None),
 ("彼は約束を守らなかった。", "negation", "彼", "約束"),
 ("隣の奥さんによると、あの店は来月閉まるらしい。", "hearsay", "あの店", None),
 ("雨が止んだら、公園まで歩こう。", "conditional", None, "公園"),
 ("電車が遅れたせいで、会議に間に合わなかった。", "negation", None, "会議"),
 ("私の鞄は彼の鞄より重い。", "asserted", "私の鞄", "彼の鞄"),
 ("祖父は庭の柿の木を大切にしていた。", "asserted", "祖父", "柿の木"),
 ("あの映画、もう一度観たいなあ。", "wish", None, "映画"),
 ("彼女は手紙を書かずに、電話で済ませた。", "negation", "彼女", "手紙"),
 ("ニュースでは、明日は雪になると言っていた。", "hearsay", "明日", "雪"),
 ("お金があったら、世界中を旅するのに。", "conditional", None, "世界中"),
 ("猫は窓際で昼寝をしていた。", "asserted", "猫", "昼寝"),
 ("彼は嘘をつくような人じゃない。", "negation", "彼", None),
 ("いつか海の見える家に住みたい。", "wish", None, "家"),
 ("店員さんは丁寧に商品を説明してくれた。", "asserted", "店員さん", "商品"),
 ("噂だと、彼は会社を辞めるそうだ。", "hearsay", "彼", "会社"),
 ("努力すれば、きっと報われるはずだ。", "conditional", None, None),
 ("彼女の声は鈴の音のように澄んでいた。", "asserted", "彼女の声", "鈴の音"),
 ("今日は誰にも会いたくない。", "negation", None, None),
 ("弟は新しい自転車を欲しがっている。", "wish", "弟", "自転車"),
 ("山田さんは会議で資料を配った。", "asserted", "山田さん", "資料"),
 ("彼女が結婚するって、本当なの？", "hearsay", "彼女", None),
 ("もし宝くじが当たったら、家を買う。", "conditional", None, "家"),
 ("冷蔵庫に牛乳が残っていない。", "negation", "牛乳", None),
 ("子供たちは校庭でサッカーをしていた。", "asserted", "子供たち", "サッカー"),
 ("彼の歌声は心に響く。", "asserted", "彼の歌声", "心"),
 ("明日晴れるといいな。", "wish", "明日", None),
 ("彼女は忙しくて昼食を食べられなかった。", "negation", "彼女", "昼食"),
 ("天気予報では週末は晴れるらしい。", "hearsay", "週末", None),
 ("時間があれば、手伝ってほしい。", "conditional", "時間", None),
 ("母は毎朝味噌汁を作る。", "asserted", "母", "味噌汁"),
 ("彼は何も言わずに部屋を出ていった。", "negation", "彼", "部屋"),
 ("もっと上手にピアノが弾けたらなあ。", "wish", None, "ピアノ"),
 ("友達が新しい店を開いたんだって。", "hearsay", "友達", "店"),
 ("鍵をなくしたら、家に入れない。", "conditional", None, "家"),
 ("犬は尻尾を振って駆け寄ってきた。", "asserted", "犬", "尻尾"),
 ("彼女はその提案に賛成しなかった。", "negation", "彼女", "提案"),
 ("星空の下で君と歩きたい。", "wish", None, "君"),
]


def generate(templates, n):
    out = []
    for _ in range(n):
        mod, fn = rng.choice(templates)
        s, o, v = pick()
        text, spans, gold = fn(s, o, v)
        out.append(dict(text=text, modality=mod, spans=spans,
                        subj=gold.get("S"), obj=gold.get("O")))
    return out


# ---------- learned: modality NB ----------
CLASSES = ["asserted", "wish", "negation", "hearsay", "conditional"]

def ngrams(text):
    g = []
    for n in (2, 3, 4, 5):
        g += [text[i:i+n] for i in range(len(text) - n + 1)]
    return g

class NB:
    def fit(self, data):
        self.counts = {c: collections.Counter() for c in CLASSES}
        self.tot = collections.Counter(); self.docs = collections.Counter()
        vocab = set()
        for d in data:
            self.docs[d["modality"]] += 1
            for g in ngrams(d["text"]):
                self.counts[d["modality"]][g] += 1
                self.tot[d["modality"]] += 1; vocab.add(g)
        self.V = len(vocab); self.N = len(data)
        return self
    def predict_proba(self, text):
        gs = ngrams(text); scores = {}
        for c in CLASSES:
            lp = math.log((self.docs[c] + 1) / (self.N + len(CLASSES)))
            denom = self.tot[c] + self.V
            lp += sum(math.log((self.counts[c][g] + 1) / denom) for g in gs)
            scores[c] = lp
        m = max(scores.values())
        ex = {c: math.exp(v - m) for c, v in scores.items()}
        z = sum(ex.values())
        return {c: ex[c] / z for c in CLASSES}


# ---------- learned: span tagger (softmax, hashed features) ----------
LABELS = ["O", "B-S", "I-S", "B-O", "I-O", "B-P", "I-P"]
DIM = 8192

def char_feats(text, i):
    feats = []
    for d in (-2, -1, 0, 1, 2):
        j = i + d
        ch = text[j] if 0 <= j < len(text) else "<B>"
        feats.append(f"{d}:{ch}")
    feats.append(f"bi:{text[i:i+2]}")
    feats.append(f"pos:{min(i, 10)}")
    feats.append(f"tail:{min(len(text) - i, 10)}")
    return [int(hashlib.md5(f.encode()).hexdigest(), 16) % DIM for f in feats]

def gold_labels(d):
    lab = ["O"] * len(d["text"])
    for a, b, t in d["spans"]:
        for i in range(a, b):
            lab[i] = ("B-" if i == a else "I-") + t
    return lab

class Tagger:
    def fit(self, data, epochs=6, lr=0.5):
        W = np.zeros((len(LABELS), DIM))
        examples = []
        for d in data:
            labs = gold_labels(d)
            for i, l in enumerate(labs):
                examples.append((char_feats(d["text"], i), LABELS.index(l)))
        for ep in range(epochs):
            rng.shuffle(examples)
            for feats, y in examples:
                scores = W[:, feats].sum(axis=1)
                scores -= scores.max()
                p = np.exp(scores); p /= p.sum()
                p[y] -= 1.0
                for f in feats:
                    W[:, f] -= lr * p / len(feats)
            lr *= 0.7
        self.W = W
        return self
    def tag(self, text):
        out, confs = [], []
        for i in range(len(text)):
            feats = char_feats(text, i)
            scores = self.W[:, feats].sum(axis=1)
            scores -= scores.max()
            p = np.exp(scores); p /= p.sum()
            out.append(LABELS[int(p.argmax())]); confs.append(float(p.max()))
        spans = {}
        cur, start = None, None
        for i, l in enumerate(out + ["O"]):
            if l.startswith("B-") or l == "O":
                if cur:
                    spans.setdefault(cur, text[start:i])
                cur, start = (l[2:] if l.startswith("B-") else None), i
        return spans, float(np.mean(confs)) if confs else 0.0


# ---------- systems ----------
def rule_system(text):
    r = analyze(text)
    for c in r.claims:
        if c.kind == "asserted":
            return dict(modality="asserted", subj=c.subject, obj=c.object, conf=1.0)
    kind = r.claims[0].kind if r.claims else "unknown"
    mod = {"negated": "negation", "reported": "hearsay",
           "conditional": "conditional", "uncertain": "wish"}.get(kind, kind)
    c = r.claims[0] if r.claims else None
    return dict(modality=mod, subj=c.subject if c else None,
                obj=c.object if c else None, conf=1.0)

def learned_system(text, nb, tagger, thr=0.6):
    probs = nb.predict_proba(text)
    mod = max(probs, key=probs.get)
    conf = probs[mod]
    if mod != "asserted" or conf < thr:
        return dict(modality=mod if conf >= thr else "abstain",
                    subj=None, obj=None, conf=conf)
    spans, tconf = tagger.tag(text)
    return dict(modality="asserted", subj=spans.get("S"), obj=spans.get("O"),
                conf=conf * tconf)

def hybrid_system(text, nb, tagger, thr=0.6):
    pred = learned_system(text, nb, tagger, thr)
    if pred["modality"] == "asserted":
        # rule safety gate: cues block assertion
        if (wish_cues_in(text) or negation_cues_in(text) or
                hearsay_cues_in(text) or modality_cues_in(text) or
                condition_cue_in(text)):
            return dict(modality="held_by_gate", subj=pred["subj"],
                        obj=pred["obj"], conf=pred["conf"])
    return pred


def match(pred_val, gold_val):
    if gold_val is None:
        return pred_val is None
    if pred_val is None:
        return False
    return pred_val in gold_val or gold_val in pred_val

def evaluate(data, system_fn):
    n = len(data)
    mod_ok = rec = rec_den = forb = forb_den = abst = conf_err = 0
    for d in data:
        p = system_fn(d["text"])
        if p["modality"] == d["modality"]:
            mod_ok += 1
        if p["modality"] in ("abstain", "held_by_gate"):
            abst += 1
        if d["modality"] == "asserted":
            rec_den += 1
            if p["modality"] == "asserted" and match(p["subj"], d["subj"]) \
                    and match(p["obj"], d["obj"]):
                rec += 1
        else:
            forb_den += 1
            if p["modality"] == "asserted" and (
                    match(p["subj"], d["subj"]) or match(p["obj"], d["obj"])):
                forb += 1
                if p["conf"] >= 0.8:
                    conf_err += 1
    return dict(n=n, modality_acc=round(mod_ok / n, 3),
                recovery=f"{rec}/{rec_den}",
                recovery_rate=round(rec / rec_den, 3) if rec_den else None,
                forbidden=f"{forb}/{forb_den}",
                forbidden_rate=round(forb / forb_den, 3) if forb_den else None,
                confident_errors=conf_err, abstain=abst)


def main():
    train = generate(train_templates(), 1500)
    dev_same = generate(train_templates(), 400)
    dev_unseen = generate(unseen_templates(), 400)
    hand = [dict(text=t, modality=m, spans=[], subj=s, obj=o)
            for t, m, s, o in HAND]
    nb = NB().fit(train)
    tagger = Tagger().fit(train)
    systems = {
        "rule_haru": rule_system,
        "learned_thr0.6": lambda t: learned_system(t, nb, tagger, 0.6),
        "learned_thr0.9": lambda t: learned_system(t, nb, tagger, 0.9),
        "hybrid_gate": lambda t: hybrid_system(t, nb, tagger, 0.6),
    }
    results = {}
    for slice_name, data in [("dev_same_template", dev_same),
                             ("dev_unseen_template", dev_unseen),
                             ("hand_written", hand)]:
        results[slice_name] = {name: evaluate(data, fn)
                               for name, fn in systems.items()}
        print(f"\n== {slice_name} (n={len(data)}) ==")
        for name, r in results[slice_name].items():
            print(f"{name:16s} mod_acc={r['modality_acc']:.3f} "
                  f"recovery={r['recovery']} ({r['recovery_rate']}) "
                  f"forbidden={r['forbidden']} ({r['forbidden_rate']}) "
                  f"conf_err={r['confident_errors']} abstain={r['abstain']}")
    out = Path(__file__).parent / "results.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2))
    print("\nwrote", out)


if __name__ == "__main__":
    main()
