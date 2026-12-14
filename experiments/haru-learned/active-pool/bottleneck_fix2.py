"""Phase 2: threshold sweep + CV forbidden categories + conditional audit sample."""
from __future__ import annotations
import collections, json, random, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bottleneck_fix import load_all, train, ev, Chunk  # noqa: E402
import pipeline as pl, experiment as prev  # noqa: E402
from fire_ocean.haru_language import condition_cue_in  # noqa: E402

d = load_all()
cats = collections.defaultdict(list)
for row in d["b_train_rows"]:
    cats[row[0]].append(row)
folds = []
for k in range(5):
    held = [cats[c][k] for c in cats]
    rest = [r for c in cats for i, r in enumerate(cats[c]) if i != k]
    folds.append((pl.to_data(rest), held))

# threshold sweep at a few (prev_w, bw) points, CV-selected
for prev_w, bw in [(1.0, 10), (1.0, 80), (0.5, 20), (0.25, 10)]:
    for thr in (0.6, 0.75, 0.9, 0.97, 0.99):
        cv_forb = 0; forb_cats = collections.Counter()
        for rest, held_rows in folds:
            nb = train(d, boundary_w=bw, prev_w=prev_w, boundary_rows=rest)
            for cat, t, m, s, o in held_rows:
                p = prev.hybrid_system(t, nb, Chunk(), thr)
                if p["modality"] == "asserted" and (
                        prev.match(p["subj"], s) or prev.match(p["obj"], o)):
                    cv_forb += 1; forb_cats[cat] += 1
        nb_full = train(d, boundary_w=bw, prev_w=prev_w)
        ru, rh = ev(nb_full, d["unseen"], thr), ev(nb_full, d["hand"], thr)
        print(f"prev_w={prev_w} bw={bw} thr={thr} cv_forb={cv_forb}/30 "
              f"cats={dict(forb_cats)} unseen={ru['recovery']} hand={rh['recovery']}")

# ---- conditional silver audit sample (livedoor pool) ----
cond = [x for x in d["silver_pool"] if x["modality"] == "conditional"]
cue_counts = collections.Counter()
for x in cond:
    c = condition_cue_in(x["text"].rstrip("。"))
    cue_counts[c[0] if c else "none"] += 1
print("conditional silver", len(cond), "cues", dict(cue_counts))
rng = random.Random(3)
sample = rng.sample(cond, 60)
for i, x in enumerate(sample):
    c = condition_cue_in(x["text"].rstrip("。"))
    print(f"AUDIT {i} cue={c[0] if c else 'none'} :: {x['text']}")
json.dump([x["text"] for x in sample],
          open(Path(__file__).parent/"cond_audit_sample.json", "w"),
          ensure_ascii=False)
