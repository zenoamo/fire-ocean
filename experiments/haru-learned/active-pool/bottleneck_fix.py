"""Bottleneck fixes: boundary upweight sweep (CV-selected) + livedoor
conditional-cue false positives as hard negatives.

Local only. Sealed held-out NOT read/run. Human confirmation simulated
(boundary train) / single-judge manual audit (livedoor sample), labeled.
Selection uses boundary-train CV + unseen/hand dev only; boundary-test30
evaluated once per final config.
"""
from __future__ import annotations
import collections, json, random, re, sys, tarfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "silver-hardneg"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "learned-candidates"))
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import active_pool as ap       # noqa: E402
import pipeline as pl          # noqa: E402
import experiment as prev      # noqa: E402
from fire_ocean.haru_language import condition_cue_in  # noqa: E402

HERE = Path(__file__).parent
Chunk = ap.ChunkTagger

def load_all():
    train_t = prev.generate(prev.train_templates(), 1500)
    prev.generate(prev.train_templates(), 400)
    dev_unseen = prev.generate(prev.unseen_templates(), 400)
    hand = [dict(text=t, modality=m, spans=pl.spans_of(t, s, o), subj=s, obj=o)
            for t, m, s, o in prev.HAND]
    b_train_rows, b_test_rows = pl.b_train, pl.b_test
    boundary_train, boundary_test = pl.to_data(b_train_rows), pl.to_data(b_test_rows)
    real_prev = pl.real_sentences()
    synth = pl.synth_diverse(2500)
    silver_prev, _ = pl.make_silver(real_prev + [d["text"] for d in synth])
    pool_pairs, _ = ap.livedoor_sentences(12000)
    pool = [s for _, s in pool_pairs]
    silver_pool, _ = pl.make_silver(pool)
    return dict(train_t=train_t, unseen=dev_unseen, hand=hand,
                b_train_rows=b_train_rows, boundary_train=boundary_train,
                boundary_test=boundary_test, silver_prev=silver_prev,
                pool=pool, silver_pool=silver_pool)

def train(d, boundary_w=10.0, prev_w=1.0, pool_w=1.0, extra=None, extra_w=10.0,
          boundary_rows=None):
    bt = boundary_rows if boundary_rows is not None else d["boundary_train"]
    data = d["silver_prev"] + d["silver_pool"] + d["train_t"] + bt
    w = ([prev_w]*len(d["silver_prev"]) + [pool_w]*len(d["silver_pool"])
         + [1.0]*len(d["train_t"]) + [boundary_w]*len(bt))
    if extra:
        data = data + extra
        w = w + [extra_w]*len(extra)
    return pl.WNB().fit(data, w)

def ev(nb, ds, thr=0.6):
    return prev.evaluate(ds, lambda t: prev.hybrid_system(t, nb, Chunk(), thr))

def brief(r):
    return f"rec={r['recovery']} forb={r['forbidden']} mod={r['modality_acc']}"

def main():
    d = load_all()
    print("silver_prev", len(d["silver_prev"]),
          collections.Counter(x["modality"] for x in d["silver_prev"]))
    print("silver_pool", len(d["silver_pool"]),
          collections.Counter(x["modality"] for x in d["silver_pool"]))

    # ---- baseline reproduction (both silvers, boundary w=10) ----
    nb = train(d)
    for name in ("unseen", "hand", "boundary_test"):
        print("baseline both", name, brief(ev(nb, d[name])))
    # pool-only config for reference (54/8/1 conflation check)
    nb_pool = pl.WNB().fit(
        d["silver_pool"] + d["train_t"] + d["boundary_train"],
        [1.0]*(len(d["silver_pool"])+len(d["train_t"]))
        + [10.0]*len(d["boundary_train"]))
    for name in ("unseen", "hand", "boundary_test"):
        print("baseline pool-only", name, brief(ev(nb_pool, d[name])))

    # ---- CV sweep on boundary-train (stratified folds by category) ----
    cats = collections.defaultdict(list)
    for row in d["b_train_rows"]:
        cats[row[0]].append(row)
    folds = []
    for k in range(5):
        held = [cats[c][k] for c in cats]
        rest = [r for c in cats for i, r in enumerate(cats[c]) if i != k]
        folds.append((pl.to_data(rest), pl.to_data(held)))

    sweep = []
    for prev_w in (1.0, 0.5, 0.25):
        for bw in (10, 20, 40, 80, 160, 320):
            cv_forb = cv_mod = 0
            for rest, held in folds:
                nb_cv = train(d, boundary_w=bw, prev_w=prev_w,
                              boundary_rows=rest)
                r = ev(nb_cv, held)
                cv_forb += int(r["forbidden"].split("/")[0])
                cv_mod += r["modality_acc"] * len(held)
            nb_full = train(d, boundary_w=bw, prev_w=prev_w)
            ru, rh = ev(nb_full, d["unseen"]), ev(nb_full, d["hand"])
            row = dict(prev_w=prev_w, boundary_w=bw, cv_forbidden=cv_forb,
                       cv_mod=round(cv_mod/30, 3),
                       unseen_rec=ru["recovery"], unseen_forb=ru["forbidden"],
                       hand_rec=rh["recovery"], hand_forb=rh["forbidden"])
            sweep.append(row)
            print("sweep", row)
    json.dump(sweep, open(HERE/"bottleneck_sweep.json", "w"),
              ensure_ascii=False, indent=1)

if __name__ == "__main__":
    main()
