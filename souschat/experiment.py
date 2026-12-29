"""Trains every model, evaluates once on the test split, writes results/*.json and artifacts/."""
import json

import numpy as np
import torch

from . import graph
from .data import ROOT, load
from .metrics import coverage, diversity, holm, ndcg_recall, paired_test, topk
from .ranker import FEATURES, Features, heuristic, mmr, predict_all, train_ranker

SEEDS = [0, 1, 2]


def main():
    ds, res = load(), {}
    fit_l, fit_d = ds.like["fit"], ds.dislike["fit"]
    pop = np.asarray(fit_l.sum(0)).ravel()
    base = lambda v: np.broadcast_to(v.astype(np.float64), (ds.n_users, ds.n_items)).copy()
    val_ndcg = lambda s: float(np.nanmean(ndcg_recall(topk(s, ds.seen["valid"], 10), ds.like["valid"])[0]))

    print("graph models")
    trained = {(n, s): graph.train(ds, layers=n, seed=s) for n in (0, 2) for s in SEEDS}
    feats = Features(ds.content, ds.genres, ds.year, pop, trained[(2, 0)][0][1])

    print("tuning the hand-made formula on valid")
    grid = [(f, d) for f in (0, .1, .3, 1) for d in (0, .3, .6)]
    tuned = {g: val_ndcg(predict_all(lambda x: heuristic(x, *g), feats, fit_l, fit_d)) for g in grid}
    best_h = max(tuned, key=tuned.get)
    print("  best (freshness, dislike) weights", best_h, round(tuned[best_h], 4))

    print("learned ranker")
    rankers = [train_ranker(ds, feats, seed=s) for s in SEEDS]

    # name -> list of score matrices, one per seed
    scores = {
        "Newest first": [base(ds.year + pop * 1e-9)],
        "Most popular": [base(pop)],
        "Hand-made formula (tuned)": [predict_all(lambda x: heuristic(x, *best_h), feats, fit_l, fit_d)],
        "Matrix factorisation": [trained[(0, s)][0][0] @ trained[(0, s)][0][1].T for s in SEEDS],
        "LightGCN (graph)": [trained[(2, s)][0][0] @ trained[(2, s)][0][1].T for s in SEEDS],
        "Learned ranker (PyTorch)": [predict_all(m.predict, f, fit_l, fit_d) for m, f, _ in rankers],
    }
    per_user, table = {}, {}
    for name, runs in scores.items():
        tops = [topk(s, ds.seen["test"], 10) for s in runs]
        nd, rc = zip(*[ndcg_recall(t, ds.like["test"]) for t in tops])
        per_user[name] = np.mean(nd, 0)
        table[name] = dict(ndcg10=float(np.nanmean(nd)), ndcg10_seed_sd=float(np.std([np.nanmean(x) for x in nd])),
                           recall10=float(np.nanmean(rc)), coverage=float(np.mean([coverage(t, ds.n_items) for t in tops])),
                           diversity=float(np.mean([diversity(t, ds.content) for t in tops])), seeds=len(runs))
        print(f"{name:28s}", {k: round(v, 4) for k, v in table[name].items()}, flush=True)
    res["test"], res["n_test_users"] = table, int((~np.isnan(per_user["Most popular"])).sum())

    ours = "Learned ranker (PyTorch)"
    pairs = [(ours, n) for n in table if n != ours] + [("LightGCN (graph)", "Matrix factorisation")]
    tests = [paired_test(per_user[a], per_user[b]) for a, b in pairs]
    for (a, b), t, p in zip(pairs, tests, holm([t["p"] for t in tests])):
        t.update(a=a, b=b, p_holm=float(p)); print(t)
    res["comparisons"] = tests

    print("feature ablation (valid split)")
    res["ablation"] = {"all features": rankers[0][2]}
    for j, n in enumerate(FEATURES):
        res["ablation"]["without " + n] = train_ranker(ds, feats, drop=j)[2]

    print("MMR trade-off on 1,000 test users")
    rng = np.random.default_rng(0)
    users = np.sort(rng.choice(np.flatnonzero(~np.isnan(per_user[ours])), 1000, replace=False))
    s = scores[ours][0][users].astype(np.float64)
    seen = ds.seen["test"][users]
    cand = topk(s, seen, 100)
    res["mmr"] = []
    for lam in (1.0, .9, .8, .7, .5, .3):
        t = np.stack([c[mmr(s[r, c], ds.content[c], 10, lam)] for r, c in enumerate(cand)])
        res["mmr"].append(dict(lam=lam, ndcg10=float(np.nanmean(ndcg_recall(t, ds.like["test"][users])[0])),
                               diversity=diversity(t, ds.content), coverage=coverage(t, ds.n_items)))
        print(res["mmr"][-1])

    print("cold start: only the first n likes known")
    res["cold_start"] = []
    empty = fit_d * 0
    for n in (0, 1, 3, 5, 10):
        few = fit_l.tolil(copy=True).tocsr()
        for u in range(ds.n_users):  # keep n random likes per user
            a, b = few.indptr[u], few.indptr[u + 1]
            if b - a > n: few.data[rng.permutation(np.arange(a, b))[n:]] = 0
        few.eliminate_zeros()
        row = dict(likes=n)
        for name, fn in (("ranker", rankers[0][0].predict), ("formula", lambda x: heuristic(x, *best_h))):
            row[name] = float(np.nanmean(ndcg_recall(topk(predict_all(fn, feats, few, empty), ds.seen["test"], 10), ds.like["test"])[0]))
        res["cold_start"].append(row); print(row)

    (ROOT / "results").mkdir(exist_ok=True); (ROOT / "artifacts").mkdir(exist_ok=True)
    json.dump(res, open(ROOT / "results" / "results.json", "w"), indent=1)
    np.savez_compressed(ROOT / "artifacts" / "items.npz", content=ds.content, year=ds.year, popularity=pop,
                        graph=trained[(2, 0)][0][1])
    json.dump(dict(titles=ds.titles, genres=ds.genres), open(ROOT / "artifacts" / "items.json", "w"))
    torch.save(rankers[0][0].state_dict(), ROOT / "artifacts" / "ranker.pt")


if __name__ == "__main__":
    main()
