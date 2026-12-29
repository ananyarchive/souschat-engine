"""Scorers: the original hand-tuned SousChat formula, and a learned ranker over features.

Every feature is computed from (liked items, disliked items) alone, so a brand-new user is
scored by the same code offline and in the API. That avoids train/serve skew.
"""
import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .metrics import ndcg_recall, topk

FEATURES = ["like_similarity", "dislike_similarity", "graph_affinity", "genre_match",
            "popularity", "freshness", "history_size"]


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


class Features:
    def __init__(self, content, genres, year, popularity, graph_items, half_life=8.0):
        self.content, self.graph = content, unit(graph_items).astype(np.float32)
        vocab = sorted({g for gs in genres for g in gs})
        g = np.array([[v in gs for v in vocab] for gs in genres], np.float32)
        self.genre = unit(g)
        self.pop = (np.log1p(popularity) / max(np.log1p(popularity).max(), 1e-8)).astype(np.float32)
        self.fresh = (0.5 ** ((year.max() - year) / half_life)).astype(np.float32)

    def __call__(self, likes, dislikes):
        """likes, dislikes: csr (users x items). Returns (users, items, features)."""
        n, sim = likes.shape[0], lambda m, e: unit(np.asarray(m @ e)) @ e.T
        size = np.log1p(np.asarray(likes.sum(1))) / 6
        wide = lambda v: np.broadcast_to(v, (n, len(self.pop)))
        return np.stack([sim(likes, self.content), sim(dislikes, self.content), sim(likes, self.graph),
                         sim(likes, self.genre), wide(self.pop), wide(self.fresh), wide(size)], 2).astype(np.float32)


def heuristic(x, w_fresh=0.3, w_dislike=0.3):
    """The original idea: similarity to the interest vector, minus dislikes, plus freshness."""
    return x[..., 0] - w_dislike * x[..., 1] + w_fresh * x[..., 5]


class Ranker(nn.Module):
    def __init__(self, d=len(FEATURES), hidden=32):
        super().__init__()
        self.register_buffer("mu", torch.zeros(d)); self.register_buffer("sd", torch.ones(d))
        self.net = nn.Sequential(nn.Linear(d, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, x):
        return self.net((x - self.mu) / self.sd).squeeze(-1)

    @torch.no_grad()
    def predict(self, x):
        return self(torch.from_numpy(x)).numpy()


def predict_all(score, feats, likes, dislikes, bs=512):
    return np.concatenate([score(feats(likes[s:s + bs], dislikes[s:s + bs])) for s in range(0, likes.shape[0], bs)])


def train_ranker(ds, feats, epochs=12, n_neg=50, lr=2e-3, seed=0, drop=None, log=print):
    """Sampled softmax: each like in the 'rank' split against 50 unseen items for the same user.
    drop: index of a feature to zero out, for ablations."""
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    fit_l, fit_d, target = ds.like["fit"], ds.dislike["fit"], ds.like["rank"]

    def f(l, d):
        x = feats(l, d)
        if drop is not None: x[..., drop] = 0
        return x
    model = Ranker()
    sample = f(fit_l[:300], fit_d[:300]).reshape(-1, len(FEATURES))
    model.mu.copy_(torch.from_numpy(sample.mean(0))); model.sd.copy_(torch.from_numpy(sample.std(0) + 1e-3))
    opt, best, state = torch.optim.Adam(model.parameters(), lr=lr), -1, None
    users = np.flatnonzero(np.asarray(target.sum(1)).ravel())
    for ep in range(epochs):
        model.train()
        for ub in np.array_split(rng.permutation(users), len(users) // 64):
            x = f(fit_l[ub], fit_d[ub])
            row, pos = target[ub].nonzero()
            blocked = (ds.seen["rank"][ub] + target[ub]).toarray() > 0
            neg = rng.integers(0, ds.n_items, (len(row), n_neg))
            bad = torch.from_numpy(blocked[row[:, None], neg])
            s = model(torch.from_numpy(x[row[:, None], np.concatenate([pos[:, None], neg], 1)]))
            s = torch.cat([s[:, :1], s[:, 1:].masked_fill(bad, -1e9)], 1)
            loss = F.cross_entropy(s, torch.zeros(len(row), dtype=torch.long))
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        val = np.nanmean(ndcg_recall(topk(predict_all(model.predict, f, fit_l, fit_d), ds.seen["valid"], 10), ds.like["valid"])[0])
        if val > best: best, state = val, copy.deepcopy(model.state_dict())
    log(f"  ranker drop={None if drop is None else FEATURES[drop]} seed={seed} best valid NDCG@10 {best:.4f}")
    model.load_state_dict(state)
    return model.eval(), f, best


def mmr(scores, content, k, lam):
    """Maximal Marginal Relevance. lam=1 is pure relevance; lower values force variety."""
    s = (scores - scores.min()) / max(np.ptp(scores), 1e-8)
    chosen, closest = [], np.full(len(s), -np.inf)
    for _ in range(min(k, len(s))):
        value = lam * s - (1 - lam) * np.where(np.isinf(closest), 0, closest)
        value[chosen] = -np.inf
        j = int(value.argmax())
        chosen.append(j)
        closest = np.maximum(closest, content @ content[j])
    return chosen
