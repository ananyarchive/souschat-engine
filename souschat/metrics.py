import numpy as np


def topk(scores, seen, k):
    """Best k unseen items per user, from the whole catalogue (no sampled negatives)."""
    s = scores.copy()
    s[seen.nonzero()] = -np.inf
    part = np.argpartition(-s, k, 1)[:, :k]
    return np.take_along_axis(part, np.argsort(-np.take_along_axis(s, part, 1), 1, kind="stable"), 1)


def ndcg_recall(top, truth, k=10):
    """Per-user NDCG@k and Recall@k. Users with no likes in the split come back as NaN."""
    n = np.asarray(truth.sum(1)).ravel().astype(int)
    hit = np.stack([np.asarray(truth[np.arange(len(top)), top[:, j]]).ravel() for j in range(k)], 1)
    disc = 1 / np.log2(np.arange(2, k + 2))
    ideal = np.cumsum(disc)[np.clip(n, 1, k) - 1]
    nan = np.where(n > 0, 1.0, np.nan)
    return (hit * disc).sum(1) / ideal * nan, hit.sum(1) / np.maximum(n, 1) * nan


def coverage(top, n_items):
    return len(np.unique(top)) / n_items


def diversity(top, content):
    """Mean pairwise (1 - cosine) inside each list."""
    e = content[top]
    sim, k = e @ e.transpose(0, 2, 1), top.shape[1]
    return float((1 - (sim.sum((1, 2)) - np.trace(sim, axis1=1, axis2=2)) / (k * (k - 1))).mean())


def paired_test(a, b, n=10000, seed=0):
    """Mean of a-b over users, 95% bootstrap CI, and a two-sided sign-flip permutation p-value."""
    d = (a - b)[~np.isnan(a - b)]
    rng, boot, null = np.random.default_rng(seed), [], []
    for _ in range(n // 500):
        boot.append(d[rng.integers(0, len(d), (500, len(d)))].mean(1))
        null.append((d * rng.choice([-1.0, 1.0], (500, len(d)))).mean(1))
    boot, null = np.concatenate(boot), np.concatenate(null)
    p = (1 + (np.abs(null) >= abs(d.mean())).sum()) / (n + 1)
    return dict(diff=float(d.mean()), lo=float(np.quantile(boot, .025)), hi=float(np.quantile(boot, .975)), p=float(p))


def holm(ps):
    """Holm correction for several comparisons."""
    order, out, run = np.argsort(ps), np.empty(len(ps)), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, ps[i] * (len(ps) - rank)))
        out[i] = run
    return out
