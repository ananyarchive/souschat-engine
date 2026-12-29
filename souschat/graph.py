"""LightGCN (He et al., 2020): embeddings smoothed over the user-item like graph, trained with BPR."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.sparse import bmat, diags

from .metrics import ndcg_recall, topk


def norm_adj(likes):
    a = bmat([[None, likes], [likes.T, None]]).tocsr()
    d = np.asarray(a.sum(1)).ravel()
    inv = diags(np.where(d > 0, 1 / np.sqrt(np.maximum(d, 1)), 0))
    a = (inv @ a @ inv).tocsr().astype(np.float32)
    return torch.sparse_csr_tensor(torch.from_numpy(a.indptr).long(), torch.from_numpy(a.indices).long(),
                                   torch.from_numpy(a.data), a.shape)


class LightGCN(nn.Module):
    def __init__(self, likes, dim=64, layers=2):
        super().__init__()
        self.nu, self.layers = likes.shape[0], layers
        self.emb = nn.Parameter(torch.randn(sum(likes.shape), dim) * 0.1)
        self.adj = norm_adj(likes)

    def forward(self):
        x, total = self.emb, self.emb
        for _ in range(self.layers):
            x = self.adj @ x
            total = total + x
        e = total / (self.layers + 1)
        return e[:self.nu], e[self.nu:]


def train(ds, layers=2, epochs=60, bs=4096, lr=5e-3, reg=1e-4, patience=4, seed=0, log=print):
    """layers=0 is plain BPR matrix factorisation, i.e. the 'no graph' ablation."""
    torch.manual_seed(seed)
    rng, likes = np.random.default_rng(seed), ds.like["fit"]
    model = LightGCN(likes, layers=layers)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    u, i = likes.nonzero()
    known = set((u.astype(np.int64) * ds.n_items + i).tolist())
    best, state, bad = -1, None, 0
    for ep in range(epochs):
        order = rng.permutation(len(u))
        neg = rng.integers(0, ds.n_items, len(u))
        for _ in range(3):  # resample negatives that are really likes
            clash = np.fromiter((k in known for k in (u.astype(np.int64) * ds.n_items + neg).tolist()), bool, len(u))
            neg[clash] = rng.integers(0, ds.n_items, clash.sum())
        for b in np.array_split(order, max(1, len(order) // bs)):
            U, I = model()
            uu, ip, ineg = torch.from_numpy(u[b]).long(), torch.from_numpy(i[b]).long(), torch.from_numpy(neg[b])
            loss = F.softplus((U[uu] * (I[ineg] - I[ip])).sum(1)).mean()
            e0 = model.emb
            loss = loss + reg * (e0[uu].pow(2).sum() + e0[model.nu + ip].pow(2).sum()
                                 + e0[model.nu + ineg].pow(2).sum()) / len(b)
            opt.zero_grad(); loss.backward(); opt.step()
        if ep % 3 == 2:
            with torch.no_grad():
                U, I = (t.numpy().copy() for t in model())
            val = np.nanmean(ndcg_recall(topk(U @ I.T, ds.seen["valid"], 10), ds.like["valid"])[0])
            log(f"  layers={layers} epoch {ep+1} loss {loss.item():.4f} valid NDCG@10 {val:.4f}")
            if val > best:
                best, state, bad = val, (U, I), 0
            else:
                bad += 1
                if bad >= patience:
                    break
    return state, best
