"""MovieLens-1M as a public stand-in for a feed: real timestamped likes and dislikes.

Rating >= 4 is a like, <= 2 is a dislike, 3 is ignored for training but still counts as seen.
Each user's history is cut in time order:
    first 70%  fit    -> graph model, profiles and popularity
    next 10%   rank   -> labels for the learned ranker (never seen by the graph model)
    next 10%   valid  -> all tuning and early stopping
    last 10%   test   -> reported once
"""
import os
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("ML1M_DIR", ROOT / "data" / "ml-1m"))
CUTS = {"fit": (0, .7), "rank": (.7, .8), "valid": (.8, .9), "test": (.9, 1.0)}


@dataclass
class Dataset:
    n_users: int
    n_items: int
    titles: list
    genres: list
    year: np.ndarray
    content: np.ndarray   # unit-length item embeddings
    like: dict            # split -> csr (users x items)
    dislike: dict
    seen: dict            # split -> everything rated BEFORE the split starts


def split_positions(users, times):
    """Position of each event within its user's history, in [0, 1). Ties keep file order."""
    order = np.lexsort((np.arange(len(users)), times, users))
    pos = np.empty(len(users))
    _, start, count = np.unique(users[order], return_index=True, return_counts=True)
    for s, c in zip(start, count):
        pos[order[s:s + c]] = np.arange(c) / c
    return pos


def embed_text(texts, dim=64):
    x = TfidfVectorizer(min_df=2, sublinear_tf=True, stop_words="english").fit_transform(texts)
    return normalize(TruncatedSVD(min(dim, x.shape[1] - 1), random_state=0).fit_transform(x)).astype(np.float32)


def load() -> Dataset:
    ids, titles, genres = [], [], []
    for line in open(DATA / "movies.dat", encoding="latin-1"):
        i, t, g = line.rstrip("\n").split("::")
        ids.append(int(i)); titles.append(t); genres.append(g.strip().split("|"))
    index = {m: k for k, m in enumerate(ids)}
    year = np.array([int(re.search(r"\((\d{4})\)", t).group(1)) for t in titles])
    raw = np.array([list(map(int, l.split("::"))) for l in open(DATA / "ratings.dat", encoding="latin-1")])
    u, i, r, ts = raw[:, 0] - 1, np.array([index[m] for m in raw[:, 1]]), raw[:, 2], raw[:, 3]
    pos, shape = split_positions(u, ts), (int(u.max()) + 1, len(ids))

    def mat(mask):
        return csr_matrix((np.ones(mask.sum(), np.float32), (u[mask], i[mask])), shape)
    like, dislike, seen = {}, {}, {}
    for name, (a, b) in CUTS.items():
        inside = (pos >= a) & (pos < b)
        like[name], dislike[name], seen[name] = mat(inside & (r >= 4)), mat(inside & (r <= 2)), mat(pos < a)
    text = [re.sub(r"\(\d{4}\)", "", t) + " " + " ".join(g) for t, g in zip(titles, genres)]
    return Dataset(shape[0], shape[1], titles, genres, year, embed_text(text), like, dislike, seen)
