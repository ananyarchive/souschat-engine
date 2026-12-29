"""Feed API. Interests update as soon as feedback arrives.

    uvicorn souschat.api:app --port 8000
"""
import json
import os
import sqlite3
import threading
from contextlib import asynccontextmanager
from typing import Literal

import numpy as np
import torch
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from scipy.sparse import csr_matrix

from .data import ROOT
from .ranker import FEATURES, Features, Ranker, mmr

USER = Field(min_length=1, max_length=64, pattern=r"^[\w.@-]+$")
REASONS = {"like_similarity": "similar to things you liked", "graph_affinity": "liked by people with your taste",
           "genre_match": "matches your favourite topics", "popularity": "popular right now", "freshness": "new"}


class Feedback(BaseModel):
    user_id: str = USER
    item_id: int = Field(ge=0)
    action: Literal["like", "dislike", "skip"]


class Engine:
    def __init__(self, db):
        a = np.load(ROOT / "artifacts" / "items.npz")
        meta = json.load(open(ROOT / "artifacts" / "items.json"))
        self.titles, self.genres, self.content = meta["titles"], meta["genres"], a["content"]
        self.feats = Features(self.content, self.genres, a["year"], a["popularity"], a["graph"])
        self.model = Ranker()
        self.model.load_state_dict(torch.load(ROOT / "artifacts" / "ranker.pt")); self.model.eval()
        self.lock = threading.Lock()
        self.db = sqlite3.connect(db, check_same_thread=False)
        # One row per user and item: sending feedback again replaces it, so retries are safe.
        self.db.execute("CREATE TABLE IF NOT EXISTS feedback(user_id TEXT, item_id INT, action TEXT, "
                        "ts DATETIME DEFAULT CURRENT_TIMESTAMP, PRIMARY KEY(user_id, item_id))")

    def record(self, f: Feedback):
        if f.item_id >= len(self.titles):
            raise HTTPException(404, "unknown item_id")
        with self.lock, self.db:
            self.db.execute("INSERT OR REPLACE INTO feedback(user_id, item_id, action) VALUES (?,?,?)",
                            (f.user_id, f.item_id, f.action))

    def feed(self, user, k, variety):
        with self.lock:
            rows = self.db.execute("SELECT item_id, action FROM feedback WHERE user_id=?", (user,)).fetchall()

        def vec(action):
            idx = [i for i, a in rows if a == action]
            return csr_matrix((np.ones(len(idx), np.float32), ([0] * len(idx), idx)), (1, len(self.titles)))
        x = self.feats(vec("like"), vec("dislike"))
        s = self.model.predict(x)[0].astype(np.float64)
        s[[i for i, _ in rows]] = -np.inf
        cand = np.argsort(-s)[:100]
        cand = cand[np.isfinite(s[cand])]
        picks = [int(cand[j]) for j in mmr(s[cand], self.content[cand], k, 1 - variety)]
        z = (x[0] - x[0].mean(0)) / (x[0].std(0) + 1e-6)
        out = []
        for i in picks:  # the most unusual feature: a readable hint, not a causal attribution
            why = max(REASONS, key=lambda f: z[i, FEATURES.index(f)])
            out.append(dict(item_id=i, title=self.titles[i], topics=self.genres[i], score=float(s[i]), why=REASONS[why]))
        return out


@asynccontextmanager
async def lifespan(app):
    app.state.engine = Engine(os.environ.get("SOUSCHAT_DB", str(ROOT / "souschat.db")))
    yield
    app.state.engine.db.close()


app = FastAPI(title="SousChat ranking engine", lifespan=lifespan)


@app.get("/", include_in_schema=False)
def page():
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/health")
def health():
    return {"ok": True, "items": len(app.state.engine.titles)}


@app.get("/feed")
def feed(user_id: str = Query(min_length=1, max_length=64, pattern=r"^[\w.@-]+$"),
         k: int = Query(10, ge=1, le=50), variety: float = Query(0.2, ge=0, le=1)):
    return {"user_id": user_id, "items": app.state.engine.feed(user_id, k, variety)}


@app.post("/feedback", status_code=201)
def feedback(f: Feedback):
    app.state.engine.record(f)
    return {"saved": True}
