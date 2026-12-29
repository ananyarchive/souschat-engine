# SousChat ranking engine

A personalised feed that re-ranks as you like and dislike things. It combines a graph neural network (LightGCN), a learned PyTorch ranker, and MMR for variety, behind a FastAPI service.

![Feed](results/feed.png)

## Does it work?

Tested on MovieLens-1M, used as a stand-in because it has real, timestamped likes and dislikes. Each user's history is split by time. Every unseen item in the 3,883-item catalogue is ranked, with no sampled negatives.

| Method | NDCG@10 | Recall@10 | Catalogue shown |
|---|---|---|---|
| Hand-made formula (similarity + freshness − dislikes, tuned) | 0.0084 | 0.0110 | 60% |
| Newest first | 0.0414 | 0.0373 | 1% |
| Most popular | 0.0562 | 0.0489 | 4% |
| Matrix factorisation (no graph) | 0.0678 | 0.0659 | 31% |
| LightGCN (graph) | 0.0745 | 0.0704 | 21% |
| **Learned ranker** | 0.0739 | 0.0717 | 21% |

5,741 test users. The last three rows average 3 seeds.

- **The learned ranker beats "most popular" by 31%** (+0.0177 NDCG@10, 95% CI 0.0142 to 0.0211, Holm-corrected p < 0.001).
- **The graph helps:** LightGCN beats the same model without the graph by 0.0066 (CI 0.0051 to 0.0081).
- **The learned ranker and LightGCN are tied** (p = 0.63). The app uses the ranker because it can score a brand-new user straight away.
- **The hand-made formula fails here.** Its content signal is only a film's title and genres. With full article text it could do much better, so this is not a verdict on the original SousChat.
- **Variety is cheap:** MMR at 0.7 raises list diversity from 0.72 to 0.81 while NDCG@10 goes from 0.0717 to 0.0705 (1,000 users).
- **Weak spot:** with exactly 1 like, the ranker does worse (0.041) than with none (0.058). It passes the no-likes level at 5 likes (0.060).

Removing graph affinity or popularity hurts most (validation NDCG@10 falls from 0.081 to 0.064, 1 seed). Removing dislike similarity helped slightly, so that feature may not be earning its place.

## How it works
1. **LightGCN** learns item embeddings from the graph of who liked what.
2. **Seven features** are built from a user's likes and dislikes. The same code runs in training and in the API.
3. **The ranker** is a small neural network trained with sampled softmax on likes the graph model never saw.
4. **MMR** re-ranks the top 100 for variety.

## Limitations
- Films are not learning articles. Results need checking on real SousChat feedback.
- History is split per user, so popularity can include ratings other people made later.
- "Why" labels show the most unusual feature. They are hints, not explanations.
- There is no login. `user_id` is trusted, so put this behind real authentication before going public.

## Run it
```bash
pip install -r requirements.txt
uvicorn souschat.api:app --port 8000     # open http://localhost:8000
python -m pytest tests
```
There is also a `Dockerfile`: `docker build -t souschat . && docker run -p 8000:8000 souschat`

To retrain, download MovieLens-1M from https://grouplens.org/datasets/movielens/1m/, put the `.dat` files in `data/ml-1m/`, and run `python -m souschat.experiment`. `artifacts/` and `data/` are git-ignored because the MovieLens licence restricts redistribution, so a fresh clone must retrain before the app will start.

| Endpoint | Purpose |
|---|---|
| `GET /feed?user_id=&k=&variety=` | Ranked items, each with a reason |
| `POST /feedback` | `{user_id, item_id, action: like, dislike or skip}` |
| `GET /health` | Status |

## References
He et al., *LightGCN*, 2020. Carbonell and Goldstein, *Maximal Marginal Relevance*, 1998. Harper and Konstan, *The MovieLens Datasets*, 2015.

Built with AI coding assistance (Claude).
