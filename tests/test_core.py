import numpy as np
from scipy.sparse import csr_matrix

from souschat.data import split_positions
from souschat.graph import norm_adj
from souschat.metrics import holm, ndcg_recall, paired_test, topk
from souschat.ranker import Features, mmr


def test_ndcg_known_value():
    truth = csr_matrix(np.array([[1, 0, 1, 0]], float))
    nd, rc = ndcg_recall(np.array([[0, 1, 2]]), truth, k=3)
    assert np.isclose(nd[0], (1 + 0.5) / (1 + 1 / np.log2(3))) and rc[0] == 1


def test_users_without_likes_are_excluded():
    assert np.isnan(ndcg_recall(np.array([[0, 1]]), csr_matrix((1, 4)), k=2)[0][0])


def test_topk_never_returns_seen_items():
    s, seen = np.random.default_rng(0).random((5, 30)), csr_matrix((np.random.default_rng(1).random((5, 30)) > .5).astype(float))
    top = topk(s, seen, 5)
    assert not any(seen[u, i] for u in range(5) for i in top[u])


def test_split_follows_time_not_file_order():
    pos = split_positions(np.array([0, 0, 1, 0]), np.array([30, 10, 5, 20]))
    assert pos.tolist() == [2 / 3, 0, 0, 1 / 3]


def test_mmr_lambda_one_is_relevance_and_low_lambda_diversifies():
    c = np.array([[1, 0], [1, 0], [0, 1]], float); s = np.array([1.0, .9, .5])
    assert mmr(s, c, 3, 1.0) == [0, 1, 2]
    assert mmr(s, c, 2, 0.3) == [0, 2]


def test_adjacency_is_symmetric_and_normalised():
    a = norm_adj(csr_matrix(np.array([[1, 1], [0, 1]], np.float32))).to_dense().numpy()
    assert np.allclose(a, a.T) and np.isclose(a[0, 2], 1 / np.sqrt(2 * 1))


def test_features_do_not_depend_on_other_users():
    rng = np.random.default_rng(0)
    f = Features(rng.random((6, 4)).astype("f"), [["a"], ["b"]] * 3, np.arange(2000, 2006), np.arange(6), rng.random((6, 4)))
    likes = csr_matrix((rng.random((3, 6)) > .5).astype("f"))
    assert np.allclose(f(likes, likes * 0)[1], f(likes[1:2], likes[1:2] * 0)[0])


def test_significance_helpers():
    x = np.random.default_rng(0).normal(0, 1, 400)
    assert paired_test(x + .5, x)["p"] < .01
    assert paired_test(x, np.random.default_rng(1).permutation(x))["p"] > .01
    assert np.allclose(holm([.01, .04, .03]), [.03, .06, .06])
