import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("SOUSCHAT_DB", str(tmp_path / "t.db"))
    from souschat.api import app
    with TestClient(app) as c:
        yield c


def ids(c, **p):
    return [i["item_id"] for i in c.get("/feed", params={"user_id": "a", **p}).json()["items"]]


def test_new_user_gets_a_full_feed(client):
    got = ids(client, k=10)
    assert len(got) == len(set(got)) == 10


def test_feedback_changes_feed_hides_item_and_is_private(client):
    before = ids(client)
    for i in before[:3]:
        assert client.post("/feedback", json={"user_id": "a", "item_id": i, "action": "like"}).status_code == 201
    assert not set(before[:3]) & set(ids(client, k=50))
    other = client.get("/feed", params={"user_id": "b"}).json()["items"]
    assert [i["item_id"] for i in other] == before


def test_repeat_feedback_is_idempotent(client):
    body = {"user_id": "a", "item_id": 5, "action": "like"}
    client.post("/feedback", json=body); once = ids(client)
    client.post("/feedback", json=body)
    assert ids(client) == once


@pytest.mark.parametrize("body,code", [
    ({"user_id": "a", "item_id": 10**7, "action": "like"}, 404),
    ({"user_id": "a", "item_id": -1, "action": "like"}, 422),
    ({"user_id": "a", "item_id": 1, "action": "love"}, 422),
    ({"user_id": "a'; DROP TABLE feedback;--", "item_id": 1, "action": "like"}, 422)])
def test_bad_feedback_is_rejected(client, body, code):
    assert client.post("/feedback", json=body).status_code == code


def test_bad_query_is_rejected(client):
    assert client.get("/feed", params={"user_id": "a", "k": 1000}).status_code == 422
