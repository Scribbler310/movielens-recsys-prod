"""Phase 5 serving: recommender logic and API on a synthetic bundle (no MovieLens data, no Redis, no LLM)."""

import json

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.serving.app import Store, create_app
from src.serving.bundle import synthetic
from src.serving.recommender import Recommender


@pytest.fixture(scope="module")
def rec(tmp_path_factory):
    return Recommender.load(synthetic(tmp_path_factory.mktemp("bundle")))


class FakeRedis:
    def __init__(self, hist=None, trend=None, fail=False):
        self.hist, self.trend, self.fail = hist or {}, trend or [], fail

    def _check(self):
        if self.fail:
            raise ConnectionError("redis down")

    def zrevrange(self, key, start, end):
        self._check()
        if key == "trend:windows":
            return [b"1700000000"] if self.trend else []
        if key.startswith("trend:"):
            return [str(m).encode() for m in self.trend]
        return [str(m).encode() for m in self.hist.get(key, [])][start : end + 1]

    def ping(self):
        self._check()
        return True


def test_foldin_matches_the_implicit_als_user_update(rec):
    hist = [3, 10, 42]
    Y = rec.Y.astype(np.float64)
    Yh = Y[hist]
    A = Y.T @ Y + rec.alpha * Yh.T @ Yh + rec.reg * len(hist) * np.eye(rec.rank)
    x = np.linalg.solve(A, (1 + rec.alpha) * Yh.sum(0))
    assert np.allclose(rec.foldin(hist), x)


def test_history_and_unscorable_items_are_never_returned(rec):
    history = [int(rec.movie_id[i]) for i in range(20)]
    res = rec.recommend(history, k=10)
    got = {r.movie_id for r in res.items}
    assert res.strategy == "als" and len(res.items) == 10
    assert not got & set(history)
    assert all(rec.idx[m] < 250 for m in got)  # items 250+ have no ALS factors
    assert [r.score for r in res.items] == sorted([r.score for r in res.items], reverse=True)


def test_trending_slot_takes_the_last_position_with_a_cold_item(rec):
    history = [int(rec.movie_id[1])]
    warm, cold = int(rec.movie_id[5]), int(rec.movie_id[260])
    res = rec.recommend(history, k=10, trending=[warm, cold])
    assert res.strategy == "als+trending"
    assert res.items[-1].movie_id == cold and res.items[-1].source == "trending"
    assert [r.source for r in res.items[:-1]] == ["als"] * 9


def test_no_history_falls_back_to_recent_then_all_time_popularity(rec):
    trend = [int(rec.movie_id[i]) for i in (7, 8, 9)]
    res = rec.recommend([], k=5, trending=trend)
    assert res.strategy == "popular" and [r.movie_id for r in res.items][:3] == trend and len(res.items) == 5
    res = rec.recommend([999_999], k=5)  # unknown movieId only
    assert res.strategy == "popular" and res.history_unknown == 1
    assert [rec.idx[r.movie_id] for r in res.items] == rec.popular[:5]


def client(rec, store=None, transport=None):
    return TestClient(create_app(recommender=rec, store=store or Store(None), rerank_transport=transport))


def test_api_reads_history_and_trending_from_redis(rec):
    hist = [int(rec.movie_id[i]) for i in (1, 2, 3)]
    fake = FakeRedis({"u:7:pos": hist}, trend=[int(rec.movie_id[270])])
    with client(rec, Store(None, client=fake)) as c:
        body = c.get("/recommend/7?k=10").json()
        assert body["history_used"] == 3 and body["strategy"] == "als+trending" and not body["degraded"]
        assert body["items"][-1]["movie_id"] == int(rec.movie_id[270])
        assert c.get("/health").json()["redis"] == "ok"
        assert "recsys_requests_total" in c.get("/metrics").text


def test_redis_outage_degrades_instead_of_failing(rec):
    with client(rec, Store(None, client=FakeRedis(fail=True))) as c:
        r = c.get("/recommend/7")
        assert r.status_code == 200 and r.json()["degraded"] and r.json()["strategy"] == "popular"
        assert c.get("/health").json()["redis"] == "down"


def test_post_validates_k(rec):
    with client(rec) as c:
        assert c.post("/recommend", json={"history": [1001], "k": 0}).status_code == 422
        assert len(c.post("/recommend", json={"history": [1001], "k": 3}).json()["items"]) == 3


def llm_answer(order):
    content = json.dumps([{"movie_id": m, "rank": i + 1, "short_reason": "x"} for i, m in enumerate(order)])
    return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})


def test_reranker_off_by_default_and_reorders_when_on(rec, monkeypatch):
    monkeypatch.setenv("RERANKER_URL", "http://llm")
    seen = {}

    def handler(request):
        cands = json.loads(request.content)["response_format"]["json_schema"]["schema"]["items"]["properties"]
        seen["cands"] = cands["movie_id"]["enum"]
        return llm_answer(list(reversed(seen["cands"])))

    with client(rec, transport=httpx.MockTransport(handler)) as c:
        off = c.post("/recommend", json={"history": [1001, 1002], "k": 10}).json()
        assert off["strategy"] == "als" and "cands" not in seen
        on = c.post("/recommend", json={"history": [1001, 1002], "k": 10, "use_reranker": True}).json()
        assert on["strategy"] == "als+reranker"
        assert [i["movie_id"] for i in on["items"]] == list(reversed(seen["cands"]))[:10]


@pytest.mark.parametrize(
    "handler, why",
    [
        (lambda r: (_ for _ in ()).throw(httpx.ReadTimeout("slow", request=r)), "fallback_timeout"),
        (lambda r: httpx.Response(500, text="boom"), "fallback_error"),
        (lambda r: llm_answer([1, 2, 3]), "fallback_unknown_id"),
    ],
)
def test_reranker_failures_keep_als_order(rec, monkeypatch, handler, why):
    monkeypatch.setenv("RERANKER_URL", "http://llm")
    with client(rec, transport=httpx.MockTransport(handler)) as c:
        als = c.post("/recommend", json={"history": [1001, 1002], "k": 10}).json()
        body = c.post("/recommend", json={"history": [1001, 1002], "k": 10, "use_reranker": True}).json()
        assert body["strategy"] == "als" and any(why in n for n in body["notes"])
        assert [i["movie_id"] for i in body["items"]] == [i["movie_id"] for i in als["items"]]
