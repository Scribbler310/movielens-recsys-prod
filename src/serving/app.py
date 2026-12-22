"""Recommendation API (DECISIONS D5.1).

    MODEL_DIR=data/serving/current REDIS_URL=redis://127.0.0.1:6379/0 uvicorn src.serving.app:app --port 8000

GET  /recommend/{user_id}?k=10&use_reranker=false
     History = the user's recent positives in Redis (`u:{id}:pos`, written by the streaming job, newest first).
POST /recommend  {"history": [movieId, ...], "k": 10, "use_reranker": false}
     Same, with the history in the request (demos, load tests, users not in Redis).
GET  /health, /metrics

Both add one trending slot from the latest Redis trending window, and fall back to recent popularity when the
user has no usable history. If Redis is down, requests still succeed: no history and all-time popularity, marked
"degraded". The LLM reranker (Phase 4) is off by default: it added about 9 s and no measurable quality (D4.3).
With use_reranker=true and RERANKER_URL set, the top 20 ALS candidates go to llama-server; on a timeout, an
error or an invalid answer the response keeps ALS order and says why.

Environment: MODEL_DIR (default data/serving/current), REDIS_URL (unset = no Redis), RERANKER_URL,
RERANKER_MODEL (default qwen3-4b-instruct-2507-Q8_0), RERANKER_TIMEOUT_S (default 15).
"""

from __future__ import annotations

import json
import logging
import os
import time
from contextlib import asynccontextmanager
from dataclasses import asdict

import httpx
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field

from src.rerank import protocol
from src.serving.recommender import Recommender, Result
from src.streaming.keys import history_key

log = logging.getLogger("recsys.api")

REQUESTS = Counter("recsys_requests_total", "Recommendation requests", ["endpoint", "strategy"])
LATENCY = Histogram(
    "recsys_request_seconds",
    "Time to answer a recommendation request",
    ["endpoint"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 20),
)
RERANK = Counter("recsys_reranker_total", "Reranker outcomes", ["outcome"])
REDIS_ERRORS = Counter("recsys_redis_errors_total", "Failed Redis reads (request served without them)")


class RecommendRequest(BaseModel):
    history: list[int] = Field(default_factory=list, description="movieIds of recent positives, newest first")
    k: int = Field(10, ge=1, le=100)
    use_reranker: bool = False


class Store:
    """Reads the online features. Any Redis error -> empty answer + counter, never a failed request."""

    def __init__(self, url: str | None, client=None):
        self.client = client
        if client is None and url:
            import redis

            self.client = redis.Redis.from_url(url, socket_timeout=0.5, socket_connect_timeout=0.5)
        self.degraded = False

    def _safe(self, fn, default):
        if self.client is None:
            return default
        try:
            return fn()
        except Exception as e:  # redis.RedisError, ConnectionError, timeouts
            REDIS_ERRORS.inc()
            self.degraded = True
            log.warning("redis: %s", e)
            return default

    def history(self, user_id: int, n: int) -> list[int]:
        return self._safe(lambda: [int(m) for m in self.client.zrevrange(history_key(user_id), 0, n - 1)], [])

    def trending(self, n: int = 200) -> list[int]:
        def read():
            last = self.client.zrevrange("trend:windows", 0, 0)
            return [int(m) for m in self.client.zrevrange(f"trend:{int(last[0])}", 0, n - 1)] if last else []

        return self._safe(read, [])

    def ping(self) -> str:
        if self.client is None:
            return "not configured"
        return "ok" if self._safe(self.client.ping, False) else "down"


def rerank(
    rec: Recommender,
    res: Result,
    history: list[int],
    k: int,
    url: str | None,
    model: str,
    timeout_s: float,
    transport: httpx.BaseTransport | None = None,
) -> Result:
    """Reorders the 20 ALS candidates with the LLM (protocol from Phase 4); ALS order on any failure."""
    if not url:
        RERANK.labels("not_configured").inc()
        res.notes.append("reranker not configured; ALS order")
        return res
    cands = [r.movie_id for r in res.items]
    cand_idx = [rec.idx[m] for m in cands]
    hist_idx = rec.to_idx(history)[0]
    prompt = protocol.make_prompt(rec, hist_idx, cand_idx)
    llm = {"model_name": model, "seed": 0}
    try:
        with httpx.Client(base_url=url, timeout=timeout_s, transport=transport) as c:
            raw, _ = protocol.call(c, llm, prompt, cands)
        order, status = protocol.parse(raw, cands)
    except httpx.TimeoutException:
        order, status = None, "fallback_timeout"
    except (httpx.HTTPError, KeyError, ValueError) as e:
        order, status = None, f"fallback_error: {type(e).__name__}"
    RERANK.labels(status.split(":")[0]).inc()
    if order is None:
        res.notes.append(f"reranker {status}; ALS order")
        res.items = res.items[:k]
        return res
    by_id = {r.movie_id: r for r in res.items}
    res.items = [by_id[m] for m in order[:k]]
    for r in res.items:
        r.source = "reranker"
    res.strategy = "als+reranker"
    res.notes.append(f"reranker {status}")
    return res


def create_app(
    recommender: Recommender | None = None,
    store: Store | None = None,
    rerank_transport: httpx.BaseTransport | None = None,
) -> FastAPI:
    state: dict = {}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        state["rec"] = recommender or Recommender.load(os.environ.get("MODEL_DIR", "data/serving/current"))
        state["store"] = store or Store(os.environ.get("REDIS_URL"))
        reg = os.path.join(os.environ.get("MODEL_DIR", ""), "registry.json")
        state["registry"] = json.load(open(reg)) if recommender is None and os.path.exists(reg) else None
        yield

    app = FastAPI(title="movielens-recsys", lifespan=lifespan)
    cfg = {
        "url": os.environ.get("RERANKER_URL"),
        "model": os.environ.get("RERANKER_MODEL", "qwen3-4b-instruct-2507-Q8_0"),
        "timeout": float(os.environ.get("RERANKER_TIMEOUT_S", "15")),
    }

    def answer(endpoint: str, history: list[int], k: int, use_reranker: bool) -> dict:
        t0 = time.perf_counter()
        rec: Recommender = state["rec"]
        st: Store = state["store"]
        st.degraded = False
        trending = st.trending()
        if use_reranker and history:
            res = rec.recommend(history, k=k, candidates=max(protocol.N_CAND, k))
            res = (
                rerank(rec, res, history, k, cfg["url"], cfg["model"], cfg["timeout"], rerank_transport)
                if len(res.items) == protocol.N_CAND
                else res
            )
            res.items = res.items[:k]
        else:
            res = rec.recommend(history, k=k, trending=trending)
        dt = time.perf_counter() - t0
        REQUESTS.labels(endpoint, res.strategy).inc()
        LATENCY.labels(endpoint).observe(dt)
        out = {
            "strategy": res.strategy,
            "history_used": res.history_used,
            "degraded": st.degraded,
            "items": [asdict(r) for r in res.items],
            "notes": res.notes,
            "ms": round(dt * 1000, 2),
        }
        return out

    @app.get("/recommend/{user_id}")
    def recommend_user(user_id: int, k: int = Query(10, ge=1, le=100), use_reranker: bool = False) -> dict:
        history = state["store"].history(user_id, state["rec"].history_len)
        return {"user_id": user_id, **answer("user", history, k, use_reranker)}

    @app.post("/recommend")
    def recommend_history(req: RecommendRequest) -> dict:
        return answer("history", req.history, req.k, req.use_reranker)

    @app.get("/health")
    def health() -> dict:
        rec = state.get("rec")
        if rec is None:
            raise HTTPException(503, "model not loaded")
        return {
            "model": {k: rec.meta[k] for k in ("model", "tag", "split", "trained_until", "rank")},
            "registry": state.get("registry"),
            "items": len(rec.movie_id),
            "redis": state["store"].ping(),
            "reranker": "configured" if cfg["url"] else "off",
        }

    @app.get("/metrics")
    def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    return app


app = create_app()
