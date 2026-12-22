"""Latency of the running API under concurrent users (GUIDE 5.3).

    python -m src.serving.loadtest --url http://127.0.0.1:8010 --levels 1 8 32 --requests 2000

Closed loop: N users each send GET /recommend/{userId} for a random seeded test-split user (history from Redis),
then the next request as soon as the answer arrives. Reranker off (the default). Writes reports/phase5/load.json.
"""

import argparse
import asyncio
import json
import random
import time
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from src.config import load_data_cfg


async def level(url: str, users: list[int], conc: int, n: int, seed: int) -> dict:
    rng = random.Random(seed)
    queue = [rng.choice(users) for _ in range(n)]
    lat, errors, strategies = [], 0, {}

    async def worker(client: httpx.AsyncClient) -> None:
        nonlocal errors
        while queue:
            u = queue.pop()
            t0 = time.perf_counter()
            try:
                r = await client.get(f"{url}/recommend/{u}", params={"k": 10})
                r.raise_for_status()
                s = r.json()["strategy"]
                strategies[s] = strategies.get(s, 0) + 1
                lat.append(time.perf_counter() - t0)
            except (httpx.HTTPError, ValueError, KeyError):
                errors += 1

    async with httpx.AsyncClient(timeout=30, limits=httpx.Limits(max_connections=conc)) as client:
        t0 = time.perf_counter()
        await asyncio.gather(*(worker(client) for _ in range(conc)))
        wall = time.perf_counter() - t0
    ms = np.array(lat) * 1000
    return {
        "concurrency": conc,
        "requests": n,
        "errors": errors,
        "rps": round(len(lat) / wall, 1),
        "p50_ms": round(float(np.percentile(ms, 50)), 1),
        "p95_ms": round(float(np.percentile(ms, 95)), 1),
        "p99_ms": round(float(np.percentile(ms, 99)), 1),
        "strategies": strategies,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8010")
    ap.add_argument("--levels", type=int, nargs="+", default=[1, 8, 32])
    ap.add_argument("--requests", type=int, default=2000)
    a = ap.parse_args()
    cfg = load_data_cfg()
    users = pd.read_parquet(cfg.processed_dir / "model" / "test" / "eval.parquet", columns=["userId"]).userId.tolist()
    asyncio.run(level(a.url, users, 4, 200, seed=99))  # warmup
    rows = [asyncio.run(level(a.url, users, c, a.requests, seed=c)) for c in a.levels]
    for r in rows:
        print(json.dumps(r))
    Path("reports/phase5").mkdir(parents=True, exist_ok=True)
    Path("reports/phase5/load.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
