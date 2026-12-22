"""Local LLM reranker over the top-20 retrieved candidates (Phase 4, plan section Phase 4).

    bash scripts/llm_server.sh start qwen3_4b
    python -m src.rerank.reranker --split val --users 500      # offline evaluation on a fixed user sample
    bash scripts/llm_server.sh stop

Candidates: the selected Phase 3 system (warm two-tower + genome, seed 0; D3.6 chose no cold merge), top 20 after
masking seen and not-yet-available items. Prompt: the user's 5 newest positives as "Title (Year)", then the 20
candidates as "[movieId] Title (Year), genres" (optionally "score: N", for H2). Output: JSON array of exactly
20 {movie_id, rank, short_reason}, constrained by a JSON schema whose movie_id enum is the 20 candidate IDs.
Validation (plan): unknown, missing or duplicate IDs -> fallback to retriever order, counted. The output order is
the array sorted by rank when ranks are exactly 1..20, otherwise array order ("rank repaired", counted).
Responses are cached by sha1(model + prompt) and saved every 50 answers (resumable).
"""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import torch

from src.config import load_data_cfg
from src.llm.server import llm_cfg
from src.rerank.protocol import N_CAND, SYSTEM, call, make_prompt, parse, schema  # noqa: F401  (re-exported)


# ---------------------------------------------------------------- candidates
def build_candidates(split: str) -> pd.DataFrame:
    """Top-20 per evaluated user from the selected retriever; cached to processed/model/<split>/candidates20.parquet."""
    from src.models.cold import WARM, TwoTowerScorer, load_two_tower
    from src.models.eval import mask_

    cfg = load_data_cfg()
    d = cfg.processed_dir / "model" / split
    out = d / "candidates20.parquet"
    if out.exists():
        return pd.read_parquet(out)
    items = pd.read_parquet(d / "items.parquet")
    ev = pd.read_parquet(d / "eval.parquet")
    warm = TwoTowerScorer(load_two_tower(WARM, split, items, d)[0], items, cfg.history_len)
    first = torch.tensor(items.first_ts_all.values, device="cuda")
    tops = []
    for s in range(0, len(ev), 1024):
        b = ev.iloc[s : s + 1024]
        tops.append(torch.topk(mask_(warm(b).float().clone(), b, first), N_CAND, dim=1).indices.cpu().numpy())
    top = np.concatenate(tops)
    df = pd.DataFrame({"userId": ev.userId.values, "cands": list(top.astype(np.int32))})
    df.to_parquet(out, index=False)
    return df


@dataclass
class Catalog:
    movie_id: np.ndarray  # idx -> movieId
    label: list[str]  # idx -> "Title (Year)"
    genres: list[str]

    @classmethod
    def load(cls, split: str) -> "Catalog":
        cfg = load_data_cfg()
        items = pd.read_parquet(cfg.processed_dir / "model" / split / "items.parquet", columns=["idx", "movieId"])
        mv = pd.read_parquet(
            cfg.parquet_dir / "movies", columns=["movieId", "title_clean", "release_year", "genre_list"]
        )
        m = items.merge(mv, on="movieId", how="left")
        lab = [
            f"{t} ({int(y)})" if not pd.isna(y) else str(t) for t, y in zip(m.title_clean, m.release_year, strict=True)
        ]
        gen = [", ".join(g) if g is not None and len(g) else "unknown" for g in m.genre_list]
        return cls(m.movieId.values, lab, gen)


# ---------------------------------------------------------------- batch runner with cache
class Runner:
    def __init__(self, model: str, cache_dir: Path):
        self.llm = llm_cfg(model)
        self.client = httpx.Client(base_url=f"http://{self.llm['host']}:{self.llm['port']}", timeout=600)
        self.path = cache_dir / f"rerank_cache_{model}.parquet"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.cache = pd.read_parquet(self.path) if self.path.exists() else pd.DataFrame(columns=["key", "raw", "secs"])

    def key(self, prompt: str) -> str:
        return hashlib.sha1(f"{self.llm['model_name']}\n{SYSTEM}\n{prompt}".encode()).hexdigest()

    def run(self, jobs: list[tuple[str, list[int]]]) -> list[tuple[str, float]]:
        """jobs: (prompt, candidate movieIds). Returns (raw, seconds) per job, from cache or the server."""
        have = set(self.cache.key)
        todo = list({self.key(p): (p, c) for p, c in jobs if self.key(p) not in have}.items())
        print(json.dumps({"model": self.llm["model_name"], "jobs": len(jobs), "to_ask": len(todo)}), flush=True)
        with ThreadPoolExecutor(max_workers=self.llm["parallel"]) as pool:
            for c0 in range(0, len(todo), 50):
                part = todo[c0 : c0 + 50]
                res = list(pool.map(lambda kv: call(self.client, self.llm, kv[1][0], kv[1][1]), part))
                rows = [{"key": k, "raw": raw, "secs": sec} for (k, _), (raw, sec) in zip(part, res, strict=True)]
                self.cache = pd.concat([self.cache, pd.DataFrame(rows)], ignore_index=True)
                self.cache.to_parquet(self.path, index=False)
                print(json.dumps({"asked": c0 + len(part), "of": len(todo)}), flush=True)
        lut = self.cache.drop_duplicates("key").set_index("key")
        return [(lut.at[self.key(p), "raw"], float(lut.at[self.key(p), "secs"])) for p, _ in jobs]


# ---------------------------------------------------------------- metrics
def ndcg10(ranked_idx: list[int], targets: set[int]) -> float:
    disc = 1.0 / np.log2(np.arange(2, 12))
    gains = np.array([i in targets for i in ranked_idx[:10]], float)
    ideal = disc[: min(10, len(targets))].sum()
    return float((gains * disc[: len(gains)]).sum() / ideal) if ideal else float("nan")


def recall10(ranked_idx: list[int], targets: set[int]) -> float:
    return len(set(ranked_idx[:10]) & targets) / min(10, len(targets))


def sample_users(split: str, n: int, seed: int = 0, need_hit: bool = False) -> pd.DataFrame:
    cfg = load_data_cfg()
    ev = pd.read_parquet(cfg.processed_dir / "model" / split / "eval.parquet")
    cand = build_candidates(split)
    df = ev.merge(cand, on="userId")
    if need_hit:
        df = df[[len(set(c) & set(t)) > 0 for c, t in zip(df.cands, df.targets, strict=True)]]
    return df.sample(n, random_state=seed).reset_index(drop=True)


def boot_ci(v: np.ndarray, n: int = 10_000) -> list[float]:
    rng = np.random.default_rng(0)
    b = v[rng.integers(0, len(v), (n, len(v)))].mean(1)
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--users", type=int, default=500)
    ap.add_argument("--model", default="qwen3_4b")
    args = ap.parse_args()
    cfg = load_data_cfg()
    cat = Catalog.load(args.split)
    users = sample_users(args.split, args.users)
    runner = Runner(args.model, cfg.processed_dir.parent / "llm")
    jobs = []
    for r in users.itertuples():
        cids = [int(cat.movie_id[i]) for i in r.cands]
        jobs.append((make_prompt(cat, r.history, list(r.cands)), cids))
    outs = runner.run(jobs)
    to_idx = {int(m): i for i, m in enumerate(cat.movie_id)}
    rows = []
    for r, (raw, sec), (_, cids) in zip(users.itertuples(), outs, jobs, strict=True):
        t = set(int(x) for x in r.targets)
        row = {
            "userId": r.userId,
            "user_cohort": r.user_cohort,
            "secs": sec,
            "ndcg10_retriever": ndcg10(list(r.cands), t),
            "recall10_retriever": recall10(list(r.cands), t),
        }
        for rule, strict in (("strict", True), ("repaired", False)):  # plan's rule; Amendment 3 tail repair
            ranked, status = parse(raw, cids, strict=strict)
            ridx = list(r.cands) if ranked is None else [to_idx[m] for m in ranked]
            row.update(
                {f"status_{rule}": status, f"ndcg10_{rule}": ndcg10(ridx, t), f"recall10_{rule}": recall10(ridx, t)}
            )
        rows.append(row)
    per = pd.DataFrame(rows)
    res = {
        "split": args.split,
        "model": runner.llm["model_name"],
        "users": len(per),
        "latency_s": {"p50": float(per.secs.quantile(0.5)), "p95": float(per.secs.quantile(0.95))},
    }
    for rule in ("strict", "repaired"):
        st = per[f"status_{rule}"]
        res[rule] = {
            "status_counts": st.value_counts().to_dict(),
            "fallback_rate": float(st.str.startswith("fallback").mean()),
        }
        for m in ["ndcg10", "recall10"]:
            x, y = per[f"{m}_{rule}"].values, per[f"{m}_retriever"].values
            res[rule][m] = {
                "retriever": float(y.mean()),
                "rerank": float(x.mean()),
                "diff": float((x - y).mean()),
                "ci95_diff": boot_ci(x - y),
            }
    rep = Path("reports/phase4") / args.split
    rep.mkdir(parents=True, exist_ok=True)
    (rep / f"reranker_{args.model}.json").write_text(json.dumps(res, indent=2))
    out = Path("data/results") / args.split
    out.mkdir(parents=True, exist_ok=True)
    per.to_parquet(out / f"reranker_{args.model}.parquet", index=False)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
