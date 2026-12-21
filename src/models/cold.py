"""Cold-start retrieval: LLM cold tower merged with the warm two-tower by rank percentile (Phase 3).

    python -m src.models.cold --split val --cold zeroshot --variant full            # sweep w (D3.3)
    python -m src.models.cold --split val --cold content --variant full --content-ckpt tt_content_full_s0
    python -m src.models.cold --split test --cold zeroshot --variant full --w 0.96  # one weight, final run

Warm list: Phase 2 two-tower (standard logQ + genome, seed 0) over all available items.
Cold list: cold tower over cold items (fewer than sparse_item_max_train_ratings train ratings).
  zeroshot  user = normalized mean of the LLM vectors of the history; score = cosine (D3.2a)
  content   the two-tower trained with item_features=llm (D3.2b)
  trending  EXPLORATORY, not an LLM tower: positives in the 30 days before tau (D3.7)
  trending_content  EXPLORATORY: each user's top-m trending cold items, ordered by the content tower (D3.7)
Merge per user (D3.3): top K from each list after masking, percentile p = 1 - rank/K,
  merged = max(p_warm, w * p_cold), ties to warm. Raw scores are never compared across models.
Every weight is logged as its own result: merge_<cold>_<variant>_w<w>.
"""

import argparse
import json

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from src.config import TwoTowerCfg, load_data_cfg
from src.models import tracking
from src.models.eval import mask_, metrics_from_top, summarize
from src.models.popularity import recent_popularity_scorer
from src.models.two_tower import DEV, TwoTower, item_matrix, load_genome

GRID = [0.0, 0.80, 0.85, 0.90, 0.92, 0.94, 0.96, 0.98, 1.0]
WARM = "tt_genome_s0"


def history_matrix(b: pd.DataFrame, L: int) -> torch.Tensor:
    H = np.full((len(b), L), -1, np.int64)
    for i, h in enumerate(b.history.values):
        H[i, : len(h)] = h
    return torch.as_tensor(H, device=DEV)


def load_two_tower(name: str, split: str, items: pd.DataFrame, d) -> tuple[TwoTower, TwoTowerCfg]:
    ck = torch.load(f"data/models/two_tower/{name}-{split}.pt", map_location=DEV, weights_only=False)
    cfg = TwoTowerCfg(**ck["cfg"])
    genome = load_genome(load_data_cfg(), items).to(DEV) if cfg.use_genome else None
    llm = torch.tensor(np.load(d / f"llm_{cfg.llm_variant}.npy"), device=DEV) if cfg.item_features == "llm" else None
    m = TwoTower(len(items), cfg, genome, torch.tensor(items.has_genome.values), llm).to(DEV)
    m.load_state_dict(ck["state"])
    return m.eval(), cfg


class TwoTowerScorer:
    def __init__(self, model: TwoTower, items: pd.DataFrame, L: int):
        self.m, self.V, self.L = model, item_matrix(model, items), L

    def __call__(self, b: pd.DataFrame) -> torch.Tensor:
        with torch.no_grad():
            return self.m.user(history_matrix(b, self.L)) @ self.V.T


class ZeroShot:
    """Cosine between the mean LLM vector of the user's history and each item's LLM vector."""

    def __init__(self, E: np.ndarray, L: int):
        self.E, self.L = torch.tensor(E, device=DEV), L

    def __call__(self, b: pd.DataFrame) -> torch.Tensor:
        H = history_matrix(b, self.L)
        valid = (H >= 0).float()[..., None]
        u = F.normalize((self.E[H.clamp(min=0)] * valid).sum(1), dim=-1)
        return u @ self.E.T


class TrendingThenContent:
    """Exploratory (D3.7): keep each user's top-m cold items by recent popularity at tau, order them by the
    content tower's score. Tests whether LLM content personalizes within what is trending."""

    def __init__(self, trending, content, cold_pool: np.ndarray, m: int):
        self.t, self.c, self.m = trending, content, m
        self.pool = torch.tensor(cold_pool, device=DEV)

    def __call__(self, b: pd.DataFrame) -> torch.Tensor:
        tr = self.t(b).float().masked_fill(~self.pool[None, :], -torch.inf)
        keep = torch.zeros_like(tr, dtype=torch.bool).scatter_(1, torch.topk(tr, self.m, dim=1).indices, True)
        return self.c(b).float().masked_fill(~keep, -torch.inf)


def topk_lists(scores: torch.Tensor, pool: torch.Tensor | None, k: int) -> torch.Tensor:
    if pool is not None:
        scores = scores.masked_fill(~pool[None, :], -torch.inf)
    s, i = torch.topk(scores, k, dim=1)
    return torch.where(torch.isfinite(s), i, torch.full_like(i, -1))  # -1: fewer than k candidates


def merge(warm: torch.Tensor, cold: torch.Tensor, w: float, n_items: int, out_k: int = 50) -> torch.Tensor:
    """warm, cold: [B, K] item indices (best first, -1 = empty). Returns merged top out_k indices [B, out_k]."""
    B, K = warm.shape
    pct = 1.0 - torch.arange(K, device=warm.device, dtype=torch.float32) / K
    dense = torch.full((B, n_items + 1), -torch.inf, device=warm.device)  # last column absorbs -1 padding
    cand = torch.cat([warm, cold], 1).masked_fill(torch.cat([warm, cold], 1) < 0, n_items)
    val = torch.cat([pct.expand(B, K) + 1e-6, (w * pct).expand(B, K)], 1)  # +1e-6: ties go to warm
    dense.scatter_reduce_(1, cand, val, reduce="amax", include_self=True)
    dense[:, n_items] = -torch.inf
    return torch.topk(dense[:, :n_items], out_k, dim=1).indices


def run(args) -> dict:
    dcfg = load_data_cfg()
    d = dcfg.processed_dir / "model" / args.split
    items = pd.read_parquet(d / "items.parquet")
    ev = pd.read_parquet(d / "eval.parquet")
    L = dcfg.history_len
    warm_m, _ = load_two_tower(WARM, args.split, items, d)
    warm = TwoTowerScorer(warm_m, items, L)
    if args.cold == "zeroshot":
        cold = ZeroShot(np.load(d / f"llm_{args.variant}.npy"), L)
    elif args.cold == "trending":  # exploratory, not an LLM tower (D3.7): cold items by positives before tau
        cold = recent_popularity_scorer(args.split, items, 30)
    elif args.cold == "trending_content":  # exploratory (D3.7): content tower re-orders each user's top trending
        cm, ccfg = load_two_tower(args.content_ckpt, args.split, items, d)
        assert ccfg.item_features == "llm" and ccfg.llm_variant == args.variant, "checkpoint/variant mismatch"
        cold = TrendingThenContent(
            recent_popularity_scorer(args.split, items, 30),
            TwoTowerScorer(cm, items, L),
            items.n_train.values < dcfg.sparse_item_max_train_ratings,
            args.trending_m,
        )
    else:
        cm, ccfg = load_two_tower(args.content_ckpt, args.split, items, d)
        assert ccfg.item_features == "llm" and ccfg.llm_variant == args.variant, "checkpoint/variant mismatch"
        cold = TwoTowerScorer(cm, items, L)
    pool = torch.tensor(items.n_train.values < dcfg.sparse_item_max_train_ratings, device=DEV)
    first = torch.tensor(items.first_ts_all.values, device=DEV)
    grid = GRID if args.w is None else [args.w]
    tops = {w: [] for w in grid}
    for s in range(0, len(ev), args.batch_size):
        b = ev.iloc[s : s + args.batch_size]
        wl = topk_lists(mask_(warm(b).float().clone(), b, first), None, args.k)
        cl = topk_lists(mask_(cold(b).float().clone(), b, first), pool, args.k)
        for w in grid:
            tops[w].append(merge(wl, cl, w, len(items)).cpu().numpy())
    results = {}
    tag = f"{args.cold}_{args.content_ckpt}" if args.cold in ("content", "trending_content") else args.cold
    for w in grid:
        top = np.concatenate(tops[w])
        per = metrics_from_top(top, ev, items)
        summ = summarize(per, top, ev, items)
        name = f"merge_{tag}_{args.variant}_w{w:g}"
        params = {
            "warm": WARM,
            "cold": args.cold,
            "variant": args.variant,
            "w": w,
            "k": args.k,
            "content_ckpt": args.content_ckpt,
            "cold_pool_max_train_ratings": dcfg.sparse_item_max_train_ratings,
        }
        tracking.log_result(name, args.split, params, summ, per, phase="phase3")
        a = summ["all"]
        results[w] = {
            k: a[k]["mean"]
            for k in ["recall@10", "ndcg@10", "tail_recall@10", "new_item_recall@10", "sparse_item_recall@10"]
            if k in a
        }
        print(json.dumps({"w": w, **results[w]}), flush=True)
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--cold", choices=["zeroshot", "content", "trending", "trending_content"], default="zeroshot")
    ap.add_argument("--variant", choices=["full", "masked"], default="full")
    ap.add_argument("--content-ckpt", default=None)
    ap.add_argument("--w", type=float, default=None, help="one weight; default: the D3.3 grid")
    ap.add_argument("--k", type=int, default=100)
    ap.add_argument("--trending-m", type=int, default=200, help="trending_content: candidates re-ordered")
    ap.add_argument("--batch-size", type=int, default=512)
    run(ap.parse_args())


if __name__ == "__main__":
    main()
