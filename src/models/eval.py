"""Full-catalog ranking metrics for the half-and-half protocol (docs/DECISIONS.md D2.1, D2.2).

Every model provides score_fn(batch: DataFrame rows of eval.parquet) -> torch.Tensor [B, n_items].
Candidates per user: items that existed at tau (first rated by anyone at or before tau), minus items the
user already rated (`seen`). No sampled negatives.

Per user:
  Recall@K   = |topK ∩ T| / min(K, |T|)            (T = targets)
  NDCG@10    = DCG@10 / ideal DCG@10 for min(10, |T|) hits
  TailRecall@10 = same as Recall@10, over targets outside the head (top 20% of rated items by train
               ratings); users with at least one tail target
  NewItemRecall@10 = same, over targets with no train ratings; users with at least one such target
  SparseItemRecall@10 = same, over targets with 1 to 19 train ratings (Phase 3)
Catalog level:
  Coverage@10 = distinct items in anyone's top 10 / items available at the latest tau
Confidence intervals: percentile bootstrap over users (1,000 resamples, seed 0).
"""

from collections.abc import Callable

import numpy as np
import pandas as pd
import torch

KS = (10, 50)


def _per_user(top: np.ndarray, targets: list[np.ndarray], subset: list[np.ndarray] | None, k: int) -> np.ndarray:
    out = np.full(len(targets), np.nan)
    for i, t in enumerate(targets):
        tt = t if subset is None else subset[i]
        if len(tt) == 0:
            continue
        out[i] = np.isin(top[i, :k], tt).sum() / min(k, len(tt))
    return out


def _ndcg(top: np.ndarray, targets: list[np.ndarray], k: int = 10) -> np.ndarray:
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    out = np.empty(len(targets))
    for i, t in enumerate(targets):
        hits = np.isin(top[i, :k], t)  # may be shorter than k if fewer items were ranked
        out[i] = (hits * disc[: len(hits)]).sum() / disc[: min(k, len(t))].sum()
    return out


def mask_(scores: torch.Tensor, b: pd.DataFrame, first: torch.Tensor) -> torch.Tensor:
    """In place: -inf for items not yet available at each user's tau and for items the user has seen."""
    dev = scores.device
    tau = torch.tensor(b.tau.values, device=dev)
    scores[first[None, :] > tau[:, None]] = -torch.inf
    rows = np.repeat(np.arange(len(b)), b["seen"].map(len).values)
    cols = np.concatenate(b["seen"].values)
    scores[torch.as_tensor(rows, device=dev), torch.as_tensor(cols, device=dev, dtype=torch.long)] = -torch.inf
    return scores


def rank_users(
    score_fn: Callable[[pd.DataFrame], torch.Tensor],
    ev: pd.DataFrame,
    items: pd.DataFrame,
    batch_size: int = 1024,
    device: str = "cuda",
    topk: int = 50,
) -> np.ndarray:
    """Top-k item indices per user, after excluding seen and not-yet-available items."""
    first = torch.tensor(items.first_ts_all.values, device=device)
    tops = []
    for s in range(0, len(ev), batch_size):
        b = ev.iloc[s : s + batch_size]
        # clone: score_fn may return a view (e.g. one popularity vector expanded to B rows); masking a view in
        # place would write -inf into the model's own tensor (TROUBLESHOOTING T22)
        scores = mask_(score_fn(b).to(device).float().clone(), b, first)
        tops.append(torch.topk(scores, topk, dim=1).indices.cpu().numpy())
    return np.concatenate(tops)


def metrics_from_top(top: np.ndarray, ev: pd.DataFrame, items: pd.DataFrame) -> pd.DataFrame:
    targets = list(ev.targets.values)
    is_head = items.is_head.values
    is_new = (items.item_cohort == "new").values
    tail = [t[~is_head[t]] for t in targets]
    new = [t[is_new[t]] for t in targets]
    is_sparse = (items.item_cohort == "sparse").values
    sparse = [t[is_sparse[t]] for t in targets]
    per = pd.DataFrame({"userId": ev.userId.values, "user_cohort": ev.user_cohort.values})
    for k in KS:
        per[f"recall@{k}"] = _per_user(top, targets, None, k)
    per["ndcg@10"] = _ndcg(top, targets)
    per["tail_recall@10"] = _per_user(top, targets, tail, 10)
    per["new_item_recall@10"] = _per_user(top, targets, new, 10)
    per["sparse_item_recall@10"] = _per_user(top, targets, sparse, 10)
    return per


def summarize(per: pd.DataFrame, top: np.ndarray, ev: pd.DataFrame, items: pd.DataFrame, n_boot: int = 1000) -> dict:
    rng = np.random.default_rng(0)
    cols = [c for c in per.columns if "@" in c]
    out: dict = {"users": len(per)}
    avail = int((items.first_ts_all.values <= ev.tau.max()).sum())
    out["coverage@10"] = round(len(np.unique(top[:, :10])) / avail, 4)

    out.update(slice_stats(per, cols, rng, n_boot))
    return out


def slice_stats(per: pd.DataFrame, cols: list[str], rng: np.random.Generator, n_boot: int = 1000) -> dict:
    """Mean and bootstrap CI per metric for all users, then the warm and new slices (rng order fixed)."""

    def block(df: pd.DataFrame) -> dict:
        res = {"users": len(df)}
        for c in cols:
            v = df[c].dropna().values
            if len(v) == 0:
                continue
            boots = rng.choice(v, (n_boot, len(v)), replace=True).mean(axis=1)
            res[c] = {
                "mean": round(float(v.mean()), 4),
                "ci95": [round(float(x), 4) for x in np.percentile(boots, [2.5, 97.5])],
                "n": int(len(v)),
            }
        return res

    out = {"all": block(per)}
    for c in ["warm", "new"]:
        out[c] = block(per[per.user_cohort == c])
    return out


def evaluate(score_fn, ev: pd.DataFrame, items: pd.DataFrame, **kw) -> tuple[dict, pd.DataFrame]:
    top = rank_users(score_fn, ev, items, **kw)
    per = metrics_from_top(top, ev, items)
    return summarize(per, top, ev, items), per
