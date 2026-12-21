"""Popularity baselines (the sanity floor).

    python -m src.models.popularity --split val

popularity          rank by positives in the training window (before the cutoff)
recent_popularity   rank by positives in the 30 days before each user's tau, from all users' ratings
                    (training window plus evaluation window up to the day before tau). Causal: only
                    events before tau's day are counted. A strong baseline for users with no history.
"""

import argparse
import json

import numpy as np
import pandas as pd
import torch

from src.config import load_data_cfg
from src.models.data import secs
from src.models.eval import evaluate
from src.models.tracking import log_result

DAY = 86400


def recent_popularity_scorer(split: str, items: pd.DataFrame, window_days: int = 30):
    """score_fn: positives per item in the window_days days before each user's tau (days strictly before tau's
    day, so nothing at or after tau is counted); all-time train popularity breaks ties."""
    cfg = load_data_cfg()
    n = len(items)
    pop = torch.tensor(items.n_train_pos.values, dtype=torch.float32, device="cuda")
    # recent popularity: daily positive counts, cumulative over days
    t1, t2 = cfg.cutoffs()
    cut = secs(t1 if split == "val" else t2)
    pre_split = "train" if split == "val" else "val"  # the last 30 days before the cutoff live here
    root = cfg.processed_dir / "ratings_split"
    to_idx = pd.Series(items.idx.values, index=items.movieId.values)
    frames = []
    for s in [pre_split, split]:
        x = pd.read_parquet(root / f"split={s}", columns=["movieId", "rating", "timestamp"])
        x = x[(x.rating >= cfg.positive_threshold) & (x.timestamp >= cut - window_days * DAY)]
        frames.append(x)
    x = pd.concat(frames)
    day0 = (cut - window_days * DAY) // DAY
    x_day = (x.timestamp.values // DAY - day0).astype(np.int64)
    n_days = int(x_day.max()) + 2
    daily = np.zeros((n_days, n), dtype=np.float32)
    np.add.at(daily, (x_day, to_idx.loc[x.movieId].values), 1.0)
    cum = torch.tensor(np.vstack([np.zeros((1, n), np.float32), np.cumsum(daily, axis=0)]), device="cuda")

    def recent(b: pd.DataFrame) -> torch.Tensor:
        d_tau = torch.tensor(b.tau.values // DAY - day0, device="cuda")  # tau's day; count days before it
        hi = cum[d_tau]  # cum[k] = sum of days < k
        lo = cum[(d_tau - window_days).clamp(min=0)]
        return hi - lo + 1e-6 * pop  # all-time popularity breaks ties

    return recent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--window-days", type=int, default=30)
    args = ap.parse_args()
    cfg = load_data_cfg()
    d = cfg.processed_dir / "model" / args.split
    items = pd.read_parquet(d / "items.parquet")
    ev = pd.read_parquet(d / "eval.parquet")
    n = len(items)

    pop = torch.tensor(items.n_train_pos.values, dtype=torch.float32, device="cuda")
    summ, per = evaluate(lambda b: pop.expand(len(b), n), ev, items)
    log_result("popularity", args.split, {}, summ, per)
    print("popularity", json.dumps(summ["all"]["recall@10"]), summ["coverage@10"])

    recent = recent_popularity_scorer(args.split, items, args.window_days)
    summ, per = evaluate(recent, ev, items)
    log_result("recent_popularity", args.split, {"window_days": args.window_days}, summ, per)
    print("recent_popularity", json.dumps(summ["all"]["recall@10"]), summ["coverage@10"])


if __name__ == "__main__":
    main()
