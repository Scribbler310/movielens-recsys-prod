"""Model-side datasets, built from the Phase 1 Parquet (runs natively on Windows; pandas + numpy).

    python -m src.models.data --split val     # train window = before t1; eval window = val
    python -m src.models.data --split test    # train window = before t2 (train + val); eval window = test

Writes processed/model/<split>/:
  items.parquet   item index over the whole catalog: idx, movieId, train count/positives, first_ts_all,
                  has_genome, is_head (top 20% of rated items by train ratings), item_cohort
  train.npz       positives before the cutoff, per user in time order (CSR: user_ptr, items, ts)
  eval.parquet    one row per evaluated user (half-and-half protocol, docs/DECISIONS.md D2.1):
                  userId, user_cohort, tau, history (item idx, newest first, <= history_len),
                  n_hist_window, targets (item idx), seen (item idx already rated by tau; excluded)

Protocol: for a user with n >= 2 positives in the eval window, sorted by (ts, movieId), the first n // 2
are history and the rest are targets. tau is the time of the last history positive. The model may use
everything the user rated up to tau; candidates are items that exist at tau (first rated by anyone at or
before tau), minus items the user already rated. Targets that did not exist yet at tau are dropped (and
counted), since no model could recommend them.
"""

import argparse
import json
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from src.config import load_data_cfg


def secs(d) -> int:
    return int(datetime(d.year, d.month, d.day, tzinfo=UTC).timestamp())


def build(split: str, sample: bool = False) -> dict:
    cfg = load_data_cfg(sample=sample)
    t1, t2 = cfg.cutoffs()
    pre_splits = ["train"] if split == "val" else ["train", "val"]
    root = cfg.processed_dir / "ratings_split"
    cols = ["userId", "movieId", "rating", "timestamp"]
    out = cfg.processed_dir / "model" / split
    out.mkdir(parents=True, exist_ok=True)

    movies = pd.read_parquet(cfg.parquet_dir / "movies", columns=["movieId"]).sort_values("movieId")
    items = movies.reset_index(drop=True)
    items["idx"] = np.arange(len(items), dtype=np.int32)
    to_idx = pd.Series(items.idx.values, index=items.movieId.values)

    pre = pd.concat(pd.read_parquet(root / f"split={s}", columns=cols) for s in pre_splits)
    win = pd.read_parquet(root / f"split={split}", columns=cols)
    pre["item"] = to_idx.loc[pre.movieId].values
    win["item"] = to_idx.loc[win.movieId].values
    thr = cfg.positive_threshold

    # items: train-window counts (before the cutoff), global first-rating time, head/tail
    cnt = pre.groupby("item").size()
    pos_cnt = pre[pre.rating >= thr].groupby("item").size()
    items["n_train"] = cnt.reindex(items.idx).fillna(0).astype(np.int64).values
    items["n_train_pos"] = pos_cnt.reindex(items.idx).fillna(0).astype(np.int64).values
    first_all = pd.concat([pre[["item", "timestamp"]], win[["item", "timestamp"]]]).groupby("item").timestamp.min()
    later = [s for s in ["val", "test"] if s not in pre_splits and s != split]
    for s in later:  # items first rated even later still need a first time (they are unavailable here)
        x = pd.read_parquet(root / f"split={s}", columns=["movieId", "timestamp"])
        x["item"] = to_idx.loc[x.movieId].values
        first_all = pd.concat([first_all, x.groupby("item").timestamp.min()]).groupby(level=0).min()
    items["first_ts_all"] = first_all.reindex(items.idx).fillna(np.iinfo(np.int64).max).astype(np.int64).values
    genome = pd.read_parquet(cfg.processed_dir / "genome", columns=["movieId"])
    items["has_genome"] = items.movieId.isin(genome.movieId)
    rated = items[items.n_train > 0].sort_values("n_train", ascending=False)
    head = set(rated.idx.head(int(np.ceil(0.2 * len(rated)))))
    items["is_head"] = items.idx.isin(head)
    items["item_cohort"] = np.where(
        items.n_train == 0, "new", np.where(items.n_train < cfg.sparse_item_max_train_ratings, "sparse", "established")
    )
    items.to_parquet(out / "items.parquet", index=False)

    # training sequences: positives before the cutoff, per user by (ts, item)
    p = pre[pre.rating >= thr].sort_values(["userId", "timestamp", "item"])
    users, counts = np.unique(p.userId.values, return_counts=True)
    ptr = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    np.savez(
        out / "train.npz",
        user_ptr=ptr,
        users=users,
        items=p.item.values.astype(np.int32),
        ts=p.timestamp.values.astype(np.int64),
    )

    # eval users
    wp = win[win.rating >= thr].sort_values(["userId", "timestamp", "item"])
    n_pos = wp.groupby("userId").size()
    keep = n_pos[n_pos >= 2].index
    wp = wp[wp.userId.isin(keep)]
    wp["rank"] = wp.groupby("userId").cumcount()
    wp["k"] = wp.userId.map(n_pos // 2)
    hist_w = wp[wp["rank"] < wp["k"]]
    targ = wp[wp["rank"] >= wp["k"]]
    tau = hist_w.groupby("userId").timestamp.max()
    split_rank = hist_w.groupby("userId")["rank"].max()

    pre_hist = p[p.userId.isin(keep)].groupby("userId").item.apply(lambda s: s.values[::-1][: cfg.history_len])
    win_hist = hist_w.groupby("userId").item.apply(lambda s: s.values[::-1])
    targets = targ.groupby("userId").item.apply(lambda s: s.values)

    # mask: everything rated before the window, plus window ratings at or before the split point
    win_all = win[win.userId.isin(keep)].sort_values(["userId", "timestamp", "item"]).copy()
    win_all = win_all.merge(tau.rename("tau"), left_on="userId", right_index=True)
    tset = set(zip(targ.userId.values, targ.item.values, strict=False))
    seen_w = win_all[win_all.timestamp <= win_all.tau]
    seen_w = seen_w[[(u, i) not in tset for u, i in zip(seen_w.userId.values, seen_w.item.values, strict=False)]]
    pre_all = pre[pre.userId.isin(keep)]
    mask = (
        pd.concat([pre_all[["userId", "item"]], seen_w[["userId", "item"]]])
        .groupby("userId")
        .item.apply(lambda s: np.unique(s.values))
    )
    # user cohort relative to THIS split's training data (everything before its cutoff). Phase 1 labels are
    # relative to t1 only, which is wrong for test, whose models are trained through t2 (T29).
    pre_n = pre.groupby("userId").size()
    pre_pos = pre[pre.rating >= thr].groupby("userId").size()
    cohort = pd.Series("new", index=keep, dtype=object)
    cohort[cohort.index.isin(pre_n.index)] = "light"
    cohort[pre_pos.reindex(keep).fillna(0).values >= cfg.warm_min_train_positives] = "warm"

    first_ts = items.first_ts_all.values
    rows, dropped_targets, dropped_users = [], 0, 0
    for u in keep:
        t = targets[u]
        avail = first_ts[t] <= tau[u]  # a movie nobody had rated by tau did not exist yet: not recommendable
        dropped_targets += int((~avail).sum())
        t = t[avail]
        if len(t) == 0:
            dropped_users += 1
            continue
        h = np.concatenate([win_hist[u], pre_hist.get(u, np.array([], dtype=np.int32))])[: cfg.history_len]
        rows.append(
            {
                "userId": int(u),
                "user_cohort": cohort[u],
                "tau": int(tau[u]),
                "split_rank": int(split_rank[u]),
                "history": h.astype(np.int32),
                "n_hist_window": int(len(win_hist[u])),
                "targets": t.astype(np.int32),
                "seen": mask[u].astype(np.int32),
            }
        )
    ev = pd.DataFrame(rows)
    ev.to_parquet(out / "eval.parquet", index=False)

    stats = {
        "split": split,
        "cutoff": str(t1 if split == "val" else t2),
        "catalog": len(items),
        "train_positives": int(len(p)),
        "train_users": int(len(users)),
        "eval_users": int(len(ev)),
        "eval_users_excluded_lt2_pos": int((n_pos < 2).sum()),
        "eval_users_by_cohort": ev.user_cohort.value_counts().to_dict(),
        "targets_total": int(ev.targets.map(len).sum()),
        "targets_dropped_not_yet_available": dropped_targets,
        "users_dropped_no_available_target": dropped_users,
        "history_len_median": float(ev.history.map(len).median()),
        "head_items": len(head),
    }
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "test"], required=True)
    ap.add_argument("--sample", action="store_true")
    args = ap.parse_args()
    print(json.dumps(build(args.split, args.sample), indent=2))


if __name__ == "__main__":
    main()
