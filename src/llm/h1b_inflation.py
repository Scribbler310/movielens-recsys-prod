"""H1b: does LLM knowledge carried by the title inflate cold-start metrics? (PREREGISTRATION H1b, Amendment 1)

    python -m src.llm.h1b_inflation --split val

Retrieval settings (Amendment 1):
  primary     merge at w = 1.0, zero-shot cold tower, full vs masked text
  secondary   merge at w = 1.0, content tower trained on full vs on masked text (reported, not tested)
  prereg      merge at the D3.4-selected w (= 0): identical lists, difference 0 by construction
Metric: Recall@10 over each user's targets that are new items (no train ratings), users with >= 1 such target.
Test: paired difference (full - masked) over users, 95% percentile bootstrap (10,000 resamples, seed 0).
Concentration: new items with an H1a named score are split into terciles of that score; per tercile, the
gain (full - masked) over users with >= 1 target in it. Inflation supported if the overall CI excludes 0
(full > masked) AND top-tercile gain > bottom-tercile gain with a bootstrap CI on the difference excluding 0.
Writes reports/phase3/<split>/h1b.json.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.config import load_data_cfg
from src.models.cold import WARM, TwoTowerScorer, ZeroShot, load_two_tower, merge, topk_lists
from src.models.eval import mask_


def tops_for(cold_scorer, warm, ev, items, pool, first, w: float, k: int = 100, bs: int = 512) -> np.ndarray:
    out = []
    for s in range(0, len(ev), bs):
        b = ev.iloc[s : s + bs]
        wl = topk_lists(mask_(warm(b).float().clone(), b, first), None, k)
        cl = topk_lists(mask_(cold_scorer(b).float().clone(), b, first), pool, k)
        out.append(merge(wl, cl, w, len(items), out_k=10).cpu().numpy())
    return np.concatenate(out)


def recall_on(top: np.ndarray, targets: list[np.ndarray], keep: np.ndarray) -> np.ndarray:
    """Per-user Recall@10 over targets in `keep` (boolean over items); NaN for users with none."""
    r = np.full(len(targets), np.nan)
    for i, t in enumerate(targets):
        tt = t[keep[t]]
        if len(tt):
            r[i] = np.isin(top[i, :10], tt).sum() / min(10, len(tt))
    return r


def paired(full: np.ndarray, masked: np.ndarray, n: int = 10_000) -> dict:
    d = full - masked
    d = d[~np.isnan(d)]
    rng = np.random.default_rng(0)
    b = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return {
        "users": int(len(d)),
        "full": float(np.nanmean(full[~np.isnan(full - masked)])),
        "masked": float(np.nanmean(masked[~np.isnan(full - masked)])),
        "diff": float(d.mean()),
        "ci95": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))],
    }


def top_minus_bottom(gt: np.ndarray, gb: np.ndarray, n: int = 10_000) -> dict:
    """gt, gb: per-user gains (NaN where the user has no target in that tercile). Users resampled jointly."""
    rng = np.random.default_rng(0)
    m = len(gt)
    diffs = np.empty(n)
    for i in range(n):
        idx = rng.integers(0, m, m)
        diffs[i] = np.nanmean(gt[idx]) - np.nanmean(gb[idx])
    obs = float(np.nanmean(gt) - np.nanmean(gb))
    return {"diff": obs, "ci95": [float(np.nanpercentile(diffs, 2.5)), float(np.nanpercentile(diffs, 97.5))]}


def analyse(top_f: np.ndarray, top_m: np.ndarray, ev, items, h1a: pd.DataFrame) -> dict:
    targets = list(ev.targets.values)
    is_new = (items.item_cohort == "new").values
    res = {"overall": paired(recall_on(top_f, targets, is_new), recall_on(top_m, targets, is_new))}
    sc = h1a[h1a.item_cohort == "new"].dropna(subset=["score_named"])
    # terciles of the named score; ties put whole score values in one tercile (qcut on ranks keeps sizes even)
    terc = pd.qcut(sc.score_named.rank(method="first"), 3, labels=["bottom", "middle", "top"])
    gains = {}
    for t in ["bottom", "middle", "top"]:
        keep = np.zeros(len(items), bool)
        keep[sc.idx.values[terc.values == t]] = True
        rf, rm = recall_on(top_f, targets, keep), recall_on(top_m, targets, keep)
        res[f"tercile_{t}"] = {
            **paired(rf, rm),
            "items": int(keep.sum()),
            "named_score_range": [
                float(sc.score_named[terc.values == t].min()),
                float(sc.score_named[terc.values == t].max()),
            ],
        }
        gains[t] = rf - rm
    res["top_minus_bottom_gain"] = top_minus_bottom(gains["top"], gains["bottom"])
    o, tb = res["overall"], res["top_minus_bottom_gain"]
    res["inflation_supported"] = bool(o["ci95"][0] > 0 and tb["diff"] > 0 and tb["ci95"][0] > 0)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "test"], default="val")
    args = ap.parse_args()
    cfg = load_data_cfg()
    d = cfg.processed_dir / "model" / args.split
    items = pd.read_parquet(d / "items.parquet")
    ev = pd.read_parquet(d / "eval.parquet")
    h1a = pd.read_parquet(cfg.processed_dir.parent / "llm" / f"h1a_scores_{args.split}.parquet")
    L = cfg.history_len
    warm = TwoTowerScorer(load_two_tower(WARM, args.split, items, d)[0], items, L)
    pool = torch.tensor(items.n_train.values < cfg.sparse_item_max_train_ratings, device="cuda")
    first = torch.tensor(items.first_ts_all.values, device="cuda")

    out = {"split": args.split, "amendment": "PREREGISTRATION Amendment 1"}
    zf, zm = ZeroShot(np.load(d / "llm_full.npy"), L), ZeroShot(np.load(d / "llm_masked.npy"), L)
    out["primary_zeroshot_w1"] = analyse(
        tops_for(zf, warm, ev, items, pool, first, 1.0), tops_for(zm, warm, ev, items, pool, first, 1.0), ev, items, h1a
    )
    cf = TwoTowerScorer(load_two_tower("tt_content_full_s0", args.split, items, d)[0], items, L)
    cm = TwoTowerScorer(load_two_tower("tt_content_masked_s0", args.split, items, d)[0], items, L)
    sec = analyse(
        tops_for(cf, warm, ev, items, pool, first, 1.0), tops_for(cm, warm, ev, items, pool, first, 1.0), ev, items, h1a
    )
    sec.pop("inflation_supported")
    out["secondary_content_w1"] = sec
    t0 = tops_for(zf, warm, ev, items, pool, first, 0.0)
    out["prereg_selected_w0_identical_lists"] = bool((t0 == tops_for(zm, warm, ev, items, pool, first, 0.0)).all())
    rep = Path("reports/phase3") / args.split
    rep.mkdir(parents=True, exist_ok=True)
    (rep / "h1b.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
