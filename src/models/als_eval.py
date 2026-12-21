"""Score ALS factors with the shared evaluator.

    python -m src.models.als_eval --split val --tag r64_a20_l0.05

als          trained user factors; only users present in training (warm and light users). New users
             cannot be scored, as the plan expects.
als_foldin   every user's factor recomputed from the same history the two-tower model sees (at most 50
             positives, up to tau), with item factors fixed: one implicit-ALS least-squares step,
             x = (Y'Y + alpha * sum_h y_h y_h' + reg * n * I)^-1 (1 + alpha) * sum_h y_h, the user update
             Spark's implicit ALS uses (regularization scaled by the user's count n). This lets ALS
             serve new users and use their recent history, a fairer baseline.
"""

import argparse
import json

import numpy as np
import pandas as pd
import torch

from src.config import load_data_cfg
from src.models.eval import evaluate
from src.models.tracking import log_result


def factors(path, n: int | None = None, key: str = "id") -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_parquet(path)
    ids = df[key].values
    mat = np.stack(df.features.values).astype(np.float32)
    if n is None:
        return ids, mat
    full = np.zeros((n, mat.shape[1]), np.float32)
    full[ids] = mat
    return ids, full


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    cfg = load_data_cfg()
    d = cfg.processed_dir / "model" / args.split
    items = pd.read_parquet(d / "items.parquet")
    ev = pd.read_parquet(d / "eval.parquet")
    meta = json.loads((d / "als" / args.tag / "meta.json").read_text())
    _, Y = factors(d / "als" / args.tag / "items", n=len(items))
    uid, U = factors(d / "als" / args.tag / "users")
    Yt = torch.tensor(Y, device="cuda")
    params = {k: meta[k] for k in ["rank", "alpha", "reg", "iters"]}

    # trained factors: users seen in training only
    urow = pd.Series(np.arange(len(uid)), index=uid)
    known = ev[ev.userId.isin(urow.index)].reset_index(drop=True)
    Ut = torch.tensor(U, device="cuda")
    summ, per = evaluate(lambda b: Ut[torch.as_tensor(urow.loc[b.userId].values, device="cuda")] @ Yt.T, known, items)
    log_result("als", args.split, {**params, "users": "trained factors only"}, summ, per)
    print("als (trained users)", summ["users"], json.dumps(summ["all"]["recall@10"]))

    # fold-in from history
    YtY = Yt.T @ Yt
    a, lam, r = meta["alpha"], meta["reg"], meta["rank"]
    L = cfg.history_len

    def foldin(b: pd.DataFrame) -> torch.Tensor:
        H = np.full((len(b), L), -1, np.int64)
        for i, h in enumerate(b.history.values):
            H[i, : len(h)] = h
        H = torch.as_tensor(H, device="cuda")
        valid = (H >= 0).float()[..., None]
        Yh = Yt[H.clamp(min=0)] * valid  # [B, L, r]
        n = valid.sum(dim=(1, 2)).clamp(min=1)
        A = YtY[None] + a * Yh.transpose(1, 2) @ Yh + (lam * n)[:, None, None] * torch.eye(r, device="cuda")[None]
        rhs = (1 + a) * Yh.sum(dim=1)
        x = torch.linalg.solve(A, rhs)
        return x @ Yt.T

    summ, per = evaluate(foldin, ev, items)
    log_result("als_foldin", args.split, params, summ, per)
    print(
        "als_foldin",
        summ["users"],
        json.dumps(summ["all"]["recall@10"]),
        "warm",
        summ["warm"]["recall@10"]["mean"],
        "new",
        summ["new"]["recall@10"]["mean"],
    )


if __name__ == "__main__":
    main()
