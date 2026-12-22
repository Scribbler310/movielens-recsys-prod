"""Does the served model reproduce the offline result? (GUIDE 5.2)

    python -m src.serving.parity --bundle data/serving/r128_a5_l0.05 --split test

Runs the API's recommender (numpy, src/serving/recommender.py) on every evaluation user of the split, with the
same history and the same exclusions as the offline protocol (seen items), no trending slot, and compares
Recall@10 with the offline "ALS with fold-in" number logged in Phase 2 (reports/phase2/<split>/als_foldin.json).
Also times a single request's model work.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import load_data_cfg
from src.serving.recommender import Recommender


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default="data/serving/r128_a5_l0.05")
    ap.add_argument("--split", default="test")
    a = ap.parse_args()
    cfg = load_data_cfg()
    rec = Recommender.load(a.bundle)
    ev = pd.read_parquet(cfg.processed_dir / "model" / a.split / "eval.parquet")
    mid = rec.movie_id
    recalls, ms = [], []
    for h, t, seen in zip(ev.history.values, ev.targets.values, ev.seen.values, strict=True):
        t0 = time.perf_counter()
        res = rec.recommend([int(mid[i]) for i in h], k=10, exclude=[int(mid[i]) for i in seen])
        ms.append((time.perf_counter() - t0) * 1000)
        got = {rec.idx[r.movie_id] for r in res.items}
        recalls.append(len(got & set(int(x) for x in t)) / min(10, len(t)))
    served = float(np.mean(recalls))
    off = json.loads(Path(f"reports/phase2/{a.split}/als_foldin.json").read_text())
    offline = off["summary"]["all"]["recall@10"]["mean"] if "summary" in off else off["all"]["recall@10"]["mean"]
    out = {
        "split": a.split,
        "users": len(ev),
        "served_recall_at_10": round(served, 4),
        "offline_recall_at_10": round(offline, 4),
        "difference": round(served - offline, 4),
        "model_ms_p50": round(float(np.percentile(ms, 50)), 2),
        "model_ms_p95": round(float(np.percentile(ms, 95)), 2),
    }
    Path("reports/phase5").mkdir(parents=True, exist_ok=True)
    Path(f"reports/phase5/parity_{a.split}.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
