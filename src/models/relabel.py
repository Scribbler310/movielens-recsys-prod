"""Re-attach user cohorts from the current eval set to saved per-user results and recompute slice summaries.

    python -m src.models.relabel --split test

Used once after T29 (test cohorts were relative to t1, not t2). Cohorts only affect the warm/new slices, so
the "all" block and coverage are unchanged; rankings and per-user metrics are not recomputed.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import load_data_cfg
from src.models.eval import slice_stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "test"], default="test")
    args = ap.parse_args()
    ev = pd.read_parquet(
        load_data_cfg().processed_dir / "model" / args.split / "eval.parquet", columns=["userId", "user_cohort"]
    )
    coh = ev.set_index("userId").user_cohort
    changed = 0
    for f in sorted((Path("data/results") / args.split).glob("*.parquet")):
        per = pd.read_parquet(f)
        new = coh.loc[per.userId].values
        changed = max(changed, int((per.user_cohort.values != new).sum()))
        per["user_cohort"] = new
        per.to_parquet(f, index=False)
        j = Path("reports/phase2") / args.split / f"{f.stem}.json"
        if not j.exists():
            continue
        d = json.loads(j.read_text())
        cols = [c for c in per.columns if "@" in c]
        d.update(slice_stats(per, cols, np.random.default_rng(0)))
        j.write_text(json.dumps(d, indent=2))
    print(
        json.dumps(
            {
                "split": args.split,
                "max_users_relabelled_per_file": changed,
                "cohorts": ev.user_cohort.value_counts().to_dict(),
            }
        )
    )


if __name__ == "__main__":
    main()
