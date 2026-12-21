"""Phase 2 ablation table and paired comparisons.

    python -m src.models.report --split val

Rows are model families; a family with several seeds (name ending _s0, _s1, ...) is averaged per user
across seeds before computing means and CIs, so seed noise is not mistaken for user-sampling noise.
Paired comparisons: per-user difference in Recall@10 between two families, 95% percentile bootstrap CI
over users (10,000 resamples, seed 0), on the users both families scored.
Writes reports/phase2/<split>/ablation.md.
"""

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

METRICS = ["recall@10", "recall@50", "ndcg@10", "tail_recall@10", "new_item_recall@10", "sparse_item_recall@10"]


def load_family(split: str, prefix: str) -> tuple[pd.DataFrame, list[dict]]:
    res = Path("data/results") / split
    files = sorted(res.glob(f"{prefix}.parquet")) or sorted(res.glob(f"{prefix}_s[0-9]*.parquet"))
    if not files:
        raise FileNotFoundError(prefix)
    pers = [pd.read_parquet(f) for f in files]

    def summary_path(stem: str) -> Path:
        hits = [p for p in (Path("reports") / ph / split / f"{stem}.json" for ph in ("phase2", "phase3")) if p.exists()]
        return hits[0]

    summ = [json.loads(summary_path(f.stem).read_text()) for f in files]
    per = pers[0][["userId", "user_cohort"]].copy()
    for m in METRICS:
        # users with no tail / new-item targets are NaN in every seed: nanmean warns, result stays NaN
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            cols = [p.set_index("userId")[m] if m in p else pd.Series(np.nan, index=p.userId) for p in pers]
            per[m] = np.nanmean(np.stack([c.loc[per.userId].values for c in cols]), axis=0)  # missing: older run
    return per, summ


def ci(v: np.ndarray, n_boot: int = 10_000) -> tuple[float, float, float]:
    v = v[~np.isnan(v)]
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(v), (n_boot, len(v)))
    b = v[idx].mean(1)
    return float(v.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--rows", nargs="+", required=True, help="label=file_prefix")
    ap.add_argument("--compare", nargs="*", default=[], help="labelA:labelB pairs")
    ap.add_argument("--phase", default="phase2", help="folder under reports/ for ablation.md")
    args = ap.parse_args()
    fams, seeds = {}, {}
    lines = [
        "| Model | seeds | users | Recall@10 (all) | Recall@10 warm | Recall@10 new | Recall@50 | NDCG@10 | "
        "Tail R@10 | New-item R@10 | Sparse-item R@10 | Coverage@10 |",
        "|" + "---|" * 12,
    ]
    for spec in args.rows:
        label, prefix = spec.split("=", 1)
        per, summ = load_family(args.split, prefix)
        fams[label] = per
        seeds[label] = [x["all"]["recall@10"]["mean"] for x in summ]
        cov = np.mean([s["coverage@10"] for s in summ])

        def fmt(df, m, with_ci=False):
            v = df[m].values
            if np.isnan(v).all():
                return "n/a"
            mean, lo, hi = ci(v, 2000)
            return f"{mean:.4f} [{lo:.4f}, {hi:.4f}]" if with_ci else f"{mean:.4f}"

        warm, new = per[per.user_cohort == "warm"], per[per.user_cohort == "new"]
        lines.append(
            f"| {label} | {len(summ)} | {len(per):,} | {fmt(per, 'recall@10', True)} | {fmt(warm, 'recall@10')} | "
            f"{fmt(new, 'recall@10') if len(new) else 'n/a'} | {fmt(per, 'recall@50')} | {fmt(per, 'ndcg@10')} | "
            f"{fmt(per, 'tail_recall@10')} | {fmt(per, 'new_item_recall@10')} | {fmt(per, 'sparse_item_recall@10')} | "
            f"{cov:.4f} |"
        )
    if args.compare:
        lines += [
            "",
            "Paired differences in Recall@10 (A minus B), users scored by both, 95% bootstrap CI:",
            "",
            "Seed-level test: Welch t-test on per-seed mean Recall@10 (only when both have 2+ seeds). The user"
            " bootstrap ignores training noise between seeds; the seed test includes it.",
            "",
            "| A | B | users | mean diff | 95% CI (users) | seed means A | seed means B | seed-level p |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for pair in args.compare:
            a, b = pair.split(":")
            j = fams[a].merge(fams[b], on="userId", suffixes=("_a", "_b"))
            mean, lo, hi = ci((j["recall@10_a"] - j["recall@10_b"]).values)
            sa, sb = seeds[a], seeds[b]
            pval = f"{stats.ttest_ind(sa, sb, equal_var=False).pvalue:.3f}" if min(len(sa), len(sb)) >= 2 else "n/a"
            lines.append(
                f"| {a} | {b} | {len(j):,} | {mean:+.4f} | [{lo:+.4f}, {hi:+.4f}] | "
                f"{', '.join(f'{x:.4f}' for x in sa)} | {', '.join(f'{x:.4f}' for x in sb)} | {pval} |"
            )
    out = Path("reports") / args.phase / args.split / "ablation.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
