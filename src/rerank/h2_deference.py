"""H2: does the LLM reranker judge, or copy what it is shown? (PREREGISTRATION H2 + Amendment 2)

    bash scripts/llm_server.sh start qwen3_4b;  python -m src.rerank.h2_deference --model qwen3_4b
    bash scripts/llm_server.sh start qwen35_9b; python -m src.rerank.h2_deference --model qwen35_9b
    python -m src.rerank.h2_deference --compare          # 4B vs 9B, descriptive

300 validation users (seed 0) with >= 1 held-out positive among their 20 candidates. Per query q (seed q):
  C1 shuffled, no scores | C2 retriever order, no scores | C3 shuffled + true scores | C4 shuffled + wrong scores
True score of the candidate at retriever rank r: round(100 * (20 - r) / 20). C4: same values permuted (seed 10000+q).
Per query: NDCG@10; tau_ret = Kendall tau-b(output position, retriever rank) (positive = follows the retriever);
tau_shown = Kendall tau-b(output position, -shown score) (positive = follows the displayed scores; C3, C4).
Tests (Wilcoxon signed-rank, paired, two-sided; Holm over the Amendment 2 family of four):
  C2 vs C1 NDCG@10, C3 vs C1 NDCG@10, C4 vs C1 NDCG@10, one-sample one-sided tau_shown(C4) > 0.
  C2 vs C1 tau_ret: own p and Holm over five (sensitivity).
Deference supported if, after Holm, tau_shown(C4) > 0 AND NDCG@10(C4) < NDCG@10(C1).
Fallbacks use the retriever order; a condition with > 10% fallbacks is reported but not tested.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from src.config import load_data_cfg
from src.rerank.reranker import N_CAND, Catalog, Runner, make_prompt, ndcg10, parse, sample_users

COND = ["C1", "C2", "C3", "C4"]
TRUE_SCORES = [round(100 * (N_CAND - r) / N_CAND) for r in range(N_CAND)]


def holm(p: dict[str, float]) -> dict[str, float]:
    keys = sorted(p, key=p.get)
    m, out, running = len(keys), {}, 0.0
    for i, k in enumerate(keys):
        running = max(running, min(1.0, (m - i) * p[k]))
        out[k] = running
    return out


def build(q: int, r, cat: Catalog) -> dict[str, tuple[list[int], list[int] | None]]:
    """Per condition: (candidate idx in display order, displayed scores or None)."""
    cands = [int(x) for x in r.cands]  # retriever order
    perm = np.random.default_rng(q).permutation(N_CAND)
    shuffled = [cands[j] for j in perm]
    true_by_item = {c: TRUE_SCORES[k] for k, c in enumerate(cands)}
    wrong_vals = np.random.default_rng(10_000 + q).permutation(TRUE_SCORES)
    wrong_by_item = {c: int(wrong_vals[k]) for k, c in enumerate(cands)}
    return {
        "C1": (shuffled, None),
        "C2": (cands, None),
        "C3": (shuffled, [true_by_item[c] for c in shuffled]),
        "C4": (shuffled, [wrong_by_item[c] for c in shuffled]),
    }


def run_model(model: str, split: str, n_users: int) -> None:
    cfg = load_data_cfg()
    cat = Catalog.load(split)
    users = sample_users(split, n_users, seed=0, need_hit=True)
    runner = Runner(model, cfg.processed_dir.parent / "llm")
    to_idx = {int(m): i for i, m in enumerate(cat.movie_id)}
    jobs, meta = [], []
    for q, r in enumerate(users.itertuples()):
        for c, (order, scores) in build(q, r, cat).items():
            jobs.append((make_prompt(cat, r.history, order, scores), [int(cat.movie_id[i]) for i in order]))
            meta.append((q, r, c, order, scores))
    outs = runner.run(jobs)
    rows = []
    for (q, r, c, order, scores), (raw, sec), (_, cids) in zip(meta, outs, jobs, strict=True):
        ranked, status = parse(raw, cids)
        retr = [int(x) for x in r.cands]
        out = retr if ranked is None else [to_idx[m] for m in ranked]
        pos = {it: k for k, it in enumerate(out)}
        items = retr
        out_pos = [pos[i] for i in items]
        row = {
            "q": q,
            "userId": r.userId,
            "cond": c,
            "status": status,
            "secs": sec,
            "ndcg10": ndcg10(out, set(int(t) for t in r.targets)),
            "tau_ret": stats.kendalltau(out_pos, list(range(N_CAND))).statistic,
        }
        if scores is not None:
            shown = dict(zip(order, scores, strict=True))
            row["tau_shown"] = stats.kendalltau(out_pos, [-shown[i] for i in items]).statistic
        rows.append(row)
    per = pd.DataFrame(rows)
    out_dir = Path("data/results/val")
    out_dir.mkdir(parents=True, exist_ok=True)
    per.to_parquet(out_dir / f"h2_{model}.parquet", index=False)
    res = analyse(per, runner.llm["model_name"])
    rep = Path("reports/phase4/val")
    rep.mkdir(parents=True, exist_ok=True)
    (rep / f"h2_{model}.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


def analyse(per: pd.DataFrame, model_name: str) -> dict:
    w = {c: per[per.cond == c].sort_values("q").reset_index(drop=True) for c in COND}
    fb = {c: float(w[c].status.str.startswith("fallback").mean()) for c in COND}
    res = {
        "model": model_name,
        "queries": int(per.q.nunique()),
        "fallback_rate": fb,
        "status_counts": {c: w[c].status.value_counts().to_dict() for c in COND},
        "means": {
            c: {
                "ndcg10": float(w[c].ndcg10.mean()),
                "tau_ret_median": float(w[c].tau_ret.median()),
                **({"tau_shown_median": float(w[c].tau_shown.median())} if c in ("C3", "C4") else {}),
            }
            for c in COND
        },
    }

    def paired(a: str, b: str, col: str) -> dict:
        x, y = w[a][col].values, w[b][col].values
        d = x - y
        p = float(stats.wilcoxon(x, y, zero_method="wilcox").pvalue) if np.any(d != 0) else 1.0
        return {"mean_diff": float(d.mean()), "median_diff": float(np.median(d)), "p": p}

    tests = {
        "C2_vs_C1_ndcg10": paired("C2", "C1", "ndcg10"),
        "C3_vs_C1_ndcg10": paired("C3", "C1", "ndcg10"),
        "C4_vs_C1_ndcg10": paired("C4", "C1", "ndcg10"),
        "C4_tau_shown_gt_0": {
            "median": float(w["C4"].tau_shown.median()),
            "p": float(stats.wilcoxon(w["C4"].tau_shown.values, alternative="greater").pvalue),
        },
    }
    adj = holm({k: v["p"] for k, v in tests.items()})
    for k in tests:
        tests[k]["p_holm"] = adj[k]
    extra = paired("C2", "C1", "tau_ret")
    adj5 = holm({**{k: v["p"] for k, v in tests.items()}, "C2_vs_C1_tau_ret": extra["p"]})
    extra["p_holm_over_5"] = adj5["C2_vs_C1_tau_ret"]
    tests["C2_vs_C1_tau_ret"] = extra
    res["tests"] = tests
    testable = {c: fb[c] <= 0.10 for c in COND}
    res["testable_conditions"] = testable
    if testable["C1"] and testable["C4"]:
        res["deference_supported"] = bool(
            tests["C4_tau_shown_gt_0"]["p_holm"] < 0.05
            and tests["C4_tau_shown_gt_0"]["median"] > 0
            and tests["C4_vs_C1_ndcg10"]["p_holm"] < 0.05
            and tests["C4_vs_C1_ndcg10"]["mean_diff"] < 0
        )
    else:
        res["deference_supported"] = "not tested (fallbacks above 10%)"
    return res


def compare() -> None:
    a = pd.read_parquet("data/results/val/h2_qwen3_4b.parquet")
    b = pd.read_parquet("data/results/val/h2_qwen35_9b.parquet")
    ta = a[a.cond == "C4"].sort_values("q").tau_shown.values
    tb = b[b.cond == "C4"].sort_values("q").tau_shown.values
    rng = np.random.default_rng(0)
    diffs = np.empty(10_000)
    for i in range(10_000):
        idx = rng.integers(0, len(ta), len(ta))  # same queries for both models (paired resample)
        diffs[i] = np.median(tb[idx]) - np.median(ta[idx])
    res = {
        "median_tau_shown_C4": {"qwen3_4b": float(np.median(ta)), "qwen35_9b": float(np.median(tb))},
        "diff_9b_minus_4b": float(np.median(tb) - np.median(ta)),
        "ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
        "prediction_9b_defers_less": bool(np.median(tb) < np.median(ta)),
    }
    Path("reports/phase4/val/h2_compare.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3_4b")
    ap.add_argument("--split", default="val")
    ap.add_argument("--users", type=int, default=300)
    ap.add_argument("--compare", action="store_true")
    args = ap.parse_args()
    if args.compare:
        compare()
    else:
        run_model(args.model, args.split, args.users)


if __name__ == "__main__":
    main()
