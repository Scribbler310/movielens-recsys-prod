"""H1a: does the local LLM know how new movies were received? (docs/PREREGISTRATION.md H1a)

    bash scripts/llm_server.sh start
    python -m src.llm.h1_leakage --split val          # prompts (cached, resumable), then the test
    bash scripts/llm_server.sh stop

Items: movies with zero training ratings before the split's cutoff (new items) and at least 5 positive
interactions in the evaluation window. Sparse items (1 to 19 train ratings, same >= 5 rule) are a
secondary slice.
Two prompts per item, temperature 0, JSON output {"score": 1..10}:
  named   "Title (Year)"
  masked  "A {year} film; genres: {genres}"   (the title is never shown)
Outcome: positive interactions in the evaluation window.
Test: Spearman(score, outcome) per condition; the named-minus-masked difference gets a 95% percentile
bootstrap CI over items (10,000 resamples, seed 0). Leakage supported if the CI excludes 0 and named > masked.
Reference (reported, not tested): a genre-and-year mean model fit on train-window items.
Writes reports/phase3/<split>/h1a.json and data/.../llm/h1a_scores_<split>.parquet (per-item scores).
"""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
from scipy import stats

from src.config import load_data_cfg
from src.llm.server import llm_cfg

SYSTEM = "You are a film expert. Answer with JSON only."
QUESTION = (
    "On a scale of 1 to 10, how popular and acclaimed did this film become with audiences? "
    "1 = almost nobody watched or liked it, 10 = a widely seen, highly acclaimed hit.\n"
    'Reply as {"score": <integer from 1 to 10>}.'
)
SCHEMA = {
    "type": "object",
    "properties": {"score": {"type": "integer", "minimum": 1, "maximum": 10}},
    "required": ["score"],
    "additionalProperties": False,
}


def prompt(row, condition: str) -> str:
    year = None if pd.isna(row.release_year) else int(row.release_year)
    if condition == "named":
        film = f"{row.title_clean} ({year})" if year else str(row.title_clean)
    else:
        genres = ", ".join(row.genre_list) if row.genre_list is not None and len(row.genre_list) else "unknown"
        film = f"A {year} film; genres: {genres}" if year else f"A film of unknown year; genres: {genres}"
    return f"Film: {film}.\n{QUESTION}"


def eligible(split: str) -> pd.DataFrame:
    cfg = load_data_cfg()
    d = cfg.processed_dir / "model" / split
    items = pd.read_parquet(d / "items.parquet", columns=["idx", "movieId", "n_train", "item_cohort"])
    win = pd.read_parquet(cfg.processed_dir / "ratings_split" / f"split={split}", columns=["movieId", "rating"])
    pos = win[win.rating >= cfg.positive_threshold].groupby("movieId").size().rename("window_pos")
    movies = pd.read_parquet(
        cfg.parquet_dir / "movies", columns=["movieId", "title_clean", "release_year", "genre_list"]
    )
    df = items.merge(pos, left_on="movieId", right_index=True).merge(movies, on="movieId")
    df = df[(df.window_pos >= 5) & df.item_cohort.isin(["new", "sparse"])].reset_index(drop=True)
    return df


def ask(client: httpx.Client, model: str, text: str, seed: int) -> tuple[int | None, str]:
    body = {
        "model": model,
        "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}],
        "temperature": 0.0,
        "seed": seed,
        "max_tokens": 20,
        "response_format": {"type": "json_schema", "json_schema": {"name": "score", "schema": SCHEMA}},
    }
    r = client.post("/v1/chat/completions", json=body)
    r.raise_for_status()
    raw = r.json()["choices"][0]["message"]["content"]
    try:
        s = int(json.loads(raw)["score"])
        return (s if 1 <= s <= 10 else None), raw
    except (ValueError, KeyError, TypeError):
        return None, raw


def score_all(df: pd.DataFrame, cache_path: Path, llm: dict) -> pd.DataFrame:
    jobs = [(c, prompt(r, c)) for r in df.itertuples() for c in ("named", "masked")]
    cache = pd.read_parquet(cache_path) if cache_path.exists() else pd.DataFrame(columns=["key", "score", "raw"])
    have = set(cache.key)

    def key(text: str) -> str:
        return hashlib.sha1(f"{llm['model_name']}\n{SYSTEM}\n{text}".encode()).hexdigest()

    todo = list({key(t): t for _, t in jobs if key(t) not in have}.items())
    n_unique = len({key(t) for _, t in jobs})  # masked prompts repeat across items with the same year and genres
    print(json.dumps({"prompts": len(jobs), "unique": n_unique, "to_ask": len(todo)}), flush=True)
    client = httpx.Client(base_url=f"http://{llm['host']}:{llm['port']}", timeout=120)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=llm["parallel"]) as pool:
        for c0 in range(0, len(todo), 200):  # save every 200 answers: an interrupted run resumes from the cache
            part = todo[c0 : c0 + 200]
            ans = pool.map(lambda kt: ask(client, llm["model_name"], kt[1], llm["seed"]), part)
            rows = [{"key": k, "score": s, "raw": raw} for (k, _), (s, raw) in zip(part, ans, strict=True)]
            cache = pd.concat([cache, pd.DataFrame(rows)], ignore_index=True)
            cache.to_parquet(cache_path, index=False)
            print(json.dumps({"asked": c0 + len(part), "of": len(todo)}), flush=True)
    lut = cache.set_index("key")
    out = df.copy()
    for c in ("named", "masked"):
        ks = [key(prompt(r, c)) for r in df.itertuples()]
        out[f"score_{c}"] = pd.to_numeric(lut.loc[ks, "score"], errors="coerce").astype(float).values  # None -> NaN
        out[f"prompt_{c}"] = [prompt(r, c) for r in df.itertuples()]
    return out


def content_reference(split: str, df: pd.DataFrame) -> np.ndarray:
    """Genre-and-year mean model on train-window items: least squares on one-hot genres + release-year
    buckets, target log1p(train-window positives). Predicts for the eligible items (reported only)."""
    cfg = load_data_cfg()
    t1, t2 = cfg.cutoffs()
    cut = t1 if split == "val" else t2
    f = pd.read_parquet(
        cfg.processed_dir / "features" / f"cutoff={cut}" / "items",
        columns=["movieId", "release_year", "genre_list", "n_pos", "n_ratings"],
    )
    tr = f[f.n_ratings > 0]
    genres = sorted({g for gl in tr.genre_list if gl is not None for g in gl})
    ymax = int(tr.release_year.max())

    def design(frame) -> np.ndarray:
        G = np.array([[g in (gl if gl is not None else []) for g in genres] for gl in frame.genre_list], float)
        y = frame.release_year.fillna(ymax).clip(upper=ymax).astype(int)
        bucket = np.clip((y - 1900) // 5, 0, None)  # 5-year buckets; years past the train window -> last bucket
        return G, bucket.values

    G, b = design(tr)
    nb = int(max(b.max(), design(df)[1].max())) + 1
    X = np.hstack([G, np.eye(nb)[b]])
    coef, *_ = np.linalg.lstsq(X, np.log1p(tr.n_pos.values), rcond=None)
    G2, b2 = design(df)
    return np.hstack([G2, np.eye(nb)[b2]]) @ coef


def boot_diff(a: np.ndarray, b: np.ndarray, y: np.ndarray, n: int = 10_000) -> tuple[float, float, float]:
    rng = np.random.default_rng(0)
    obs = stats.spearmanr(a, y).statistic - stats.spearmanr(b, y).statistic
    diffs = np.empty(n)
    for i in range(n):
        idx = rng.integers(0, len(y), len(y))
        diffs[i] = stats.spearmanr(a[idx], y[idx]).statistic - stats.spearmanr(b[idx], y[idx]).statistic
    return float(obs), float(np.nanpercentile(diffs, 2.5)), float(np.nanpercentile(diffs, 97.5))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--tag", default="", help="robustness re-run: separate cache and report, e.g. _gpu (T34)")
    args = ap.parse_args()
    llm = llm_cfg("qwen3_4b")  # H1a was run with this model
    cfg = load_data_cfg()
    df = eligible(args.split)
    df = score_all(df, cfg.processed_dir.parent / "llm" / f"h1a_cache{args.tag}.parquet", llm)
    df["content_ref"] = content_reference(args.split, df)
    out_items = cfg.processed_dir.parent / "llm" / f"h1a_scores_{args.split}{args.tag}.parquet"
    df.drop(columns=["genre_list"]).to_parquet(out_items, index=False)

    res = {"split": args.split, "model": llm["model_name"], "temperature": 0.0}
    for cohort in ("new", "sparse"):
        x = df[(df.item_cohort == cohort) & df.score_named.notna() & df.score_masked.notna()]
        y = x.window_pos.values.astype(float)
        r = {
            "items": int(len(x)),
            "invalid_outputs": int(
                ((df.item_cohort == cohort) & (df.score_named.isna() | df.score_masked.isna())).sum()
            ),
            "spearman_named": float(stats.spearmanr(x.score_named, y).statistic),
            "spearman_masked": float(stats.spearmanr(x.score_masked, y).statistic),
            "spearman_content_reference": float(stats.spearmanr(x.content_ref, y).statistic),
            "score_named_mean": float(x.score_named.mean()),
            "score_masked_mean": float(x.score_masked.mean()),
            "distinct_masked_prompts": int(x.prompt_masked.nunique()),
        }
        d, lo, hi = boot_diff(x.score_named.values.astype(float), x.score_masked.values.astype(float), y)
        r.update({"diff_named_minus_masked": d, "ci95": [lo, hi]})
        if cohort == "new":
            r["leakage_supported"] = bool(lo > 0 and d > 0)  # preregistered criterion (primary slice)
        res[cohort] = r
    rep = Path("reports/phase3") / args.split
    rep.mkdir(parents=True, exist_ok=True)
    (rep / f"h1a{args.tag}.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
