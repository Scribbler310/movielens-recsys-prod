"""LLM item embeddings for the cold tower (Phase 3).

    python -m src.llm.embeddings --split val --variant full      # cutoff t1 tags
    python -m src.llm.embeddings --split test --variant masked   # cutoff t2 tags, title hidden (H1b)

Text per movie (docs/DECISIONS.md D3.1):
    full    "Title (Year) | Genres | tag1, tag2, ..."     tags: top tags applied before the split's cutoff
    masked  "Year | Genres | tag1, tag2, ..."             the title is never shown (PREREGISTRATION H1b)

Embeddings come from a local Ollama server (qwen3-embedding:0.6b, 1024-d). Every vector is cached by
sha1(model + text) in chunk files under data/<full|sample>/llm/emb_cache/, so an interrupted run resumes
where it stopped and identical texts (most movies at t1 and t2) are embedded once. The output
processed/model/<split>/llm_<variant>.npy is aligned to items.parquet idx and L2-normalized (float32).
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from src.config import load_data_cfg

MODEL = "qwen3-embedding:0.6b"
OLLAMA = "http://127.0.0.1:11434"


def make_text(title, release_year, genre_list, top_tags, variant: str) -> str:
    """'Title (Year) | Genres | tags' (full) or 'Year | Genres | tags' (masked: the title never appears)."""
    year = "" if release_year is None or pd.isna(release_year) else str(int(release_year))
    genres = ", ".join(genre_list) if genre_list is not None and len(genre_list) else "unknown genre"
    tags = ", ".join(top_tags) if top_tags is not None and len(top_tags) else ""
    head = (f"{title} ({year})" if year else str(title)) if variant == "full" else (year or "unknown year")
    return " | ".join(p for p in [head, genres, tags] if p)


def item_texts(split: str, variant: str, sample: bool = False) -> pd.DataFrame:
    """One text per movie, in items.parquet idx order."""
    cfg = load_data_cfg(sample=sample)
    t1, t2 = cfg.cutoffs()
    cut = t1 if split == "val" else t2
    items = pd.read_parquet(cfg.processed_dir / "model" / split / "items.parquet", columns=["idx", "movieId"])
    movies = pd.read_parquet(
        cfg.parquet_dir / "movies", columns=["movieId", "title_clean", "release_year", "genre_list"]
    )
    feats = pd.read_parquet(cfg.processed_dir / "features" / f"cutoff={cut}" / "items", columns=["movieId", "top_tags"])
    df = items.merge(movies, on="movieId", how="left").merge(feats, on="movieId", how="left")
    assert len(df) == len(items) and (df.idx.values == np.arange(len(df))).all()

    df["text"] = [make_text(r.title_clean, r.release_year, r.genre_list, r.top_tags, variant) for r in df.itertuples()]
    return df[["idx", "movieId", "text"]]


def key(text: str) -> str:
    return hashlib.sha1(f"{MODEL}\n{text}".encode()).hexdigest()


def load_cache(d: Path) -> dict[str, np.ndarray]:
    cache = {}
    for f in sorted(d.glob("chunk_*.parquet")):
        c = pd.read_parquet(f)
        cache.update(zip(c.key, c.vec, strict=True))
    return cache


def post_embed(client: httpx.Client, part: list[str], attempts: int = 6) -> list[list[float]]:
    """Ollama intermittently answers 400 ("dial tcp ...: connection refused" to its own runner) on a batch that
    succeeds when repeated (T31). Retry with exponential backoff; vectors are deterministic, so a retry is safe."""
    for a in range(attempts):
        r = client.post("/api/embed", json={"model": MODEL, "input": part, "truncate": True})
        if r.status_code == 200:
            return r.json()["embeddings"]
        if a == attempts - 1:
            raise RuntimeError(f"embed failed after {attempts} attempts: {r.status_code} {r.text[:300]}")
        time.sleep(0.5 * 2**a)
    raise AssertionError("unreachable")


def embed_missing(texts: list[str], cache_dir: Path, batch: int = 32, chunk: int = 8192) -> dict[str, np.ndarray]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache = load_cache(cache_dir)
    todo = sorted({t for t in texts if key(t) not in cache})
    print(json.dumps({"cached": len(cache), "to_embed": len(todo)}))
    client = httpx.Client(base_url=OLLAMA, timeout=600)
    buf_k, buf_v, t0, done = [], [], time.time(), 0
    n_chunks = len(list(cache_dir.glob("chunk_*.parquet")))
    for i in range(0, len(todo), batch):
        part = todo[i : i + batch]
        vecs = post_embed(client, part)
        assert len(vecs) == len(part)
        for t, v in zip(part, vecs, strict=True):
            k, a = key(t), np.asarray(v, dtype=np.float16)
            cache[k] = a
            buf_k.append(k)
            buf_v.append(a)
        done += len(part)
        if len(buf_k) >= chunk or done == len(todo):  # flush: a crash loses at most one chunk
            pd.DataFrame({"key": buf_k, "vec": buf_v}).to_parquet(cache_dir / f"chunk_{n_chunks:05d}.parquet")
            n_chunks += 1
            buf_k, buf_v = [], []
            print(json.dumps({"embedded": done, "of": len(todo), "per_s": round(done / (time.time() - t0), 1)}))
    return cache


def build(split: str, variant: str, sample: bool = False) -> Path:
    cfg = load_data_cfg(sample=sample)
    df = item_texts(split, variant, sample)
    cache = embed_missing(df.text.tolist(), cfg.processed_dir.parent / "llm" / "emb_cache")
    E = np.stack([cache[key(t)] for t in df.text]).astype(np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True).clip(min=1e-12)
    out = cfg.processed_dir / "model" / split
    np.save(out / f"llm_{variant}.npy", E)
    df.to_parquet(out / f"llm_{variant}_texts.parquet", index=False)
    print(
        json.dumps(
            {"split": split, "variant": variant, "shape": list(E.shape), "model": MODEL, "example": df.text.iloc[0]}
        )
    )
    return out / f"llm_{variant}.npy"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--variant", choices=["full", "masked"], default="full")
    ap.add_argument("--sample", action="store_true")
    args = ap.parse_args()
    build(args.split, args.variant, args.sample)


if __name__ == "__main__":
    main()
