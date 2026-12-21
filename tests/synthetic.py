"""Small synthetic dataset in MovieLens 25M's CSV format (MovieLens itself may not be redistributed,
so CI and tests use this). It deliberately includes the cases the leakage tests must catch:
tags written after each cutoff, movies first rated after t1, users seen only in val or test."""

import csv
import random
from datetime import UTC, datetime
from pathlib import Path

GENRES = ["Action", "Comedy", "Drama", "Horror", "Sci-Fi", "Romance", "Thriller", "Animation"]


def ts(y: int, m: int, d: int) -> int:
    return int(datetime(y, m, d, tzinfo=UTC).timestamp())


def write_synthetic(raw: Path, n_users: int = 300, n_movies: int = 200, seed: int = 0) -> None:
    rng = random.Random(seed)
    raw.mkdir(parents=True, exist_ok=True)
    lo, hi = ts(2012, 1, 1), ts(2019, 11, 21)
    # movies 1..150 can appear from 2012; 151..200 only after 2017-01-01 (new after t1=2016-07-01)
    release = {m: (lo if m <= 150 else ts(2017, 1, 1)) for m in range(1, n_movies + 1)}
    with open(raw / "movies.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["movieId", "title", "genres"])
        for m in range(1, n_movies + 1):
            g = "|".join(rng.sample(GENRES, rng.randint(1, 3))) if m % 37 else "(no genres listed)"
            w.writerow([m, f"Movie, The {m} ({2000 + m % 20})", g])
    with open(raw / "links.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["movieId", "imdbId", "tmdbId"])
        for m in range(1, n_movies + 1):
            w.writerow([m, f"{m:07d}", m])
    seen = set()
    with open(raw / "ratings.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["userId", "movieId", "rating", "timestamp"])
        for u in range(1, n_users + 1):
            start = rng.randint(lo, hi - 86400 * 30)
            end = min(hi, start + rng.randint(1, 900) * 86400)
            for _ in range(rng.randint(5, 60)):
                t = rng.randint(start, end)
                m = rng.randint(1, n_movies)
                if t < release[m] or (u, m) in seen:
                    continue
                seen.add((u, m))
                w.writerow([u, m, rng.choice([1.0, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]), t])
    with open(raw / "tags.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["userId", "movieId", "tag", "timestamp"])
        for _ in range(1500):
            w.writerow(
                [
                    rng.randint(1, n_users),
                    rng.randint(1, n_movies),
                    rng.choice(["funny", "Dark", "twist ending", "classic", "slow"]),
                    rng.randint(lo, hi),
                ]
            )
    with open(raw / "genome-tags.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["tagId", "tag"])
        for t in range(1, 9):
            w.writerow([t, f"gtag{t}"])
    with open(raw / "genome-scores.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["movieId", "tagId", "relevance"])
        for m in range(1, 61):
            for t in range(1, 9):
                w.writerow([m, t, round(rng.random(), 4)])
