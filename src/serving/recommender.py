"""Online recommender: ALS fold-in from a user's recent positives, one trending slot, popularity fallback.

numpy only (no torch, pandas or MLflow), so the API image stays small. The model is a bundle folder written by
src/serving/bundle.py:
  item_factors.npy   [n_items, rank] float32 ALS item factors (zero rows: items ALS never saw in training)
  catalog.json       movie_id, label ("Title (Year)"), genres and n_train_pos per item index
  meta.json          rank, alpha, reg, history_len, cold_max_train_pos, popular (item indices, most popular first)

Fold-in is the user update of implicit ALS with item factors fixed, the same formula the offline evaluation
used for "ALS with fold-in" (src/models/als_eval.py, DECISIONS D2.6):
  x = (Y'Y + alpha * sum_h y_h y_h' + reg * n * I)^-1 (1 + alpha) * sum_h y_h
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class Rec:
    movie_id: int
    title: str
    genres: str
    score: float | None
    source: str  # als | trending | popular | reranker


@dataclass
class Result:
    items: list[Rec]
    strategy: str  # als | als+trending | popular
    history_used: int
    history_unknown: int = 0
    notes: list[str] = field(default_factory=list)


class Recommender:
    def __init__(self, Y: np.ndarray, catalog: dict, meta: dict):
        self.Y = np.ascontiguousarray(Y, dtype=np.float32)
        self.YtY = (self.Y.T @ self.Y).astype(np.float64)
        self.movie_id = np.asarray(catalog["movie_id"], dtype=np.int64)
        self.label = catalog["label"]
        self.genres = catalog["genres"]
        self.n_train_pos = np.asarray(catalog["n_train_pos"], dtype=np.int64)
        self.idx = {int(m): i for i, m in enumerate(self.movie_id)}
        self.meta = meta
        self.alpha, self.reg, self.rank = float(meta["alpha"]), float(meta["reg"]), int(meta["rank"])
        self.history_len = int(meta["history_len"])
        self.cold_max = int(meta["cold_max_train_pos"])
        self.popular = [int(i) for i in meta["popular"]]
        self.scorable = np.abs(self.Y).sum(axis=1) > 0  # ALS has no factor for items unseen in training

    @classmethod
    def load(cls, path: str | Path) -> Recommender:
        p = Path(path)
        return cls(
            np.load(p / "item_factors.npy"),
            json.loads((p / "catalog.json").read_text(encoding="utf-8")),
            json.loads((p / "meta.json").read_text(encoding="utf-8")),
        )

    def to_idx(self, movie_ids: list[int]) -> tuple[list[int], int]:
        known = [self.idx[int(m)] for m in movie_ids if int(m) in self.idx]
        return known, len(movie_ids) - len(known)

    def foldin(self, hist: list[int]) -> np.ndarray:
        """User factor from item indices (newest first; only the first history_len are used)."""
        Yh = self.Y[hist[: self.history_len]].astype(np.float64)
        n = max(len(Yh), 1)
        A = self.YtY + self.alpha * Yh.T @ Yh + self.reg * n * np.eye(self.rank)
        return np.linalg.solve(A, (1 + self.alpha) * Yh.sum(axis=0))

    def scores(self, hist: list[int]) -> np.ndarray:
        return self.Y @ self.foldin(hist).astype(np.float32)

    def rec(self, i: int, score: float | None, source: str) -> Rec:
        return Rec(
            int(self.movie_id[i]),
            self.label[i],
            self.genres[i],
            None if score is None else round(float(score), 4),
            source,
        )

    def recommend(
        self,
        history: list[int],
        k: int = 10,
        trending: list[int] | None = None,
        exclude: list[int] | None = None,
        candidates: int | None = None,
    ) -> Result:
        """history: movieIds of recent positives, newest first. trending: movieIds, most trending first (from
        Redis). exclude: extra movieIds never to return. candidates: return this many ALS items instead of k
        and skip the trending slot (input for the reranker)."""
        hist, unknown = self.to_idx(history)
        excl = set(hist) | set(self.to_idx(exclude or [])[0])
        trend_idx = self.to_idx(trending or [])[0]
        notes = [f"{unknown} history movieIds not in the catalog"] if unknown else []

        if not hist:  # no usable history: recent popularity (the streaming job's trending window), else all-time
            pool = trend_idx if trend_idx else self.popular
            src = "popular"
            if not trend_idx:
                notes.append("no trending window; all-time popularity")
            out = [i for i in pool if i not in excl][:k]
            if len(out) < k:
                out += [i for i in self.popular if i not in excl and i not in out][: k - len(out)]
            return Result([self.rec(i, None, src) for i in out], "popular", 0, unknown, notes)

        s = self.scores(hist)
        s[~self.scorable] = -np.inf
        if excl:
            s[list(excl)] = -np.inf
        n = min(candidates or k, int(np.isfinite(s).sum()))
        top = np.argpartition(-s, n - 1)[:n] if n > 0 else np.array([], dtype=np.int64)
        top = top[np.argsort(-s[top])]
        items = [self.rec(i, s[i], "als") for i in top]
        if candidates:
            return Result(items, "als", len(hist[: self.history_len]), unknown, notes)

        # One trending slot (DECISIONS D3.7, D5.1): the most trending cold movie the user has not seen and ALS did
        # not already pick. ALS never surfaces new or sparse movies; this is what found them in Phase 3.
        chosen = set(int(i) for i in top)
        slot = next(
            (i for i in trend_idx if self.n_train_pos[i] <= self.cold_max and i not in excl and i not in chosen), None
        )
        if slot is None:
            return Result(items, "als", len(hist[: self.history_len]), unknown, notes)
        items = items[: k - 1] + [self.rec(slot, None, "trending")]
        return Result(items, "als+trending", len(hist[: self.history_len]), unknown, notes)
