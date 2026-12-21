"""Checks on the half-and-half evaluation sets (docs/DECISIONS.md D2.1). Run on the real data when built;
skipped otherwise (the data is not redistributable)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import load_data_cfg

ROOT = load_data_cfg().processed_dir / "model"


@pytest.fixture(scope="module", params=["val", "test"])
def built(request):
    d = ROOT / request.param
    if not (d / "eval.parquet").exists():
        pytest.skip(f"{d} not built")
    return request.param, pd.read_parquet(d / "eval.parquet"), pd.read_parquet(d / "items.parquet")


def _window(split):
    cfg = load_data_cfg()
    w = pd.read_parquet(
        cfg.processed_dir / "ratings_split" / f"split={split}", columns=["userId", "movieId", "timestamp"]
    )
    return w


def test_targets_never_in_seen_or_history(built):
    _, ev, _ = built
    for t, m, h in zip(ev.targets, ev["seen"], ev.history, strict=True):
        assert not set(t) & set(m)
        assert not set(t) & set(h)


def test_history_is_in_seen(built):
    """Every history item was rated by tau, so it must be excluded from candidates."""
    _, ev, _ = built
    assert all(set(h) <= set(m) for h, m in zip(ev.history, ev["seen"], strict=True))


def test_targets_exist_at_tau(built):
    _, ev, items = built
    first = items.first_ts_all.values
    assert all((first[t] <= tau).all() for t, tau in zip(ev.targets, ev.tau, strict=True))


def test_target_ratings_come_after_history(built):
    """Each target was rated at or after tau (ties at tau are split by movieId order), never before."""
    split, ev, items = built
    w = _window(split)
    mid = items.set_index("idx").movieId
    ts = w.set_index(["userId", "movieId"]).timestamp
    sample = ev.sample(min(500, len(ev)), random_state=0)
    for u, t, tau in zip(sample.userId, sample.targets, sample.tau, strict=True):
        assert (ts.loc[[(u, m) for m in mid.loc[t].values]].values >= tau).all()


def test_split_is_half_and_half(built):
    _, ev, _ = built
    assert (ev.n_hist_window >= 1).all()
    assert (ev.n_hist_window == ev.split_rank + 1).all()
    assert np.isin(ev.user_cohort.unique(), ["warm", "light", "new"]).all()
    assert Path(ROOT).exists()


def test_user_cohort_matches_split_training_data(built):
    """T29 regression: cohorts are relative to the data the split's models train on (everything before its
    cutoff). A 'new' user has no training positives; a 'warm' user has at least warm_min_train_positives."""
    split, ev, _ = built
    tr = np.load(ROOT / split / "train.npz")
    n_pos = pd.Series(np.diff(tr["user_ptr"]), index=tr["users"])
    got = n_pos.reindex(ev.userId).fillna(0).values
    assert (got[ev.user_cohort.values == "new"] == 0).all()
    assert (got[ev.user_cohort.values == "warm"] >= load_data_cfg().warm_min_train_positives).all()
    assert (got[ev.user_cohort.values == "light"] < load_data_cfg().warm_min_train_positives).all()
