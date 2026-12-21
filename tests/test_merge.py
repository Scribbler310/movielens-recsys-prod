"""Rank-percentile merge (docs/DECISIONS.md D3.3), checked by hand on tiny lists."""

import pytest

torch = pytest.importorskip("torch")
from src.models.cold import merge  # noqa: E402


def lists(warm, cold):
    return torch.tensor([warm]), torch.tensor([cold])


def test_w0_keeps_warm_order_first():
    w, c = lists([5, 6, 7, 8], [1, 2, 3, 4])
    top = merge(w, c, 0.0, n_items=10, out_k=4)[0].tolist()
    assert top == [5, 6, 7, 8]


def test_w1_interleaves_with_ties_to_warm():
    # K = 4, percentiles 1, .75, .5, .25 in both lists; equal percentile -> warm first
    w, c = lists([5, 6, 7, 8], [1, 2, 3, 4])
    assert merge(w, c, 1.0, n_items=10, out_k=8)[0].tolist() == [5, 1, 6, 2, 7, 3, 8, 4]


def test_cold_needs_weight_above_threshold():
    # cold rank 0 at w=0.8 scores 0.8: above warm rank 1 (0.75)? no, 0.8 > 0.75 yes -> slots after warm rank 0
    w, c = lists([5, 6, 7, 8], [1, 2, 3, 4])
    assert merge(w, c, 0.8, n_items=10, out_k=3)[0].tolist() == [5, 1, 6]
    # at w=0.7 the best cold item (0.7) falls below warm rank 1 (0.75)
    assert merge(w, c, 0.7, n_items=10, out_k=3)[0].tolist() == [5, 6, 1]


def test_item_in_both_lists_takes_its_best_score_once():
    w, c = lists([5, 6, 7, 8], [8, 2, 3, 4])  # item 8: warm rank 3 (0.25), cold rank 0 (1.0 * w)
    top = merge(w, c, 1.0, n_items=10, out_k=8)[0].tolist()
    assert top[:3] == [5, 8, 6] and top.count(8) == 1


def test_padding_is_ignored():
    w, c = lists([5, 6, -1, -1], [1, -1, -1, -1])
    top = merge(w, c, 1.0, n_items=10, out_k=3)[0].tolist()
    assert top == [5, 1, 6]
