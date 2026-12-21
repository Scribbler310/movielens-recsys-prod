"""Hand-computed checks for the ranking metrics."""

import numpy as np
import pandas as pd
import torch

from src.models.eval import _ndcg, _per_user, evaluate


def test_recall_and_ndcg_by_hand():
    top = np.array([[5, 1, 9, 2]])
    targets = [np.array([1, 2, 7])]
    # hits at ranks 2 and 4 (1-based) among top 4; min(4, 3) = 3
    assert _per_user(top, targets, None, 4)[0] == 2 / 3
    assert _per_user(top, targets, None, 2)[0] == 1 / 2
    dcg = 1 / np.log2(3) + 1 / np.log2(5)
    idcg = 1 + 1 / np.log2(3) + 1 / np.log2(4)
    assert np.isclose(_ndcg(top, targets, k=4)[0], dcg / idcg)


def test_seen_and_unavailable_items_are_excluded():
    """Item 0 scores highest but is seen; item 1 is next but did not exist at tau. Neither may rank."""
    items = pd.DataFrame(
        {
            "first_ts_all": [0, 100, 0, 0],
            "is_head": [True, True, False, False],
            "item_cohort": ["established", "new", "established", "established"],
        }
    )
    ev = pd.DataFrame(
        {
            "userId": [1],
            "user_cohort": ["new"],
            "tau": [50],
            "seen": [np.array([0], dtype=np.int32)],
            "targets": [np.array([2, 3], dtype=np.int32)],
        }
    )

    def score_fn(b):
        return torch.tensor([[10.0, 9.0, 1.0, 0.5]])

    summ, per = evaluate(score_fn, ev, items, device="cpu", topk=2)
    assert per["recall@10"].iloc[0] == 1.0  # top 2 = items 2, 3
    assert summ["all"]["recall@10"]["mean"] == 1.0


def test_masking_does_not_modify_the_models_scores():
    """Regression for T22: a score_fn returning an expanded view must not be corrupted by masking."""
    items = pd.DataFrame(
        {"first_ts_all": [0, 0, 0], "is_head": [True, False, False], "item_cohort": ["established"] * 3}
    )
    ev = pd.DataFrame(
        {
            "userId": [1, 2],
            "user_cohort": ["new", "new"],
            "tau": [5, 5],
            "seen": [np.array([0], dtype=np.int32), np.array([1], dtype=np.int32)],
            "targets": [np.array([1], dtype=np.int32), np.array([0], dtype=np.int32)],
        }
    )
    pop = torch.tensor([3.0, 2.0, 1.0])
    _, per = evaluate(lambda b: pop.expand(len(b), 3), ev, items, device="cpu", topk=1)
    assert torch.equal(pop, torch.tensor([3.0, 2.0, 1.0]))
    assert per["recall@10"].tolist() == [1.0, 1.0]
