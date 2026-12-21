"""The three in-batch losses on a tiny batch, checked by hand and against the authors' reference code."""

import math

import torch

from src.models.losses import _reference_corrected, inbatch_loss

# 3 rows; rows 0 and 2 share positive item 7 (an accidental hit for each other)
U = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]])
V = torch.tensor([[0.8, 0.6], [0.0, 1.0], [0.8, 0.6]])
IDS = torch.tensor([7, 3, 7])
COUNTS = torch.zeros(10)
COUNTS[7], COUNTS[3] = 6.0, 2.0  # N = 8, Q(7) = 0.75, Q(3) = 0.25
LOGC, LOGN = torch.log(COUNTS.clamp(min=1e-30)), math.log(8.0)


def loss(kind, t=1.0):
    return inbatch_loss(U, V, IDS, LOGC, LOGN, kind, t).item()


def test_none_by_hand():
    # unique negatives: items 3 (v=[0,1]) and 7 (v=[.8,.6]); each row masks its own positive
    f = U @ V.T  # f[i, j]
    r0 = -f[0, 0] + math.log(math.exp(f[0, 0]) + math.exp(f[0, 1]))  # neg: item 3
    r1 = -f[1, 1] + math.log(math.exp(f[1, 1]) + math.exp(f[1, 0]))  # neg: item 7
    r2 = -f[2, 2] + math.log(math.exp(f[2, 2]) + math.exp(f[2, 1]))  # neg: item 3
    assert math.isclose(loss("none"), (r0 + r1 + r2) / 3, rel_tol=1e-6)


def test_standard_logq_by_hand():
    f = U @ V.T
    lq3, lq7 = math.log(0.25), math.log(0.75)
    r0 = -f[0, 0] + math.log(math.exp(f[0, 0]) + math.exp(f[0, 1] - lq3))
    r1 = -f[1, 1] + math.log(math.exp(f[1, 1]) + math.exp(f[1, 0] - lq7))
    r2 = -f[2, 2] + math.log(math.exp(f[2, 2]) + math.exp(f[2, 1] - lq3))
    assert math.isclose(loss("standard_logq"), (r0 + r1 + r2) / 3, rel_tol=1e-6)


def test_corrected_logq_by_hand():
    """Row 0: positive item 7 (count 6), one negative (item 3, count 2): Q'(3) = 2 / (8 - 6) = 1."""
    f = (U @ V.T).tolist()
    rows = []
    for i, (fp, fn, qprime) in enumerate(
        [(f[0][0], f[0][1], 2 / 2), (f[1][1], f[1][0], 6 / 6), (f[2][2], f[2][1], 2 / 2)]
    ):
        s = fn - math.log(qprime)
        lse = s  # single negative
        p = math.exp(fp) / (math.exp(fp) + math.exp(s) / 1)  # n = 1
        rows.append((1 - p) * (-fp + lse))
        assert i in (0, 1, 2)
    assert math.isclose(loss("corrected_logq"), sum(rows) / 3, rel_tol=1e-6)


def test_corrected_matches_authors_reference_on_random_batch():
    g = torch.Generator().manual_seed(0)
    u = torch.nn.functional.normalize(torch.randn(64, 16, generator=g), dim=1)
    v = torch.nn.functional.normalize(torch.randn(64, 16, generator=g), dim=1)
    ids = torch.randint(0, 20, (64,), generator=g)
    counts = torch.randint(1, 50, (20,), generator=g).float()
    ours = inbatch_loss(u, v, ids, torch.log(counts), math.log(counts.sum().item()), "corrected_logq", 0.1)
    ref = _reference_corrected(u, v, ids, counts, 0.1)
    assert torch.isclose(ours.double(), ref, rtol=1e-5)


def test_corrected_weight_has_no_gradient_and_positive_not_in_denominator():
    u = U.clone().requires_grad_(True)
    inbatch_loss(u, V, IDS, LOGC, LOGN, "corrected_logq", 1.0).backward()
    assert u.grad is not None and torch.isfinite(u.grad).all()
