"""In-batch sampled softmax with three logQ variants (docs/DECISIONS.md D2.4).

Negatives for row i are the batch's unique positive items, minus any equal to row i's own positive
(an "accidental hit"); this follows the authors' code for arXiv:2507.09331 (in-batch pool deduplicated,
positive masked by item id). f = <u, v> / temperature.

none            L = -f(u,p) + log( e^f(u,p) + sum_j e^f(u,d_j) )
standard_logq   L = -f(u,p) + log( e^f(u,p) + sum_j e^(f(u,d_j) - log Q(d_j)) )
                (positive not corrected and kept in the denominator: the paper's Sec. 3.2 form and the
                 authors' `train_in_batch_logq_old.py`)
corrected_logq  L = -w * [ f(u,p) - log sum_j e^(f(u,d_j) - log Q'(d_j)) ]
                Q'(d) = count(d) / (N - count(p))    (proposal that excludes the positive; per example)
                w = stopgrad(1 - P), P = e^f(u,p) / ( e^f(u,p) + (1/n) sum_j e^(f(u,d_j) - log Q'(d_j)) )
                n = number of unmasked negatives for the row (counted after masking, as in the authors'
                `train_in_batch_logq_new.py`); the positive is NOT in the denominator.
Q(d) = count(d) / N, with count = positives of d in the training window and N their total.
Computed with logsumexp for stability (the reference code uses exp/clamp/log).
"""

import torch
import torch.nn.functional as F

LOSS_TYPES = ("none", "standard_logq", "corrected_logq")


def inbatch_loss(
    u: torch.Tensor,  # [B, d] user vectors (normalized)
    v: torch.Tensor,  # [B, d] item vectors of each row's positive (normalized)
    pos_ids: torch.Tensor,  # [B] item ids of the positives
    log_count: torch.Tensor,  # [n_items] log count(d) in the training stream
    log_total: float,  # log N
    loss_type: str,
    temperature: float,
) -> torch.Tensor:
    if loss_type not in LOSS_TYPES:
        raise ValueError(loss_type)
    uniq, first = _unique_first(pos_ids)
    vneg = v[first]  # [M, d] one vector per unique item in the batch
    f_pos = (u * v).sum(-1) / temperature  # [B]
    f_neg = u @ vneg.T / temperature  # [B, M]
    hit = pos_ids[:, None] == uniq[None, :]  # accidental hits, including the row's own positive
    neg_inf = torch.finfo(f_neg.dtype).min

    if loss_type == "none":
        s = f_neg.masked_fill(hit, neg_inf)
        return (-f_pos + torch.logsumexp(torch.cat([f_pos[:, None], s], 1), 1)).mean()

    log_q = log_count[uniq] - log_total  # [M]
    if loss_type == "standard_logq":
        s = (f_neg - log_q[None, :]).masked_fill(hit, neg_inf)
        return (-f_pos + torch.logsumexp(torch.cat([f_pos[:, None], s], 1), 1)).mean()

    # corrected: log Q'(d) = log count(d) - log(N - count(p)) for row i's positive p
    log_rest = torch.log(torch.exp(torch.tensor(log_total, device=u.device)) - torch.exp(log_count[pos_ids]))
    log_qp = log_count[uniq][None, :] - log_rest[:, None]  # [B, M]
    s = (f_neg - log_qp).masked_fill(hit, neg_inf)
    lse = torch.logsumexp(s, 1)
    n_eff = (~hit).sum(1).clamp(min=1).to(u.dtype)
    with torch.no_grad():
        # 1 - P = sigmoid( logsumexp(s) - log n - f_pos )
        w = torch.sigmoid(lse - torch.log(n_eff) - f_pos)
    return (w * (-f_pos + lse)).mean()


def _unique_first(ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Unique ids and the index of each one's first occurrence."""
    uniq, inv = torch.unique(ids, return_inverse=True)
    first = torch.full((len(uniq),), len(ids), device=ids.device, dtype=torch.long)
    first.scatter_reduce_(0, inv, torch.arange(len(ids), device=ids.device), reduce="amin")
    return uniq, first


def _reference_corrected(u, v, pos_ids, counts, temperature):
    """Direct transcription of the authors' corrected loss (exp/clamp/log, float64), for the unit test."""
    uniq, first = _unique_first(pos_ids)
    pos = ((u * v).sum(-1) / temperature).double()[:, None]
    neg = (u @ v[first].T / temperature).double()
    mask = pos_ids[:, None] != uniq[None, :]
    neg = neg.masked_fill(~mask, -torch.inf)
    corr = torch.clamp(counts[uniq][None, :] / (counts.sum() - counts[pos_ids][:, None]), min=1e-10)
    nc = neg - torch.log(corr)
    loss = -torch.log(
        torch.clamp(torch.exp(pos.reshape(-1)) / torch.clamp(torch.exp(nc).sum(-1), min=1e-10), min=1e-10)
    )
    nc2 = neg - torch.log(corr) - torch.log(torch.clamp(mask.sum(-1)[:, None].double(), min=1e-10))
    prob = F.softmax(torch.cat([pos, nc2], 1), -1)[:, 0]
    return (loss * (1.0 - prob).detach()).mean()
