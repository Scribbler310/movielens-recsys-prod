"""Two-tower retrieval model with a history-based user tower (no user-ID embedding).

    python -m src.models.two_tower --loss corrected_logq --seed 0
    python -m src.models.two_tower --loss none --use-genome true

User tower: mean of the embeddings of the user's last <= 50 positive items (newest first), plus
log(1 + history length), through a 2-layer MLP, L2-normalized. Works for users never seen in training,
which matters here: 86-90% of evaluated users have no training history (docs/DECISIONS.md D1.6).
Item tower: item-ID embedding (+ optional tag-genome projection, gated by has_genome), 2-layer MLP,
L2-normalized. Items with no training positives have untrained ID embeddings; at evaluation their
embedding is zeroed, so they share one "unknown item" vector (plus genome, if enabled) instead of noise.

Training examples: every training positive that has at least one earlier positive by the same user; its
history is the up-to-50 earlier positives. Loss: in-batch sampled softmax (src/models/losses.py).
After each epoch a fixed subset of validation users is scored, to watch for overfitting.
"""

import argparse
import json
import math
import time
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from src.config import TwoTowerCfg, load_data_cfg, load_two_tower_cfg
from src.models import tracking
from src.models.eval import evaluate
from src.models.losses import inbatch_loss

DEV = "cuda" if torch.cuda.is_available() else "cpu"


class TwoTower(nn.Module):
    def __init__(
        self,
        n_items: int,
        cfg: TwoTowerCfg,
        genome: torch.Tensor | None,
        has_genome: torch.Tensor,
        llm: torch.Tensor | None = None,
    ):
        super().__init__()
        d, h = cfg.dim, cfg.hidden
        self.content = llm is not None
        if self.content:
            # content tower (D3.2b): no item-ID embedding; an item is a learned projection of its frozen LLM
            # vector, so any movie with text (including never-rated ones) gets a meaningful representation
            self.register_buffer("llm", llm, persistent=False)  # frozen, rebuilt from llm_<variant>.npy
            self.llm_proj = nn.Linear(llm.shape[1], d)
            self.item_emb = self.hist_emb = self._project
        else:
            self.item_emb = nn.Embedding(n_items, d)
            nn.init.normal_(self.item_emb.weight, std=0.05)
            # shared_emb: the user tower pools the same item embeddings the item tower uses (one space, as in
            # ALS fold-in); otherwise history items get their own table
            self.hist_emb = self.item_emb if cfg.shared_emb else nn.Embedding(n_items, d)
            if not cfg.shared_emb:
                nn.init.normal_(self.hist_emb.weight, std=0.05)
        # pooling weights over history positions (newest first): uniform, or exponential decay
        L = cfg.history_len
        w = torch.ones(L) if cfg.pooling == "mean" else torch.exp(-torch.arange(L) / cfg.recency_scale)
        self.register_buffer("pos_w", w)
        self.user_mlp = nn.Sequential(nn.Linear(d + 1, h), nn.ReLU(), nn.Linear(h, d))
        self.item_mlp = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Linear(h, d))
        self.register_buffer("has_genome", has_genome.float())
        if genome is not None:
            self.register_buffer("genome", genome)
            self.genome_proj = nn.Linear(genome.shape[1], d)
        else:
            self.genome = None

    def _project(self, ids: torch.Tensor) -> torch.Tensor:
        return self.llm_proj(self.llm[ids])

    def user(self, hist: torch.Tensor) -> torch.Tensor:  # hist [B, L], -1 = padding
        valid = (hist >= 0).float()
        wts = valid * self.pos_w[None, : hist.shape[1]]
        e = self.hist_emb(hist.clamp(min=0)) * wts[..., None]
        n = valid.sum(1, keepdim=True)
        pooled = e.sum(1) / wts.sum(1, keepdim=True).clamp(min=1e-6)
        x = torch.cat([pooled, torch.log1p(n) / math.log(51.0)], 1)
        return F.normalize(self.user_mlp(x), dim=-1)

    def item(self, ids: torch.Tensor, id_emb: torch.Tensor | None = None) -> torch.Tensor:
        x = self.item_emb(ids) if id_emb is None else id_emb[ids]
        if self.genome is not None:
            x = x + self.genome_proj(self.genome[ids]) * self.has_genome[ids, None]
        return F.normalize(self.item_mlp(x), dim=-1)


def load_genome(cfg, items: pd.DataFrame) -> torch.Tensor:
    g = pd.read_parquet(cfg.processed_dir / "genome")
    mat = np.zeros((len(items), len(g.genome.iloc[0])), np.float32)
    idx = pd.Series(items.idx.values, index=items.movieId.values).loc[g.movieId].values
    mat[idx] = np.stack(g.genome.values)
    return torch.tensor(mat)


class Batches:
    """Training examples from the CSR positives: (history [B, L] newest first, target [B])."""

    def __init__(self, npz: Path, L: int, device: str):
        z = np.load(npz)
        ptr, items = z["user_ptr"], z["items"]
        lengths = np.diff(ptr)
        start = np.repeat(ptr[:-1], lengths)
        pos = np.arange(len(items))
        self.ex = torch.tensor(pos[pos > start], device=device)  # positions with >= 1 earlier positive
        self.start = torch.tensor(start, device=device)
        self.items = torch.tensor(items.astype(np.int64), device=device)
        self.offsets = torch.arange(1, L + 1, device=device)
        self.n = len(self.ex)

    def epoch(self, batch_size: int, gen: torch.Generator):
        perm = self.ex[torch.randperm(self.n, generator=gen, device="cpu").to(self.ex.device)]
        for s in range(0, self.n - batch_size + 1, batch_size):  # drop the ragged last batch
            p = perm[s : s + batch_size]
            hp = p[:, None] - self.offsets[None, :]  # earlier positions, newest first
            ok = hp >= self.start[p][:, None]
            hist = torch.where(ok, self.items[hp.clamp(min=0)], torch.full_like(hp, -1))
            yield hist, self.items[p]


def item_matrix(model: TwoTower, items: pd.DataFrame) -> torch.Tensor:
    """All item vectors [n_items, d], unit norm. ID model: untrained rows (no train positives) are zeroed."""
    with torch.no_grad():
        dev = model.pos_w.device
        ids = torch.arange(len(items), device=dev)
        if model.content:
            return model.item(ids)
        emb = model.item_emb.weight.detach().clone()
        emb[torch.tensor(items.n_train_pos.values == 0, device=dev)] = 0.0
        return model.item(ids, id_emb=emb)


def score_fn_factory(model: TwoTower, items: pd.DataFrame, L: int):
    V = item_matrix(model, items)

    def score(b: pd.DataFrame) -> torch.Tensor:
        H = np.full((len(b), L), -1, np.int64)
        for i, h in enumerate(b.history.values):
            H[i, : len(h)] = h
        with torch.no_grad():
            return model.user(torch.as_tensor(H, device=V.device)) @ V.T

    return score


def run(cfg: TwoTowerCfg, name: str | None = None) -> dict:
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    dcfg = load_data_cfg()
    d = dcfg.processed_dir / "model" / cfg.split
    items = pd.read_parquet(d / "items.parquet")
    ev = pd.read_parquet(d / "eval.parquet")
    genome = load_genome(dcfg, items).to(DEV) if cfg.use_genome else None
    llm = torch.tensor(np.load(d / f"llm_{cfg.llm_variant}.npy"), device=DEV) if cfg.item_features == "llm" else None
    model = TwoTower(len(items), cfg, genome, torch.tensor(items.has_genome.values), llm).to(DEV)
    data = Batches(d / "train.npz", cfg.history_len, DEV)
    counts = torch.tensor(items.n_train_pos.values, dtype=torch.float32, device=DEV)
    log_count = torch.log(counts.clamp(min=1e-30))
    log_total = math.log(counts.sum().item())
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    gen = torch.Generator().manual_seed(cfg.seed)
    monitor = ev.sample(min(cfg.monitor_users, len(ev)), random_state=0) if cfg.monitor_users else None
    name = name or f"two_tower_{cfg.loss}{'_genome' if cfg.use_genome else ''}_s{cfg.seed}"

    tracking.setup()
    with mlflow.start_run(run_name=f"{name}-{cfg.split}"):
        mlflow.log_params({**cfg.model_dump(), "train_examples": data.n, "model": name})
        step, t0 = 0, time.time()
        for ep in range(cfg.epochs):
            model.train()
            tot, nb = 0.0, 0
            for hist, tgt in data.epoch(cfg.batch_size, gen):
                loss = inbatch_loss(
                    model.user(hist), model.item(tgt), tgt, log_count, log_total, cfg.loss, cfg.temperature
                )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                tot += loss.item()
                nb += 1
                step += 1
            mlflow.log_metric("train_loss", tot / nb, step=ep)
            msg = {"epoch": ep, "train_loss": round(tot / nb, 4), "minutes": round((time.time() - t0) / 60, 1)}
            if monitor is not None:
                model.eval()
                s, _ = evaluate(score_fn_factory(model, items, cfg.history_len), monitor, items)
                msg["monitor_recall@10"] = s["all"]["recall@10"]["mean"]
                mlflow.log_metric("monitor_recall_at_10", msg["monitor_recall@10"], step=ep)
            print(json.dumps(msg), flush=True)
        model.eval()
        summ, per = evaluate(score_fn_factory(model, items, cfg.history_len), ev, items)
        mlflow.log_metrics(tracking.flat(summ))
        train_minutes = round((time.time() - t0) / 60, 1)
        mlflow.log_metric("train_minutes", train_minutes)
        out = Path("data/models/two_tower")
        out.mkdir(parents=True, exist_ok=True)
        torch.save({"cfg": cfg.model_dump(), "state": model.state_dict()}, out / f"{name}-{cfg.split}.pt")
    tracking.log_result(name, cfg.split, {**cfg.model_dump(), "train_minutes": train_minutes}, summ, per)
    return summ


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/train_two_tower.yaml")
    for k in [
        "split",
        "loss",
        "temperature",
        "dim",
        "hidden",
        "batch_size",
        "epochs",
        "lr",
        "seed",
        "use_genome",
        "weight_decay",
        "shared_emb",
        "pooling",
        "recency_scale",
        "item_features",
        "llm_variant",
    ]:
        ap.add_argument(
            f"--{k.replace('_', '-')}",
            dest=k,
            default=None,
            type=(lambda s: s.lower() == "true")
            if k in {"use_genome", "shared_emb"}
            else (
                int
                if k in {"dim", "hidden", "batch_size", "epochs", "seed"}
                else float
                if k in {"temperature", "lr", "weight_decay", "recency_scale"}
                else str
            ),
        )
    ap.add_argument("--name")
    args = vars(ap.parse_args())
    name = args.pop("name")
    cfg = load_two_tower_cfg(args.pop("config"), **args)
    s = run(cfg, name)
    print(
        json.dumps(
            {
                "recall@10": s["all"]["recall@10"],
                "warm": s["warm"]["recall@10"]["mean"],
                "new": s["new"]["recall@10"]["mean"],
                "coverage@10": s["coverage@10"],
            }
        )
    )


if __name__ == "__main__":
    main()
