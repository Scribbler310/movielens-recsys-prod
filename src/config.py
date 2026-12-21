"""Typed configs: YAML files validated with Pydantic, so a typo fails loudly at startup."""

from datetime import date
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, model_validator


class SampleCfg(BaseModel):
    user_percent: int = Field(ge=1, le=100)


class DataCfg(BaseModel):
    raw_dir: Path
    out_dir: Path
    positive_threshold: float = Field(ge=0.5, le=5.0)
    warm_min_train_positives: int = Field(ge=1)
    sparse_item_max_train_ratings: int = Field(ge=1)
    history_len: int = Field(ge=1)
    top_tags_k: int = Field(ge=1)
    t1: date | None = None
    t2: date | None = None
    sample: SampleCfg
    is_sample: bool = False

    @model_validator(mode="after")
    def _order(self) -> "DataCfg":
        if self.t1 and self.t2 and not self.t1 < self.t2:
            raise ValueError("t1 must be before t2")
        return self

    @property
    def parquet_dir(self) -> Path:
        return self.out_dir / "parquet"

    @property
    def processed_dir(self) -> Path:
        return self.out_dir / "processed"

    def cutoffs(self) -> tuple[date, date]:
        if not (self.t1 and self.t2):
            raise SystemExit("t1/t2 not set in configs/data.yaml: run `python -m src.data.splits --propose` first")
        return self.t1, self.t2


def load_data_cfg(path: str | Path = "configs/data.yaml", sample: bool = False) -> DataCfg:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    cfg = DataCfg(**raw)
    if sample:
        cfg = cfg.model_copy(update={"out_dir": Path("data/sample"), "is_sample": True})
    return cfg


class TwoTowerCfg(BaseModel):
    split: str = Field(pattern="^(val|test)$")
    loss: str = Field(pattern="^(none|standard_logq|corrected_logq)$")
    temperature: float = Field(gt=0)
    dim: int = Field(ge=8)
    hidden: int = Field(ge=8)
    batch_size: int = Field(ge=2)
    epochs: int = Field(ge=1)
    lr: float = Field(gt=0)
    weight_decay: float = Field(ge=0)
    history_len: int = Field(ge=1)
    use_genome: bool
    shared_emb: bool = False
    pooling: str = Field(default="mean", pattern="^(mean|recency)$")
    recency_scale: float = Field(default=10.0, gt=0)
    item_features: str = Field(default="id", pattern="^(id|llm)$")  # llm: content tower (Phase 3, D3.2b)
    llm_variant: str = Field(default="full", pattern="^(full|masked)$")
    seed: int
    monitor_users: int = Field(ge=0)


def load_two_tower_cfg(path: str | Path = "configs/train_two_tower.yaml", **overrides) -> TwoTowerCfg:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    raw.update({k: v for k, v in overrides.items() if v is not None})
    return TwoTowerCfg(**raw)
