"""Spark pipeline fixture. By default it builds the synthetic dataset in a temp folder and runs
ingest -> splits -> features -> stats on it. With RECSYS_REAL=1 the same tests read the real
processed data from configs/data.yaml instead (run locally, inside the Spark container)."""

import os
from pathlib import Path

import pytest
import yaml


@pytest.fixture(scope="session")
def pipeline(tmp_path_factory):
    pytest.importorskip("pyspark")
    from src.config import load_data_cfg

    if os.environ.get("RECSYS_REAL") == "1":
        return load_data_cfg("configs/data.yaml")
    from src.data import features_spark, ingest_spark, splits, stats
    from tests.synthetic import write_synthetic

    root = tmp_path_factory.mktemp("synth")
    write_synthetic(root / "raw")
    cfg = yaml.safe_load(Path("configs/data.yaml").read_text(encoding="utf-8"))
    cfg.update(raw_dir=str(root / "raw"), out_dir=str(root / "out"))
    cfg_path = root / "data.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    c = ["--config", str(cfg_path)]
    ingest_spark.main(c)
    splits.main(c)
    features_spark.main(c + ["--cutoff", "t1"])
    features_spark.main(c + ["--cutoff", "t2"])
    stats.main(c)
    return load_data_cfg(cfg_path)


@pytest.fixture(scope="session")
def spark():
    pytest.importorskip("pyspark")
    from src.data.spark import get_spark

    return get_spark("tests")
