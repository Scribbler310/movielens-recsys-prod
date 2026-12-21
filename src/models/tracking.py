"""Run logging: MLflow (local SQLite store under data/mlflow) plus a small JSON summary in reports/phase2
(committed) and per-user metrics in data/results (for paired comparisons between models)."""

import json
from pathlib import Path

import mlflow
import pandas as pd

MLFLOW_DIR = Path("data/mlflow")


def setup(experiment: str = "phase2") -> None:
    MLFLOW_DIR.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{(MLFLOW_DIR / 'mlflow.db').as_posix()}")
    if mlflow.get_experiment_by_name(experiment) is None:
        mlflow.create_experiment(experiment, artifact_location=(MLFLOW_DIR / "artifacts").resolve().as_uri())
    mlflow.set_experiment(experiment)


def flat(summary: dict) -> dict:
    out = {"coverage_at_10": summary["coverage@10"]}
    for cohort in ["all", "warm", "new"]:
        for k, v in summary.get(cohort, {}).items():
            if isinstance(v, dict):
                out[f"{cohort}.{k.replace('@', '_at_')}"] = v["mean"]
    return out


def log_result(name: str, split: str, params: dict, summary: dict, per: pd.DataFrame, phase: str = "phase2") -> None:
    setup()
    with mlflow.start_run(run_name=f"{name}-{split}"):
        mlflow.log_params({**params, "split": split, "model": name})
        mlflow.log_metrics(flat(summary))
        rep = Path("reports") / phase / split
        rep.mkdir(parents=True, exist_ok=True)
        (rep / f"{name}.json").write_text(json.dumps({"model": name, "params": params, **summary}, indent=2))
        mlflow.log_artifact(str(rep / f"{name}.json"))
    res = Path("data/results") / split
    res.mkdir(parents=True, exist_ok=True)
    per.to_parquet(res / f"{name}.parquet", index=False)
