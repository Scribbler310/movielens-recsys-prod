"""Build, register and export the serving model bundle (DECISIONS D5.1).

    python -m src.serving.bundle build --split test --tag r128_a5_l0.05     # data/serving/<tag>/, logged to MLflow
    python -m src.serving.bundle export --alias production --out data/serving/current
    python -m src.serving.bundle synthetic --out <dir>                       # tiny fake bundle for CI and tests

build: ALS item factors from the Phase 2 run (src/models/als_baseline.py) plus the catalog, written as plain files
the API reads with numpy (src/serving/recommender.py). The same folder is logged to MLflow as a pyfunc model
`movielens-als` (so `mlflow models predict` works on it) and the new version gets the alias `production`.
export: downloads the bundle of a registered version, by alias, for the API container.

The bundle holds MovieLens titles and factors learned from MovieLens ratings. The MovieLens license forbids
redistribution, so bundles stay under data/ (gitignored) and the API image never contains one.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

MODEL_NAME = "movielens-als"
COLD_MAX_TRAIN_POS = 19  # "sparse" items have 1 to 19 train ratings (D3.3); new items 0


def write_bundle(out: Path, Y: np.ndarray, movie_id, label, genres, n_train_pos, meta: dict) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "item_factors.npy", np.asarray(Y, dtype=np.float32))
    cat = {
        "movie_id": [int(m) for m in movie_id],
        "label": list(label),
        "genres": list(genres),
        "n_train_pos": [int(n) for n in n_train_pos],
    }
    (out / "catalog.json").write_text(json.dumps(cat), encoding="utf-8")
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out


def build(split: str, tag: str, out: Path) -> Path:
    import pandas as pd

    from src.config import load_data_cfg
    from src.models.als_eval import factors
    from src.rerank.reranker import Catalog

    cfg = load_data_cfg()
    d = cfg.processed_dir / "model" / split
    items = pd.read_parquet(d / "items.parquet", columns=["idx", "movieId", "n_train_pos"]).sort_values("idx")
    als_meta = json.loads((d / "als" / tag / "meta.json").read_text())
    _, Y = factors(d / "als" / tag / "items", n=len(items))
    cat = Catalog.load(split)
    assert (cat.movie_id == items.movieId.values).all()
    popular = items.sort_values(["n_train_pos", "idx"], ascending=[False, True]).idx.values[:1000]
    meta = {
        "model": "als_foldin",
        "split": split,
        "tag": tag,
        "trained_until": {"val": str(cfg.t1), "test": str(cfg.t2)}[split],
        "rank": als_meta["rank"],
        "alpha": als_meta["alpha"],
        "reg": als_meta["reg"],
        "iters": als_meta["iters"],
        "history_len": cfg.history_len,
        "positive_threshold": cfg.positive_threshold,
        "cold_max_train_pos": COLD_MAX_TRAIN_POS,
        "popular": [int(i) for i in popular],
    }
    return write_bundle(out, Y, items.movieId.values, cat.label, cat.genres, items.n_train_pos.values, meta)


def synthetic(out: Path, n_items: int = 300, rank: int = 8, seed: int = 0) -> Path:
    """Random factors and fake titles; items 250+ have no factors and few train ratings (cold)."""
    rng = np.random.default_rng(seed)
    Y = rng.normal(size=(n_items, rank)).astype(np.float32)
    Y[250:] = 0
    n_pos = np.where(np.arange(n_items) < 250, rng.integers(20, 500, n_items), rng.integers(0, 5, n_items))
    meta = {
        "model": "als_foldin",
        "split": "synthetic",
        "tag": "synthetic",
        "trained_until": "n/a",
        "rank": rank,
        "alpha": 5.0,
        "reg": 0.05,
        "iters": 0,
        "history_len": 50,
        "positive_threshold": 4.0,
        "cold_max_train_pos": COLD_MAX_TRAIN_POS,
        "popular": [int(i) for i in np.argsort(-n_pos, kind="stable")[:100]],
    }
    ids = np.arange(n_items) + 1000
    return write_bundle(out, Y, ids, [f"Movie {m} (2001)" for m in ids], ["Drama"] * n_items, n_pos, meta)


def register(bundle: Path) -> str:
    import mlflow
    import pandas as pd

    from src.models.tracking import setup

    class ALSFoldIn(mlflow.pyfunc.PythonModel):
        """Input: DataFrame with column `history` (movieIds, newest first). Output: top-10 movieIds per row."""

        def load_context(self, context):
            from src.serving.recommender import Recommender

            self.r = Recommender.load(context.artifacts["bundle"])

        def predict(self, context, model_input, params=None):
            return pd.Series([[x.movie_id for x in self.r.recommend(list(h)).items] for h in model_input["history"]])

    setup("serving")
    meta = json.loads((bundle / "meta.json").read_text())
    with mlflow.start_run(run_name=f"bundle_{meta['tag']}") as run:
        mlflow.log_params(
            {k: meta[k] for k in ["split", "tag", "rank", "alpha", "reg", "history_len", "cold_max_train_pos"]}
        )
        info = mlflow.pyfunc.log_model(
            name="model",
            python_model=ALSFoldIn(),
            artifacts={"bundle": str(bundle)},
            code_paths=["src"],
            registered_model_name=MODEL_NAME,
            pip_requirements=["numpy==2.5.5", "pandas==2.3.3"],
        )
    client = mlflow.MlflowClient()
    version = info.registered_model_version
    client.set_registered_model_alias(MODEL_NAME, "production", version)
    print(f"registered {MODEL_NAME} version {version} (run {run.info.run_id}) as alias 'production'")
    return str(version)


def export(alias: str, out: Path) -> Path:
    import mlflow

    from src.models.tracking import setup

    setup("serving")
    mv = mlflow.MlflowClient().get_model_version_by_alias(MODEL_NAME, alias)
    tmp = Path(mlflow.artifacts.download_artifacts(f"models:/{MODEL_NAME}@{alias}"))
    src = next(tmp.rglob("item_factors.npy")).parent
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(src, out)
    (out / "registry.json").write_text(
        json.dumps({"model": MODEL_NAME, "alias": alias, "version": mv.version}), encoding="utf-8"
    )
    print(f"exported {MODEL_NAME}@{alias} (version {mv.version}) to {out}")
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--split", default="test")
    b.add_argument("--tag", default="r128_a5_l0.05")
    b.add_argument("--no-register", action="store_true")
    e = sub.add_parser("export")
    e.add_argument("--alias", default="production")
    e.add_argument("--out", default="data/serving/current")
    s = sub.add_parser("synthetic")
    s.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "build":
        out = build(a.split, a.tag, Path("data/serving") / a.tag)
        print(f"wrote {out}")
        if not a.no_register:
            register(out)
    elif a.cmd == "export":
        export(a.alias, Path(a.out))
    else:
        print(f"wrote {synthetic(Path(a.out))}")


if __name__ == "__main__":
    main()
