"""Check the streaming path against the batch pipeline, after a replay has fully drained.

    .venv/Scripts/python -m src.streaming.parity --splits val test

1. Raw sink: the multiset of (userId, movieId, rating, ts) in data/stream/events equals the batch rows
   that were replayed. Same count, and no missing or duplicated event.
2. Redis history: for every user, u:{id}:pos holds exactly their newest N positives among the replayed
   events (ties broken by movieId, as in the batch features), and u:{id}:last is their latest event time.
Exit code 1 on any mismatch. Writes data/stream/parity_report.json.
"""

import argparse
import json
import re
import sys
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd
import pyarrow.dataset as ds
import redis

from src.config import load_data_cfg
from src.streaming.keys import history_key, last_key


def committed_files(sink: Path) -> list[str]:
    """Files of a Spark streaming file sink that its _spark_metadata log commits. Files written by a batch
    that crashed before committing stay on disk but are not listed; Spark readers skip them, and so must
    we (TROUBLESHOOTING T15). Log entries hold container paths (file:/work/...), mapped to the repo."""
    meta = sink / "_spark_metadata"
    # only numbered log files: Hadoop also writes hidden .crc checksum files here
    logs = sorted(
        (f for f in meta.iterdir() if re.fullmatch(r"\d+(\.compact)?", f.name)), key=lambda f: int(f.name.split(".")[0])
    )
    compact = [f for f in logs if f.name.endswith(".compact")]
    start = int(compact[-1].name.split(".")[0]) if compact else -1
    files: dict[str, bool] = {}
    for f in logs:
        n = int(f.name.split(".")[0])
        if n < start or (n == start and not f.name.endswith(".compact")):
            continue
        for line in f.read_text().splitlines()[1:]:
            e = json.loads(line)
            path = urlparse(e["path"]).path.removeprefix("/work/")  # file:///work/data/... -> data/...
            files[path] = e.get("action", "add") == "add"
    return [p for p, keep in files.items() if keep]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["val", "test"])
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    cfg = load_data_cfg()
    cols = ["userId", "movieId", "rating", "timestamp"]
    batch = pd.concat(
        pd.read_parquet(cfg.processed_dir / "ratings_split" / f"split={s}", columns=cols) for s in args.splits
    ).sort_values(["timestamp", "userId", "movieId"], kind="stable")
    if args.limit:
        batch = batch.head(args.limit)
    files = committed_files(Path("data/stream/events"))
    on_disk = len(list(Path("data/stream/events").rglob("*.parquet")))
    stream = (
        ds.dataset(files, format="parquet", partitioning=ds.partitioning(flavor="hive"))
        .to_table(columns=["userId", "movieId", "rating", "ts"])
        .to_pandas()
        .rename(columns={"ts": "timestamp"})
    )
    rep: dict = {
        "batch_rows": len(batch),
        "stream_rows": len(stream),
        "committed_files": len(files),
        "uncommitted_files_on_disk": on_disk - len(files),
    }

    key = ["userId", "movieId", "timestamp", "rating"]
    b = batch[key].astype({"userId": "int64", "movieId": "int64"}).sort_values(key).reset_index(drop=True)
    s = stream[key].astype({"userId": "int64", "movieId": "int64"}).sort_values(key).reset_index(drop=True)
    rep["raw_identical"] = bool(len(b) == len(s) and (b.values == s.values).all())
    rep["stream_duplicates"] = int(s.duplicated().sum())

    pos = batch[batch.rating >= cfg.positive_threshold].sort_values(
        ["userId", "timestamp", "movieId"], ascending=[True, False, False]
    )
    expect = pos.groupby("userId").head(cfg.history_len).groupby("userId").movieId.apply(set).to_dict()
    last = batch.groupby("userId").timestamp.max().to_dict()
    r = redis.Redis()
    bad_hist = bad_last = 0
    pipe = r.pipeline(transaction=False)
    users = list(last)
    for i in range(0, len(users), 5000):
        chunk = users[i : i + 5000]
        for u in chunk:
            pipe.zrange(history_key(u), 0, -1)
            pipe.get(last_key(u))
        res = pipe.execute()
        for j, u in enumerate(chunk):
            got = {int(m) for m in res[2 * j]}
            if got != expect.get(u, set()):
                bad_hist += 1
            if res[2 * j + 1] is None or int(res[2 * j + 1]) != last[u]:
                bad_last += 1
    rep.update(users_checked=len(users), history_mismatches=bad_hist, last_ts_mismatches=bad_last)
    rep["ok"] = rep["raw_identical"] and bad_hist == 0 and bad_last == 0
    Path("data/stream/parity_report.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))
    sys.exit(0 if rep["ok"] else 1)


if __name__ == "__main__":
    main()
