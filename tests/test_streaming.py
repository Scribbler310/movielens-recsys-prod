"""Unit tests for the streaming path's two subtle parts. No Kafka, Redis or Spark needed."""

import json

import pandas as pd
import pytest

from src.streaming.keys import history_score, score_ts
from src.streaming.parity import committed_files


def test_history_score_orders_like_batch_features():
    """Same-second ratings must sort by numeric movieId, as the batch features do (T13).
    As text, "94070" > "152081"; as scores, 152081 must rank newer."""
    ts = 1_467_794_044
    events = [(ts, 94070), (ts, 152081), (ts - 1, 999_999), (ts + 1, 1)]
    by_score = sorted(events, key=lambda e: history_score(*e), reverse=True)
    batch = pd.DataFrame(events, columns=["ts", "movieId"]).sort_values(["ts", "movieId"], ascending=False)
    assert by_score == list(batch.itertuples(index=False, name=None))
    assert all(score_ts(history_score(t, m)) == t for t, m in events)


def test_history_score_is_exact_as_a_double():
    """Redis stores scores as doubles: the largest realistic score must survive the round trip."""
    s = history_score(4_102_444_800, 999_999)  # year 2100
    assert s < 2**53 and int(float(s)) == s
    with pytest.raises(ValueError):
        history_score(0, 1_000_000)


def test_committed_files_skips_uncommitted_batches(tmp_path):
    """Files from a batch that crashed before committing are on disk but not in the log (T15)."""
    sink = tmp_path / "events"
    meta = sink / "_spark_metadata"
    meta.mkdir(parents=True)

    def entry(name, action="add"):
        return json.dumps({"path": f"file:///work/data/stream/events/{name}", "action": action})

    (meta / "0").write_text("v1\n" + entry("a.parquet") + "\n" + entry("b.parquet"))
    (meta / "1.compact").write_text("v1\n" + entry("a.parquet") + "\n" + entry("b.parquet") + "\n" + entry("c.parquet"))
    (meta / "2").write_text("v1\n" + entry("d.parquet"))
    (meta / ".2.crc").write_text("checksum")  # Hadoop writes these; must be ignored
    for f in ["a", "b", "c", "d", "orphan_from_crashed_batch"]:
        (sink / f"{f}.parquet").write_text("x")
    got = sorted(committed_files(sink))
    assert got == [f"data/stream/events/{f}.parquet" for f in ["a", "b", "c", "d"]]
