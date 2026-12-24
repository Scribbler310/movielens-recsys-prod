"""The committed dataset statistics describe the real MovieLens 25M, even after the synthetic pipeline ran."""

import json
from pathlib import Path


def test_synthetic_run_leaves_committed_stats_alone(pipeline):
    s = json.loads(Path("reports/data_stats.json").read_text(encoding="utf-8"))
    assert s["checks"]["rows_total"] == 25_000_095
