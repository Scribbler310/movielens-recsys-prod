#!/usr/bin/env bash
# Phase 3 test runs, configs frozen from validation (DECISIONS D3.6, D3.7). Run once.
set -u
r() { local name=$1; shift; "$@" > data/logs_p3test_$name.txt 2>&1 && echo "DONE $name" || echo "FAILED $name (see data/logs_p3test_$name.txt)"; }
r content_tower .venv/Scripts/python -m src.models.two_tower --split test --loss standard_logq --item-features llm --llm-variant full --seed 0 --name tt_content_full_s0
for w in 0.92 1.0; do
  r zeroshot_w$w .venv/Scripts/python -m src.models.cold --split test --cold zeroshot --variant full --w $w
  r content_w$w .venv/Scripts/python -m src.models.cold --split test --cold content --variant full --content-ckpt tt_content_full_s0 --w $w
  r trending_w$w .venv/Scripts/python -m src.models.cold --split test --cold trending --variant full --w $w
done
echo ALL_DONE
