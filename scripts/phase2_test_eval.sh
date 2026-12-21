#!/usr/bin/env bash
# Phase 2 final test evaluation: configs frozen from validation (D2.5, D2.6). Run once.
set -u
r() { local name=$1; shift; "$@" > data/logs_test_$name.txt 2>&1 && echo "DONE $name" || echo "FAILED $name (see data/logs_test_$name.txt)"; }
r popularity .venv/Scripts/python -m src.models.popularity --split test
r als_train docker compose run --rm spark python -m src.models.als_baseline --split test --rank 128 --alpha 5
r als_eval .venv/Scripts/python -m src.models.als_eval --split test --tag r128_a5_l0.05
for s in 0 1 2; do
  for loss in none standard_logq corrected_logq; do
    r tt_${loss}_s$s .venv/Scripts/python -m src.models.two_tower --split test --loss $loss --shared-emb true --seed $s --name tt_${loss}_s$s
  done
  r tt_genome_s$s .venv/Scripts/python -m src.models.two_tower --split test --loss standard_logq --shared-emb true --use-genome true --seed $s --name tt_genome_s$s
done
echo ALL_DONE
