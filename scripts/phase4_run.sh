#!/usr/bin/env bash
# Phase 4 LLM runs after the 500-user reranker evaluation (server: qwen3_4b already running).
set -u
r() { local name=$1; shift; "$@" > data/logs_p4_$name.txt 2>&1 && echo "DONE $name" || echo "FAILED $name (see data/logs_p4_$name.txt)"; }
r audit_4b .venv/Scripts/python -m src.rerank.reranker_bias --split val --model qwen3_4b
r h2_4b .venv/Scripts/python -m src.rerank.h2_deference --model qwen3_4b
r h1a_gpu .venv/Scripts/python -m src.llm.h1_leakage --split val --tag _gpu
bash scripts/llm_server.sh stop
bash scripts/llm_server.sh start qwen35_9b || { echo "FAILED start 9b"; exit 1; }
r h2_9b .venv/Scripts/python -m src.rerank.h2_deference --model qwen35_9b
bash scripts/llm_server.sh stop
r h2_compare .venv/Scripts/python -m src.rerank.h2_deference --compare
echo ALL_DONE
