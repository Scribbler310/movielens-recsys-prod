#!/usr/bin/env bash
# Start / stop the local llama-server from configs/llm.yaml.
#   bash scripts/llm_server.sh start [qwen3_4b|qwen35_9b]   # waits for /health, writes data/llm_server.pid
#   bash scripts/llm_server.sh stop      # stops only the process this script started
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL=${2:-}
cfg() { .venv/Scripts/python -c "import sys; from src.llm.server import llm_cfg; print(llm_cfg(sys.argv[2] or None)[sys.argv[1]])" "$1" "$MODEL"; }
PIDF=data/llm_server.pid
case "${1:-}" in
  start)
    exe=$(cfg server_exe); m=$(cfg gguf); host=$(cfg host); port=$(cfg port)
    # The ROCm zip ships without hipBLAS/rocBLAS; without them ggml-hip.dll fails to load and llama.cpp
    # silently runs on the CPU (TROUBLESHOOTING T34). They come from AMD's ROCm wheels in this repo's .venv.
    sp="$(pwd)/.venv/Lib/site-packages"
    export PATH="$sp/_rocm_sdk_libraries/bin:$sp/_rocm_sdk_core/bin:$PATH"
    if ! "$exe" --list-devices 2>&1 | grep -q "ROCm0"; then
      echo "no ROCm GPU visible to llama-server; refusing to start on the CPU (T34)" >&2; exit 1
    fi
    "$exe" -m "$m" --host "$host" --port "$port" -c "$(cfg ctx_size)" -np "$(cfg parallel)" -ngl 99 \
      --device ROCm0 --seed "$(cfg seed)" > data/llm_server.log 2>&1 &
    echo $! > "$PIDF"
    for _ in $(seq 1 120); do
      curl -sf "http://$host:$port/health" >/dev/null 2>&1 && { echo "llama-server ready on $host:$port with $(cfg model_name) (pid $(cat $PIDF))"; exit 0; }
      sleep 1
    done
    echo "llama-server did not become ready; see data/llm_server.log" >&2; exit 1 ;;
  stop)
    [ -f "$PIDF" ] && { kill "$(cat $PIDF)" 2>/dev/null || true; rm -f "$PIDF"; echo stopped; } || echo "not running" ;;
  *) echo "usage: $0 start|stop" >&2; exit 2 ;;
esac
