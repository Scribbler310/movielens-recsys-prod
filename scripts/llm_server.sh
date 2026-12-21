#!/usr/bin/env bash
# Start / stop the local llama-server from configs/llm.yaml.
#   bash scripts/llm_server.sh start     # waits until /health is ok, writes data/llm_server.pid
#   bash scripts/llm_server.sh stop      # stops only the process this script started
set -euo pipefail
cd "$(dirname "$0")/.."
cfg() { .venv/Scripts/python -c "import yaml,sys;print(yaml.safe_load(open('configs/llm.yaml'))[sys.argv[1]])" "$1"; }
PIDF=data/llm_server.pid
case "${1:-}" in
  start)
    exe=$(cfg server_exe); m=$(cfg model_gguf); host=$(cfg host); port=$(cfg port)
    "$exe" -m "$m" --host "$host" --port "$port" -c "$(cfg ctx_size)" -np "$(cfg parallel)" -ngl 99 \
      --seed "$(cfg seed)" --log-disable > data/llm_server.log 2>&1 &
    echo $! > "$PIDF"
    for _ in $(seq 1 120); do
      curl -sf "http://$host:$port/health" >/dev/null 2>&1 && { echo "llama-server ready on $host:$port (pid $(cat $PIDF))"; exit 0; }
      sleep 1
    done
    echo "llama-server did not become ready; see data/llm_server.log" >&2; exit 1 ;;
  stop)
    [ -f "$PIDF" ] && { kill "$(cat $PIDF)" 2>/dev/null || true; rm -f "$PIDF"; echo stopped; } || echo "not running" ;;
  *) echo "usage: $0 start|stop" >&2; exit 2 ;;
esac
