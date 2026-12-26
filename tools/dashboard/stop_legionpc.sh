#!/usr/bin/env bash
set -euo pipefail

RUNTIME_DIR="/tmp/final-project-dashboard"
STOP_BRINGUP="0"
if [[ "${1:-}" == "--all" ]]; then
  STOP_BRINGUP="1"
fi

stop_pidfile() {
  local name="$1"
  local pf="$RUNTIME_DIR/$name.pid"
  if [[ -f "$pf" ]]; then
    local pid
    pid="$(cat "$pf" || true)"
    if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
      kill -TERM "$pid" 2>/dev/null || true
      for _ in $(seq 1 10); do
        kill -0 "$pid" 2>/dev/null || break
        sleep 0.2
      done
      kill -KILL "$pid" 2>/dev/null || true
    fi
    rm -f "$pf"
    echo "stopped $name"
  fi
}

stop_pidfile cloudflared
stop_pidfile server
stop_pidfile bridge
if [[ "$STOP_BRINGUP" == "1" ]]; then
  stop_pidfile bringup
fi
rm -f "$RUNTIME_DIR/robot_bridge.sock" "$RUNTIME_DIR/tunnel_url.txt"
