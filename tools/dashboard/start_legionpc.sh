#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
RUNTIME_DIR="/tmp/final-project-dashboard"
mkdir -p "$RUNTIME_DIR"
chmod 700 "$RUNTIME_DIR"

CONTROL_MODE="live"
USE_CF="1"
PORT="8090"
ROBOT_HOST="110.120.1.63"
MOCK_MODE="0"
RESTART_BRINGUP="0"
RESTART_TUNNEL="0"
ROS_DOMAIN_VAL="0"
NO_ROS_CMD="0"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --readonly) CONTROL_MODE="readonly"; shift ;;
    --no-cloudflare) USE_CF="0"; shift ;;
    --restart-bringup) RESTART_BRINGUP="1"; shift ;;
    --restart-tunnel) RESTART_TUNNEL="1"; shift ;;
    --ros-domain-id) ROS_DOMAIN_VAL="$2"; shift 2 ;;
    --no-ros-cmd) NO_ROS_CMD="1"; shift ;;
    --port) PORT="$2"; shift 2 ;;
    --host) ROBOT_HOST="$2"; shift 2 ;;
    --mock) MOCK_MODE="1"; shift ;;
    *) echo "Unknown flag: $1" >&2; exit 2 ;;
  esac
done

SOCK_PATH="$RUNTIME_DIR/robot_bridge.sock"
TOKEN_FILE="$RUNTIME_DIR/bridge_token"
PERSISTENT_DIR="$HOME/.config/final-project-dashboard"
mkdir -p "$PERSISTENT_DIR"
chmod 700 "$PERSISTENT_DIR"
PERSISTENT_PIN_FILE="${DASHBOARD_PIN_FILE:-$PERSISTENT_DIR/pin.txt}"
PIN_FILE="$RUNTIME_DIR/pin.txt"
ALARM_LOG="$RUNTIME_DIR/alarms.jsonl"
TUNNEL_URL_FILE="$RUNTIME_DIR/tunnel_url.txt"
FASTDDS_XML="$RUNTIME_DIR/fastdds_legionpc.xml"
YOLO_PY="/home/umm/.venvs/final-project-yolo/bin/python"

# Keep team PIN fixed across reboots/restarts outside /tmp and mirror to runtime /tmp for CLI tools.
if [[ -n "${DASHBOARD_PIN:-}" ]]; then
  python3 - "$PERSISTENT_PIN_FILE" <<'PY'
import os, pathlib, sys
dst = pathlib.Path(sys.argv[1])
pin = os.environ["DASHBOARD_PIN"].strip()
dst.parent.mkdir(parents=True, exist_ok=True)
tmp = dst.parent / f".{dst.name}.tmp.{os.getpid()}"
fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
with os.fdopen(fd, "w", encoding="utf-8") as fp:
    fp.write(pin + "\n")
os.chmod(tmp, 0o600)
os.replace(tmp, dst)
PY
elif [[ ! -s "$PERSISTENT_PIN_FILE" ]] || ! grep -q '[^[:space:]]' "$PERSISTENT_PIN_FILE"; then
  if [[ -s "$PIN_FILE" ]] && grep -q '[^[:space:]]' "$PIN_FILE"; then
    install -m 600 "$PIN_FILE" "$PERSISTENT_PIN_FILE"
  else
    python3 - "$PERSISTENT_PIN_FILE" <<'PY'
import os, pathlib, secrets, sys
dst = pathlib.Path(sys.argv[1])
dst.parent.mkdir(parents=True, exist_ok=True)
tmp = dst.parent / f".{dst.name}.tmp.{os.getpid()}"
fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
with os.fdopen(fd, "w", encoding="utf-8") as fp:
    fp.write(f"{secrets.randbelow(1_000_000):06d}\n")
os.chmod(tmp, 0o600)
os.replace(tmp, dst)
PY
  fi
fi
chmod 600 "$PERSISTENT_PIN_FILE"
install -m 600 "$PERSISTENT_PIN_FILE" "$PIN_FILE"
CF_BIN="$(command -v cloudflared || true)"
if [[ -z "$CF_BIN" && -x "$HOME/.local/bin/cloudflared" ]]; then
  CF_BIN="$HOME/.local/bin/cloudflared"
fi

# Generate FastDDS UDPv4 whitelist excluding 110.120.1.x robot link & docker0
if [[ -f "$PROJECT_ROOT/tools/ros_remote/generate_fastdds_xml.py" ]]; then
  python3 "$PROJECT_ROOT/tools/ros_remote/generate_fastdds_xml.py" --out "$FASTDDS_XML"
fi

ROS_ENV_EXPORTS="export ROS_DOMAIN_ID=$ROS_DOMAIN_VAL; export ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET;"
if [[ -f "$FASTDDS_XML" ]]; then
  ROS_ENV_EXPORTS="$ROS_ENV_EXPORTS export FASTRTPS_DEFAULT_PROFILES_FILE=$FASTDDS_XML;"
fi

if [[ "$MOCK_MODE" == "0" ]]; then
  echo "[1/4] Checking E0509 ethernet & D455F USB..."
  ip -4 addr show enp129s0 | grep -q "110.120.1.4/24" || echo "WARN: enp129s0 does not show 110.120.1.4/24"
  python3 -c "import socket; s=socket.socket(); s.settimeout(2); s.connect(('$ROBOT_HOST', 12345)); s.close(); print('  E0509 TCP 12345 OK')" || echo "WARN: E0509 TCP 12345 unreachable"
  lsusb | grep -qi "8086:0b5c" && echo "  D455F USB OK" || echo "WARN: D455F USB not detected"

  if [[ "$RESTART_BRINGUP" == "1" ]]; then
    echo "  Stopping existing e0509_bringup for FastDDS profile reload..."
    if [[ -f "$RUNTIME_DIR/bringup.pid" ]]; then
      bpid="$(cat "$RUNTIME_DIR/bringup.pid" || true)"
      [[ -n "$bpid" ]] && kill -TERM "$bpid" 2>/dev/null || true
      rm -f "$RUNTIME_DIR/bringup.pid"
    fi
    pkill -TERM -f "dsr_bringup2|ros2_control_node|robot_state_publisher" 2>/dev/null || true
    for _ in $(seq 1 20); do
      pgrep -f "ros2_control_node" >/dev/null 2>&1 || break
      sleep 0.3
    done
  fi

  if pgrep -f "dsr_bringup2|dsr_controller2" >/dev/null 2>&1; then
    echo "  dsr_bringup2 already running (reusing)"
  else
    echo "[2/4] Starting e0509_bringup (mode:=real host:=$ROBOT_HOST gui:=false, DOMAIN=$ROS_DOMAIN_VAL)..."
    setsid nohup bash -lc "
      source /opt/ros/jazzy/setup.bash
      source /home/umm/doosan_ws/install/setup.bash
      $ROS_ENV_EXPORTS
      if [[ -f '$PROJECT_ROOT/install/local_setup.bash' ]]; then
        source '$PROJECT_ROOT/install/local_setup.bash'
        exec ros2 launch e0509_bringup robot.launch.py mode:=real host:=$ROBOT_HOST gui:=false
      else
        exec ros2 launch dsr_bringup2 dsr_bringup2_rviz.launch.py name:=dsr01 mode:=real host:=$ROBOT_HOST port:=12345 model:=e0509 gui:=false
      fi
    " </dev/null >"$RUNTIME_DIR/bringup.log" 2>&1 &
    echo $! >"$RUNTIME_DIR/bringup.pid"
    sleep 6
  fi
fi

# Stop previous server/bridge cleanly (keep cloudflared unless --restart-tunnel or --no-cloudflare)
for name in server bridge; do
  pf="$RUNTIME_DIR/$name.pid"
  if [[ -f "$pf" ]]; then
    pid="$(cat "$pf" || true)"
    if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
      kill -TERM "$pid" 2>/dev/null || true
      for _ in $(seq 1 25); do
        kill -0 "$pid" 2>/dev/null || break
        sleep 0.2
      done
      kill -KILL "$pid" 2>/dev/null || true
    fi
    rm -f "$pf"
  fi
done
rm -f "$SOCK_PATH"

ROS_CMD_FLAG=""
if [[ "$NO_ROS_CMD" == "1" ]]; then
  ROS_CMD_FLAG="--no-ros-cmd"
fi
LAN_IP_HINT="$(ip -4 route get 1.1.1.1 2>/dev/null | awk '{for(i=1;i<=NF;i++) if($i=="src") print $(i+1)}' | head -n 1 || true)"
TS_IP_HINT="$(ip -4 addr show tailscale0 2>/dev/null | awk '/inet /{split($2,a,"/"); print a[1]}' | head -n 1 || true)"
PEERS_HINT="${LAN_IP_HINT}${TS_IP_HINT:+,$TS_IP_HINT}"

echo "[3/4] Starting robot_bridge ($CONTROL_MODE) & dashboard server (:$PORT)..."
SORT_PYTHONPATH="$PROJECT_ROOT/src/sort_motion:$PROJECT_ROOT/src/sort_perception:$PROJECT_ROOT/src/sort_task"
if [[ "$MOCK_MODE" == "1" ]]; then
  setsid nohup env PYTHONPATH="$SORT_PYTHONPATH${PYTHONPATH:+:$PYTHONPATH}" python3 "$SCRIPT_DIR/robot_bridge.py" \
    --unix-socket "$SOCK_PATH" \
    --token-file "$TOKEN_FILE" \
    --alarm-log "$ALARM_LOG" \
    --control-mode "$CONTROL_MODE" \
    --ros-domain-id "$ROS_DOMAIN_VAL" \
    --ros-peers-hint "$PEERS_HINT" \
    --project-root "$PROJECT_ROOT" \
    --runtime-dir "$RUNTIME_DIR" \
    --dashboard-port "$PORT" \
    --pin-file "$PERSISTENT_PIN_FILE" \
    $ROS_CMD_FLAG \
    --mock \
    </dev/null >"$RUNTIME_DIR/bridge.log" 2>&1 &
  echo $! >"$RUNTIME_DIR/bridge.pid"
else
  setsid nohup bash -lc "
    source /opt/ros/jazzy/setup.bash
    source /home/umm/doosan_ws/install/setup.bash
    if [[ -f '$PROJECT_ROOT/install/local_setup.bash' ]]; then
      source '$PROJECT_ROOT/install/local_setup.bash'
    fi
    export PYTHONPATH='$SORT_PYTHONPATH'\${PYTHONPATH:+:\$PYTHONPATH}
    $ROS_ENV_EXPORTS
    exec /usr/bin/python3 '$SCRIPT_DIR/robot_bridge.py' \
      --unix-socket '$SOCK_PATH' \
      --token-file '$TOKEN_FILE' \
      --alarm-log '$ALARM_LOG' \
      --control-mode '$CONTROL_MODE' \
      --ros-domain-id '$ROS_DOMAIN_VAL' \
      --ros-peers-hint '$PEERS_HINT' \
      --project-root '$PROJECT_ROOT' \
      --runtime-dir '$RUNTIME_DIR' \
      --dashboard-port '$PORT' \
      --pin-file '$PERSISTENT_PIN_FILE' \
      $ROS_CMD_FLAG
  " </dev/null >"$RUNTIME_DIR/bridge.log" 2>&1 &
  echo $! >"$RUNTIME_DIR/bridge.pid"
fi

for _ in $(seq 1 20); do
  [[ -S "$SOCK_PATH" ]] && break
  sleep 0.3
done

if [[ "$MOCK_MODE" == "1" ]]; then
  SERVER_PY="$(command -v python3)"
  SERVER_EXTRA="--mock-camera"
else
  SERVER_PY="$YOLO_PY"
  SERVER_EXTRA=""
fi

setsid nohup env PYTHONPATH="$SORT_PYTHONPATH${PYTHONPATH:+:$PYTHONPATH}" "$SERVER_PY" "$SCRIPT_DIR/server.py" \
  --host 0.0.0.0 \
  --port "$PORT" \
  --project-root "$PROJECT_ROOT" \
  --bridge-unix-socket "$SOCK_PATH" \
  --bridge-token-file "$TOKEN_FILE" \
  --pin-file "$PERSISTENT_PIN_FILE" \
  $SERVER_EXTRA \
  </dev/null >"$RUNTIME_DIR/server.log" 2>&1 &
echo $! >"$RUNTIME_DIR/server.pid"

for _ in $(seq 1 20); do
  curl -sf "http://127.0.0.1:$PORT/api/health" >/dev/null && break
  sleep 0.4
done

if [[ "$USE_CF" == "0" || "$RESTART_TUNNEL" == "1" ]]; then
  pf="$RUNTIME_DIR/cloudflared.pid"
  if [[ -f "$pf" ]]; then
    pid="$(cat "$pf" || true)"
    [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null && kill "$pid" 2>/dev/null || true
    rm -f "$pf"
  fi
  rm -f "$TUNNEL_URL_FILE"
fi

if [[ "$USE_CF" == "1" && -n "$CF_BIN" ]]; then
  if [[ -f "$RUNTIME_DIR/cloudflared.pid" ]] && kill -0 "$(cat "$RUNTIME_DIR/cloudflared.pid" || echo 0)" 2>/dev/null && [[ -s "$TUNNEL_URL_FILE" ]]; then
    echo "[4/4] Reusing existing Cloudflare Tunnel: $(cat "$TUNNEL_URL_FILE")"
  else
    echo "[4/4] Starting Cloudflare Tunnel..."
    if [[ -n "${CLOUDFLARED_TUNNEL_TOKEN:-}" ]]; then
      setsid nohup "$CF_BIN" tunnel --no-autoupdate run --token "$CLOUDFLARED_TUNNEL_TOKEN" \
        </dev/null >"$RUNTIME_DIR/cloudflared.log" 2>&1 &
      echo $! >"$RUNTIME_DIR/cloudflared.pid"
      echo "named-tunnel" >"$TUNNEL_URL_FILE"
    else
      setsid nohup "$CF_BIN" tunnel --no-autoupdate --url "http://127.0.0.1:$PORT" \
        </dev/null >"$RUNTIME_DIR/cloudflared.log" 2>&1 &
      echo $! >"$RUNTIME_DIR/cloudflared.pid"
      for _ in $(seq 1 30); do
        url="$(grep -oE 'https://[a-zA-Z0-9-]+\.trycloudflare\.com' "$RUNTIME_DIR/cloudflared.log" | head -n 1 || true)"
        if [[ -n "$url" ]]; then
          echo "$url" >"$TUNNEL_URL_FILE"
          break
        fi
        sleep 0.5
      done
    fi
  fi
fi

LAN_IP="$(ip -4 route get 1.1.1.1 2>/dev/null | awk '{for(i=1;i<=NF;i++) if($i=="src") print $(i+1)}' | head -n 1 || true)"
TS_IP="$(ip -4 addr show tailscale0 2>/dev/null | awk '/inet /{split($2,a,"/"); print a[1]}' | head -n 1 || true)"
CF_URL="$(cat "$TUNNEL_URL_FILE" 2>/dev/null || true)"

echo ""
echo "=== DASHBOARD READY ==="
echo "  Local     : http://localhost:$PORT"
[[ -n "$LAN_IP" ]] && echo "  LAN       : http://$LAN_IP:$PORT"
[[ -n "$TS_IP" ]] && echo "  Tailscale : http://$TS_IP:$PORT"
[[ -n "$CF_URL" ]] && echo "  Cloudflare: $CF_URL"
echo "  Mode      : $CONTROL_MODE"
echo "  PIN file  : $PERSISTENT_PIN_FILE (mirror: $PIN_FILE)"
echo "  Logs      : $RUNTIME_DIR/{bringup,bridge,server,cloudflared}.log"
