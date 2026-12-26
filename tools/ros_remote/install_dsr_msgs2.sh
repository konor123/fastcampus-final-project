#!/usr/bin/env bash
# Sparse-clone and build only dsr_msgs2 (commit dade65d) on a teammate PC.
set -euo pipefail

WS_DIR="${1:-$HOME/dsr_msgs_ws}"
REPO_URL="https://github.com/DoosanRobotics/doosan-robot2.git"
COMMIT="dade65d3a99dd8b29d8eca3689a4ead74f228d77"
SRC_DIR="$WS_DIR/src/doosan-robot2"

mkdir -p "$WS_DIR/src"
if [[ ! -d "$SRC_DIR/.git" ]]; then
  git clone --no-checkout --filter=blob:none "$REPO_URL" "$SRC_DIR"
  git -C "$SRC_DIR" sparse-checkout init --cone
  git -C "$SRC_DIR" sparse-checkout set dsr_msgs2
  git -C "$SRC_DIR" checkout "$COMMIT"
else
  git -C "$SRC_DIR" sparse-checkout set dsr_msgs2
  git -C "$SRC_DIR" checkout "$COMMIT"
fi

# shellcheck disable=SC1091
source /opt/ros/jazzy/setup.bash
cd "$WS_DIR"
colcon build --packages-select dsr_msgs2
echo "DONE. Activate with: source $WS_DIR/install/setup.bash"
