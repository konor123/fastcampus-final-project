#!/usr/bin/env bash
# Usage: source tools/ros_remote/env_client.sh [LEGION_IP] [ROS_DOMAIN_ID]
# Defaults: LEGION_IP=192.168.204.91 (LAN) or pass 100.85.179.22 (Tailscale), ROS_DOMAIN_ID=0

_ROS_REMOTE_PEER="${1:-192.168.204.91}"
_ROS_REMOTE_DOMAIN="${2:-0}"

if [[ -f /opt/ros/jazzy/setup.bash ]]; then
  # shellcheck disable=SC1091
  source /opt/ros/jazzy/setup.bash
fi
if [[ -f "$HOME/dsr_msgs_ws/install/setup.bash" ]]; then
  # shellcheck disable=SC1091
  source "$HOME/dsr_msgs_ws/install/setup.bash"
fi

export ROS_DOMAIN_ID="$_ROS_REMOTE_DOMAIN"
export ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET
export ROS_STATIC_PEERS="$_ROS_REMOTE_PEER"

# FastDDS unicast ROS_STATIC_PEERS probes only participant IDs 0..3 by default.
# Generate a client profile covering participant IDs 0..11 (covers robot_bridge & extra nodes).
_ROS_REMOTE_BASE_PORT=$((7400 + 250 * _ROS_REMOTE_DOMAIN + 10))
_ROS_REMOTE_XML="/tmp/fastdds_client_${_ROS_REMOTE_DOMAIN}_${_ROS_REMOTE_PEER//[^a-zA-Z0-9]/_}.xml"
{
  printf '<?xml version="1.0" encoding="UTF-8"?>\n'
  printf '<profiles xmlns="http://www.eprosima.com/XMLSchemas/fastRTPS_Profiles">\n'
  printf '  <participant profile_name="remote_ros_client" is_default_profile="true">\n'
  printf '    <rtps><builtin><initialPeersList>\n'
  for _k in $(seq 0 11); do
    printf '      <locator><udpv4><address>%s</address><port>%d</port></udpv4></locator>\n' \
      "$_ROS_REMOTE_PEER" "$((_ROS_REMOTE_BASE_PORT + 2 * _k))"
  done
  printf '    </initialPeersList></builtin></rtps>\n'
  printf '  </participant>\n'
  printf '</profiles>\n'
} >"$_ROS_REMOTE_XML"
export FASTRTPS_DEFAULT_PROFILES_FILE="$_ROS_REMOTE_XML"

if command -v ros2 >/dev/null 2>&1; then
  ros2 daemon stop >/dev/null 2>&1 || true
  echo "ROS 2 remote configured: ROS_DOMAIN_ID=$ROS_DOMAIN_ID PEER=$ROS_STATIC_PEERS XML=$FASTRTPS_DEFAULT_PROFILES_FILE"
  timeout 4 ros2 topic list --no-daemon 2>/dev/null | grep -E '^/(dsr01|e0509_remote)/' | head -n 12 || true
else
  echo "ROS 2 CLI not found in PATH"
fi
