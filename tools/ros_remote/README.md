# 다른 PC에서 `legionpc` 경유 E0509 ROS 2 직접 통신

`fastcampus_13F` Wi-Fi는 UDP 멀티캐스트(`239.255.0.1`)를 차단하므로, 원격 PC는 유니캐스트 `ROS_STATIC_PEERS`로 `legionpc`에 연결합니다.

- **LAN (같은 Wi-Fi):** `192.168.204.91`
- **Tailscale:** `100.85.179.22`
- **기본 도메인:** `ROS_DOMAIN_ID=0`

`legionpc`의 FastDDS 프로필(`/tmp/final-project-dashboard/fastdds_legionpc.xml`)은 `127.0.0.1`, LAN, Tailscale 인터페이스만 열어 두고 로봇 직결 유선망(`110.120.1.4`)과 `docker0`는 제외합니다.

## 1. 환경 설정 (모든 팀원 PC 공통)

```bash
source tools/ros_remote/env_client.sh 192.168.204.91
# Tailscale 경유 시:
source tools/ros_remote/env_client.sh 100.85.179.22
```

환경변수만 직접 설정할 경우(단, FastDDS 기본값은 participant ID `0–3`만 탐색하므로 `/e0509_remote/*`까지 안정적으로 찾으려면 위 `env_client.sh` 사용 권장):

```bash
export ROS_DOMAIN_ID=0
export ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET
export ROS_STATIC_PEERS=192.168.204.91
ros2 daemon stop
```

## 2. 방법 A — 표준 ROS 2 토픽 (`dsr_msgs2` 빌드 불필요)

`robot_bridge.py`가 제공하는 표준 토픽은 서버측 안전 한도와 웹 대시보드의 **즉시 정지 / 원격 토픽 차단 토글**을 함께 거칩니다.

| 토픽 | 타입 | 방향 | 설명 |
|---|---|---|---|
| `/e0509_remote/status` | `std_msgs/msg/String` | 구독 (2 Hz) | 관절·플랜지·TCP·상태·알람·`ros_cmd_enabled` JSON |
| `/e0509_remote/result` | `std_msgs/msg/String` | 구독 | 명령 수락/거부/응답 JSON (`req_id` 포함) |
| `/e0509_remote/cmd_json` | `std_msgs/msg/String` | 발행 | `ping`, `stop`, `reset_stop`, `jog_joint`, `jog_cartesian`, `move_joint`, `gripper`, `preset` |
| `/e0509_remote/move_joint` | `sensor_msgs/msg/JointState` | 발행 | `joint_1`부터 `joint_6` 이름 필수, **SI `rad` 단위** |
| `/e0509_remote/stop` | `std_msgs/msg/Empty` | 발행 | 즉시 정지 요청(원격 허용 토글과 무관하게 항상 동작) |

예시:

```bash
# 상태 구독
ros2 topic echo /e0509_remote/status --once --no-daemon

# 연결 확인 (움직임 없음)
ros2 topic pub --once /e0509_remote/cmd_json std_msgs/msg/String \
  '{data: "{\"op\":\"ping\",\"req_id\":\"test-1\"}"}'

# 즉시 정지 요청
ros2 topic pub --once /e0509_remote/stop std_msgs/msg/Empty '{}'

# 관절 조그 (J1 +2도, 속도 15 deg/s)
ros2 topic pub --once /e0509_remote/cmd_json std_msgs/msg/String \
  '{data: "{\"op\":\"jog_joint\",\"j_idx\":0,\"delta_deg\":2.0,\"vel_dps\":15.0}"}'

# 표준 JointState로 목표 자세 송신 (rad 단위)
ros2 topic pub --once /e0509_remote/move_joint sensor_msgs/msg/JointState \
  '{name: ["joint_1","joint_2","joint_3","joint_4","joint_5","joint_6"], position: [0.0,0.0,1.5708,0.0,1.5708,0.0], velocity: [0.26]}'
```

안전 한도: 속도 `5–30 °/s`, 가속도 `10–60 °/s²`, 관절 조그 `±15°`, 직교 조그 `±50 mm`, 플랜지 `X 180–680 / Y -450–450 / Z 180–750 mm`, 그리퍼 펄스 `0–700`, 전류 `100–650 mA`. 웹 작업자가 `ARM`을 켠 동안에는 원격 이동 명령이 `409 (web_operator_armed)`로 차단됩니다.

## 3. 방법 B — 네이티브 `/dsr01/*` 직접 송신 (`dsr_msgs2` 빌드 후)

두산 드라이버의 원본 토픽·서비스(`/dsr01/motion/move_joint`, `/dsr01/motion/move_stop` 등)를 다른 PC에서 직접 호출하려면 메시지 패키지만 빌드합니다.

```bash
bash tools/ros_remote/install_dsr_msgs2.sh
source ~/dsr_msgs_ws/install/setup.bash
source tools/ros_remote/env_client.sh 192.168.204.91

ros2 topic echo /dsr01/joint_states --once --no-daemon
ros2 service call /dsr01/system/get_robot_state dsr_msgs2/srv/GetRobotState '{}'
ros2 service call /dsr01/motion/move_stop dsr_msgs2/srv/MoveStop '{stop_mode: 1}'
```

네이티브 `/dsr01/*` 호출은 웹 대시보드 잠금과 안전 한도를 거치지 않고 로봇 드라이버로 직접 전달되므로, 사용 전 웹 대시보드의 **ARM 해제** 및 주변 간섭 여부를 먼저 확인해야 합니다.
