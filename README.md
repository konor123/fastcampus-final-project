# AI 기반 쓰레기 분리배출 투척 로봇 (`fastcampus-final-project`)

> Doosan E0509(6축) 손목 장착 Intel RealSense D455F(Eye-in-Hand)와 ROBOTIS RH-P12-RN(A) 능동 릴리즈를 결합해, 작업공간 내 임의 연속 위치에 배치·교환되는 AprilTag `36h11` 쓰레기통(`250 × 250 × 380 mm`)으로 `PET` · `CAN` · `OTHER` 3종 폐기물을 분류·투척하는 ROS 2 Jazzy 기반 자율 분리배출 시스템입니다.

---

## 1. 프로젝트 개요 및 현재 상태

| 구분 | 내용 |
|---|---|
| **구현·검증 완료** | `e0509_bringup` + 기능 단위 ROS 2 패키지 `sort_motion` · `sort_perception` · `sort_task` (`4/6` 패키지, `colcon build`/`test`), D455F `341522302478` color `T_ee_cam` 19자세 `PARK` (`0.36 px` 재투영), 3클래스 `YOLO11s-seg` `field_v4` (`field_val 8/8`, 밝기 반사실 `8/8`, `combined_test Mask mAP50 0.7768`, ONNX 검증), 팀 웹 대시보드(분리배출 실행·카메라 클릭 투척·고정 PIN 영구 저장) 및 교차 PC FastDDS 유니캐스트 원격 제어, `CAN` 실기 마커 계측 투척 입수 `2`회 성공(`12/26 R=1.355 m`, `12/28 R=1.4501 m`), 정지 `FC16(275..283)` 단일 원자 개방 ACK 검증 및 코드 분리(`d264e90`), 비전 마스크 기하·투척 물성 사전 추정·항력 포락선 검사 오프라인 구현·검증(`4cbc9a2`, `55/55`·`home` PC `val 332`장), 중간발표 제출 샘플 PDF(`3b00cc5`) |
| **진행 중 / 통합 대기** | `PLAN.md`·`SPEC-200` 잔여 보정(`20`점 TCP 접촉 `validation.md`, `depth_camera.json`, `T_color_depth.json`, 활성 `Min-Z`, `T_marker_mouth_id{0,1,2}.json`), `d264e90`·`4cbc9a2` 현장 PC 동기화·재빌드·재시험 및 `PET` 실기 투척(`pet_t10`)·부하 중 `FC16` 검증, `SPEC-300` v0.4 3클래스 통일·`thresholds-v1.yaml` 동결, Phase 3.5 `workflows.py` 단축 yaw·포락선 연동 및 Step 0–2 실기 촉진, `sort_interfaces` · `sort_mocks` · `sim/mujoco_throw/`(MuJoCo MJX 잔차 RL) · 동적 `VERIFY` · 3통 통합 E2E |

**주요 문서 바로가기:** [docs/WORKLOG.md](docs/WORKLOG.md) (4단계 기술 문서·PoC·V&V·트러블슈팅) · [PLAN.md](PLAN.md) · [TODOs.md](TODOs.md) · [specs/README.md](specs/README.md) · [models/README.md](models/README.md) · [tools/dashboard/README.md](tools/dashboard/README.md)

---

## 2. System Architecture

### 2.1 목표 통합 구조 및 현행 현장 스택

```text
[목표 ROS 2 통합 아키텍처 — SPEC-000 / SPEC-010 schema v0.2]
  운영 UI / CLI ──▶ round_manager (sort_task)              [RunRound 액션 · 상태 머신 · trials.jsonl]
                      │
    ┌─────────────────┼──────────────────┬──────────────────┐
    ▼                 ▼                  ▼                  ▼
sort_perception   sort_motion      sim/mujoco_throw    sort_mocks
 (hand_eye,        (ode_solver,     (MJX 6-DOF DR,      (결정적 seed,
  bin_mapper,       policy_runner,   CEM→1-step PPO,     연속 배치,
  object_detector,  bias_adapter,    동결 모델 내보내기,  오류 주입)
  dynamic_verifier) single exec,     10–30회 편향 적응)
                    DRL gripper)
    │ /bins, /detections, /throw_result  │ /dsr01/* (유일 지령 경로)
    ▼                                    ▼
D455F (341522302478)              E0509 + RH-P12-RN(A) 상주 DRL

[현행 현장 실행 스택 — legionpc]
  팀원 브라우저 (LAN / Tailscale / HTTPS) ──▶ server.py (:8090, auth_lock) ──▶ VisionWorker (D455F 341522302478, 3class field_v4)
                                                │ (Unix sock 0600)
                                                ▼
  원격 PC (/e0509_remote/* 유니캐스트)   ──▶ robot_bridge.py (SingleThreadedExecutor)
                                                ├─▶ 대시보드 작업별 인증·잠금 ──▶ sort_task CLI ──▶ /dsr01/*
                                                └─▶ e0509_bringup (dsr01, DRCF_VER=2, 110.120.1.63:12345)
```

### 2.2 TF Tree

```text
base
 └─ link_6                                   (Dynamic: T_base_ee(t_capture), TCP 미설정 posx 기준)
     ├─ tcp_grasp                            (Static: z = +0.1656 m, 캔 COM 참고 0.188 m)
     └─ camera_color_optical_frame           (Static: T_ee_cam, cal/2026-12-21-handeye-341522302478)
         ├─ camera_depth_optical_frame       (Static: T_color_depth — 실측 대기)
         └─ marker_<id>                      (Dynamic: AprilTag 36h11 0.160 m, 코너 [2,3,0,1])
             └─ bin_<id>_mouth               (Static: T_marker_mouth, t = (0, +0.120, -0.125) m)
```

### 2.3 저장소 디렉터리 및 패키지 구성

| 경로 | 역할 | 상태 |
|---|---|---|
| `src/e0509_bringup/` | Doosan E0509 ROS 2 Jazzy 브링업 (`dsr01`, `virtual`/`real`) | 구현·검증 완료 |
| `src/sort_motion/` | 기구학·탄도·프로파일·계획(`evaluate_k_drag_envelope`, `4cbc9a2`)·DRL/Modbus 코어 및 Doosan 어댑터 | 구현·단위 테스트 완료 (`d264e90`·`4cbc9a2` 현장 PC 동기화·재빌드·재시험 대기) |
| `src/sort_perception/` | 보정 검증 로더·SI 기하·AprilTag `36h11`·표적 위치 추정·대시보드 소스·`mask_geometry.py`·`physical_prior.py`(`4cbc9a2`) | 구현·단위 테스트 완료 |
| `src/sort_task/` | 가드·기록·벤치 포즈·낙하 카메라·워크플로 및 `marker_can_throw` CLI | 구현·단위 테스트 완료 (`d264e90` 현장 PC 동기화·재빌드·재시험 대기) |
| `src/sort_interfaces/`, `src/sort_mocks/`, `sim/mujoco_throw/` | 계약 `v0.2` 인터페이스, 오류 주입 mock, MuJoCo(MJX) 잔차 RL | 명세 완료 (`SPEC-010`, `410`, `500`), 구현 대기 |
| `cal/2026-12-21-handeye-341522302478/` | D455F `1280×800` 내부 파라미터, `19`자세 `PARK` `T_ee_cam.json`, 해시 | `T_ee_cam` 완료, depth·`20`점 접촉 대기 |
| `models/` | 3클래스 `field_v4` 기본 모델(`best.pt`, `best.onnx`, `SHA256SUMS`) 및 구 4클래스 보관본 | 추적·검증 완료 |
| `assets/markers/` | 인쇄용 AprilTag `36h11` (`ID 0: PET`, `1: CAN`, `2: OTHER`, `200×240 mm`) | 인쇄 자산 확정 |
| `specs/` | `SPEC-000`–`SPEC-500` 요구사항 명세 | v0.x 작성 완료 (`SPEC-300` 3클래스 개정 대기) |
| `records/bench/` | 현장 벤치 및 오프라인 검증 기록 | 오버핸드·탄도 벤치 및 [비전 물성 추정·능동 촉진 설계 기록](records/bench/vision-material-prior-and-palpation-design-2026-12-31.md) 보관 |
| `tools/dashboard/` | 팀 웹 대시보드(분리배출 실행·카메라 클릭 투척·안전 잠금·고정 PIN) | 구현·무구동/읽기 전용 검증 완료 |
| `tools/ros_remote/` | FastDDS 유니캐스트 프로필 생성기 및 교차 PC `/e0509_remote/*` 도구 | 구현·실통신 검증 완료 |
| `tools/handeye/` | Eye-in-Hand 19자세 수집·보정(`collect.py`, `calibrate.py`, `camera_view.py`) | 구현·사용 완료 |
| `tools/throw_bench/` | 3단계 투척 가능성 벤치 및 원본 `marker_can_throw.py` | 원본 보존 |
| `tools/yolo/` | TACO·AI-Hub·PBC SAM2.1-b·Copy-Paste·현장 파인튜닝 파이프라인 | 구현·`field_v4` 반영 완료 |
| `docs/` | 통합 작업 기록([WORKLOG.md](docs/WORKLOG.md)), 문서화 가이드 PDF, 중간발표 제출 샘플 PDF(`3b00cc5`) | 유지 |

---

## 3. Environment

| 항목 | 사양 및 버전 |
|---|---|
| **OS / ROS 2 / Python** | Ubuntu 24.04 LTS, ROS 2 Jazzy, Python 3.12 |
| **로봇 · 드라이버** | Doosan E0509 (`dsr01`), `DRCF GF02100300`, `DRFL GL013304`, `doosan-robot2` Jazzy `dade65d` (**`DRCF_VER=2` 빌드 필수**), 제어기 `110.120.1.63:12345` ↔ PC `enp129s0` `110.120.1.4/24` |
| **그리퍼** | ROBOTIS RH-P12-RN(A), RS-485 Modbus-RTU `ID 1`, `57600 8N1`, `model 35074`, `fw 15`, Mode 5 Goal Current 제한, `current_limit_ma 661`, 행정 `0–106 mm` |
| **카메라** | Intel RealSense D455F (시리얼 `341522302478`, FW `5.17.3.10`, USB 3.2, `realsense-ros 4.58.4`), color `1280×800@30`, depth `1280×720@30` (데이터시트 `Min-Z 520 mm`) |
| **쓰레기통 · 마커** | 오픈형 정사각형 통 3개(`250 × 250 × 380 mm`), AprilTag `36h11` 흑색 `160 × 160 mm` (`200 × 240 mm` 카드, `ID 0=PET`, `1=CAN`, `2=OTHER`) |
| **연산 / 학습 환경** | 현장 `legionpc`: NVIDIA RTX 5070 Ti 12 GB, PyTorch `2.11.0+cu128`, CUDA `12.8`, `ultralytics 8.4.251` / 보조 `home` PC: WSL2 Ubuntu 24.04, RX 6700 XT ROCm |

---

## 4. Installation

### 4.1 ROS 2 패키지 빌드

프로젝트 루트에서 실행합니다(`doosan-robot2`는 `DRCF_VER=2`로 사전 빌드된 경로를 사용).

```bash
sudo apt install python3-numpy python3-opencv python3-pytest python3-venv

source /opt/ros/jazzy/setup.bash
source ~/doosan_ws/install/setup.bash
colcon build --packages-select e0509_bringup sort_motion sort_perception sort_task
source install/local_setup.bash
```

### 4.2 YOLO · 대시보드 Python 가상환경

```bash
bash tools/yolo/setup_legionpc_env.sh
if command -v uv >/dev/null 2>&1; then
  uv pip install --python "$HOME/.venvs/final-project-yolo/bin/python" pyrealsense2
else
  "$HOME/.venvs/final-project-yolo/bin/python" -m pip install pyrealsense2
fi
```

### 4.3 E0509 직결 유선망 설정 (게이트웨이·DNS 미설정)

```bash
sudo ip addr replace 110.120.1.4/24 dev enp129s0
ping -c 3 110.120.1.63
```

### 4.4 보정 · 모델 무결성 검증

```bash
(cd cal/2026-12-21-handeye-341522302478 && sha256sum -c SHA256SUMS)
(cd models/yolo11s_seg_3class_pet_can_other && sha256sum -c SHA256SUMS)
```

### 4.5 오프라인 단위 테스트

```bash
colcon test --packages-select sort_motion sort_perception sort_task
colcon test-result --all --verbose

python3 -m pytest -v \
  tools/dashboard/test_dashboard.py \
  tools/ros_remote/test_ros_remote.py \
  tools/throw_bench/test_throw_bench.py \
  tools/throw_bench/test_marker_can_throw.py
```

---

## 5. How to Run

> **안전 게이트:** 구 보정 파일 `cal-2026-11-07-handeye-01`(시리얼 `313522301601`)은 사용 금지입니다. 작업대 2높이 `20`점 TCP 접촉·원거리 표적 검증(`validation.md`)과 depth 보정이 끝나기 전에는 비전 좌표로 로봇을 구동하지 않습니다. 현재 검증 미완료 상태이므로 아래 5.4의 실기 명령은 실행하지 마세요(`scan-bin`도 팔을 움직입니다).

### 5.1 Virtual (에뮬레이터) vs Real (실기) 브링업

```bash
# Virtual 모드 (로컬 DRCF 에뮬레이터·Docker 필요, RViz 포함)
ros2 launch e0509_bringup robot.launch.py

# Real 모드 (실제 제어기 연결)
ros2 launch e0509_bringup robot.launch.py mode:=real host:=110.120.1.63 gui:=false

# 별도 터미널에서 관절 상태 확인
ros2 topic echo /dsr01/joint_states --once
```

### 5.2 팀 웹 대시보드 (`legionpc`)

기동 명령은 하나만 선택하고, 종료 명령은 작업 후에 실행합니다.

```bash
# 실기 연결 (cloudflared 설치 시 HTTPS 터널 포함)
bash tools/dashboard/start_legionpc.sh
```

```bash
# 관측·수집 전용 (모션/그리퍼 명령 차단)
bash tools/dashboard/start_legionpc.sh --readonly
```

```bash
# LAN·Tailscale만 사용
bash tools/dashboard/start_legionpc.sh --no-cloudflare
```

```bash
# 대시보드·브리지·터널 중지 (--all 추가 시 e0509_bringup 포함 중지)
bash tools/dashboard/stop_legionpc.sh
```

- 고정 팀 PIN은 `~/.config/final-project-dashboard/pin.txt`(디렉터리 `0700`, 파일 `0600`)에 영구 보관되며, 실행 시 CLI 호환용 `/tmp/final-project-dashboard/pin.txt`(`0600`)로 미러링됩니다.
- 상단 즉시 정지 버튼은 **웹 STOP 요청**(소프트웨어 정지)이며 물리 펜던트 비상정지 스위치와 별개입니다.

### 5.3 교차 PC ROS 2 원격 제어

```bash
# 기본 LAN IP(192.168.204.91) 사용 시 인자 생략 가능: source tools/ros_remote/env_client.sh
source tools/ros_remote/env_client.sh 192.168.204.91
ros2 topic echo /e0509_remote/status --once --no-daemon
```

세부 토픽 규격과 네이티브 `/dsr01/*` 호출 주의사항은 [tools/ros_remote/README.md](tools/ros_remote/README.md)를 참조합니다.

### 5.4 마커 스캔 · Stage A 보정 · 투척 CLI (`sort_task`)

`sort_task`의 `marker_can_throw`는 CLI 기본 전류가 `280/650 mA`이며 `--require-vision-verify`는 기본 꺼짐 상태입니다(대시보드 실행은 기본 켬). 아래는 `12/28` `CAN` 시험의 `300/300 mA` 설정에 영상 확인(`63ba144` 추가)을 포함한 현행 CLI 예시입니다. `d264e90`의 `legionpc` 동기화·재빌드·재시험 및 부하 중 `FC16` 검증은 대기 중입니다.

독립 CLI는 대시보드 실행, D455F 연결과 시리얼 일치, 웹 ARM 해제, 정지 잠금과 실행 중인 작업이 없는 상태가 필요합니다. 각 단계가 실패하면 중단합니다. 이번 스캔의 `tag_id=1`, `min_edge_px ≥ 70`, `min_margin_px ≥ 20` 및 이번 Stage A의 `tag_id=1`, `ok=true`를 확인한 뒤에만 다음 단계로 진행합니다.

```bash
# 1) 목표 통 AprilTag 스캔 (ID 0: PET, 1: CAN, 2: OTHER)
ros2 run sort_task marker_can_throw scan-bin \
  --target-tag-id 1 --profile long --k-drag 0.32 --v-eff 0.93 --tau-lead-s 0.310
```

```bash
# 2) 빈손 보정 스윙 (Stage A)
ros2 run sort_task marker_can_throw stage-a \
  --scan-json /tmp/scan_y_result.json --profile long \
  --k-drag 0.32 --v-eff 0.93 --tau-lead-s 0.310 --tau-gripper-s 0.280
```

```bash
# 3) 파지·검증·투척
ros2 run sort_task marker_can_throw pick-and-throw \
  --stage-a-json /tmp/stage_a_result.json --target-cls can \
  --grasp-current-ma 300 --open-current-ma 300 --require-vision-verify
```

**세부 도구 매뉴얼:** [src/e0509_bringup/README.md](src/e0509_bringup/README.md) · [tools/handeye/README.md](tools/handeye/README.md) · [tools/yolo/README.md](tools/yolo/README.md) · [tools/throw_bench/README.md](tools/throw_bench/README.md) · [assets/markers/README.md](assets/markers/README.md)

---

## 6. Troubleshooting

현장에서 발생·해결한 핵심 이슈 요약입니다. 원인 분석과 정량 개선 수치는 [docs/WORKLOG.md](docs/WORKLOG.md)에서 확인할 수 있습니다.

| 이슈 | 원인 | 조치 |
|---|---|---|
| `DRCF_VER=3` 빌드 실기 RT 연결 비정상 종료 | 제어기 `GF02100300` v2 프로토콜 불일치 | `doosan-robot2`를 `DRCF_VER=2`로 빌드 고정 |
| 고속 스윙 중 `alarm (2, 2, 9014)` 안전 정지 | 플랜지 속도 한도 `2500.000 mm/s` 초과(`WHIP-C45-E5` `100%` 시 `2504.453 mm/s`) | `vel_scale ≤ 0.76`·`2.45 m/s` 가드 유지, 원거리는 `WHIP-LONG-Y` 사용 |
| 스윙 전 `650 mA` 선가압 압착·이탈 (`pet_t9` 등) | `Goal_Position=680` 유지 상태에서 `amovej` 전 전류 상향(`write_current_checked`) 및 `wait(0.22)` 수행 | 정지 `fw=15` ACK 통과 후 **단일 원자 `FC16(275..283)`** 개방으로 분리(`d264e90`, 부하 중 검증 대기) |
| OpenCV `4.6.0` 크래시(`exit 139`) 및 마커 축 반전 | `DetectorParameters()` 직접 호출 세그폴트, 공식 정방향 패턴 180° 코너 반환 | `ArucoDetector` 분기 및 PnP 전 `[2, 3, 0, 1]` 코너 재배열 적용 |
| 교차 PC ROS 2 토픽 미수신 및 직결망 UDP 노출 | 사내 Wi-Fi 멀티캐스트 차단 및 `110.120.1.4` 기본 바인딩 | `fastdds_legionpc.xml` 유니캐스트(`0–11`) + `UDPv4 interfaceWhiteList` 격리 |
| 구겨진 투명 PET 오분류·조명 `1.54×` 급변 | `12/26` 어두운 비닐 과적합 및 밝기-클래스 공변량 편향 | 조명 급변 가드 + 양방향 노출 증강 적용 `field_v4`(`f756fc2`) 승격 |
| WSL2 ROCm 학습 Triton `ConvertWarpPipeline` 크래시 | TheRock nightly Triton 커널 호환성 오류 | `TORCH_DISABLE_NATIVE_JIT=1`, `TORCH_DISABLE_NATIVE_AOT=1` 설정으로 표준 rocBLAS 사용 |
