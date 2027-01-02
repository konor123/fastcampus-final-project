# E0509 + RH-P12-RN(A) 투척 가능성 현장 벤치 도구

`E0509`(`doosan-robot2` `dade65d`, `DRCF_VER=2`)와 `RH-P12-RN(A)`에서 능동 릴리즈 투척 성립 여부를 3단계로 실측한다.

## 파일 구성

| 파일 | 역할 |
|---|---|
| `common.py` | DRCF v2 레지스터(`0..23`, `<< 24` / `>> 24`)·Modbus-RTU·E0509 FK·4종 DRL 생성기·ROS 2 래퍼 |
| `01_gripper_speed.py` | 팔 이동 없이 RH-P12 RAM 설정 조회 및 개방 속도 측정(`--fire-only` 슬로모션 지원) |
| `02_arm_swing_speed.py` | `MoveSplineJoint` 빈손 스윙의 `100 Hz` 관절 시계열 기반 TCP 최대 속도·감속 호·알람 실측 |
| `03_moving_release.py` | 스윙 중 동시 릴리즈(`resident` 상주 DRL vs `single-drl` `amovesj` 비교) 실측 |
| `test_throw_bench.py` | CRC·레지스터·FK·스윙 지표·DRL 구문·CLI `--dry-run` 오프라인 단위 시험 |
| `bottle_throw.py` | 페트병 확인(`look`), 집기(`pick`), 쥐었다 놓기 시험(`open-test`), 빈손 스윙(`swing`), 투척(`throw`)과 스윙 계획 생성 |
| `empty_swing.py` | 카메라 없이 하는 빈손 스윙. 실제 시간, 손목 끝 속도, 개방 신호 시각을 기록 |
| `open_test.py` | 팔을 세운 채 그리퍼 개방 지연을 측정 |
| `slow_camera.py`, `yolo_worker.py` | 프레임이 느린 카메라용 촬영과 YOLO 추론 보조 |
| `history.py` | 시험 기록 추가와 `records/throw_history/index.html` 생성. 결과와 판단은 이 기록을 본다 |

## 현장 실행 순서 (`legionpc`)

별도 터미널에서 `e0509_bringup`을 실행한 상태에서 순서대로 진행한다(`02`, `03`은 `--execute`를 붙이지 않으면 계획만 출력).

```bash
source /opt/ros/jazzy/setup.bash && source ~/doosan_ws/install/setup.bash
ros2 launch e0509_bringup robot.launch.py mode:=real gui:=false
```

### 1단계 — RH-P12 설정 조회 및 최대 개방 속도 (팔 이동 없음)

```bash
python3 tools/throw_bench/01_gripper_speed.py --read-config --dry-run
python3 tools/throw_bench/01_gripper_speed.py --read-config
python3 tools/throw_bench/01_gripper_speed.py --open-bench --close-pulse 660 --open-pulse 0 --close-current 150 --open-current 400
# 스마트폰 240 fps 슬로모션 촬영 시:
python3 tools/throw_bench/01_gripper_speed.py --open-bench --open-current 600 --fire-only
```

### 2단계 — E0509 빈손 스윙 통과 속도

```bash
python3 tools/throw_bench/02_arm_swing_speed.py --swing-mode j1 --sweep-deg 25 --vel-scale 0.3 --dry-run
python3 tools/throw_bench/02_arm_swing_speed.py --swing-mode j1 --sweep-deg 25 --vel-scale 0.3 --execute
python3 tools/throw_bench/02_arm_swing_speed.py --swing-mode whip --sweep-deg 25 --vel-scale 0.4 --execute
```

- 공구 질량(`RH-P12 + D455F + 브래킷`, 약 `1.1 kg`)과 Global TCP Speed Limit을 펜던트에서 먼저 확인한 뒤 `--vel-scale`을 단계적으로 올린다.

### 3단계 — 스윙 중 동시 릴리즈 (`resident` vs `single-drl`)

```bash
python3 tools/throw_bench/03_moving_release.py --path resident --swing-mode j1 --sweep-deg 25 --vel-scale 0.4 --dry-run
python3 tools/throw_bench/03_moving_release.py --path resident --swing-mode j1 --sweep-deg 25 --vel-scale 0.4 --execute
python3 tools/throw_bench/03_moving_release.py --path single-drl --swing-mode j1 --sweep-deg 25 --vel-scale 0.4 --execute
```

- `resident`: `MoveSplineJoint(sync_type=1)` 실행 중 상주 DRL(`0..17` 레지스터)에 원샷 트리거 발사.
- `single-drl`: 단일 DRL 내부 `amovesj` + `get_current_posj()` 위상 통과 즉시 `flange_serial_write` 발사.

## 판정 기준

| 항목 | 통과 기준 |
|---|---|
| `01` 개방 속도 | `3 mm` 개방 `≤ 40–60 ms` (`50–75 mm/s` 확보) |
| `02` 스윙 통과 속도 | 알람 `1216`/`3206`·보호정지 없이 `v_tcp_peak ≥ 1.2–1.5 m/s` |
| `03` 스윙 중 개방 | `fired = 1`, `final_pos_pulse` 완전 개방 확인, 트리거 시점 `v_tcp ≥ 1.0 m/s` |

## 출력 경로

기본 출력 디렉터리: `records/bench/throw_bench/` (`*.json`, `*.jsonl`, `100 Hz` 관절 시계열 `*.csv`).
