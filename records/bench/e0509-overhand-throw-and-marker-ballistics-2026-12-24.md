# E0509 + RH-P12-RN(A) 오버핸드 투척 검증 결과 및 AprilTag 기반 역탄도 연동 설계

- 기록 일시: `2026-12-24` (UTC `07:29` 기준, 사용자 성공 판정 확정)
- 실행 장비 구분:
  - `legionpc` (`100.85.179.22`, `enp129s0 110.120.1.4/24` → E0509 `110.120.1.63:12345`, D455F `341522302478`): 실기 bringup·그리퍼 개방 속도 계측·Hand-Eye 파지·`GRASP_VERIFY`·오버핸드 `+Y` 투척
  - GCE (`/home/ubuntu/orca/projects/final-project`): 기구학(FK)·`2500 mm/s` 안전 한도 검토·2차 압력항력 RK4 역탄도 매핑 테이블 계산·문서화
- 기준 문서: `PLAN.md`, `specs/SPEC-200-calibration.md`, `specs/SPEC-300-perception.md`, `specs/SPEC-400-throwing-control.md`, `assets/markers/README.md`

---

## 1. 현장 투척 검증 완료 요약 (`WHIP-C45-E5-76pct`, 성공 확정)

### 1.1 장비·보정 구성

- **로봇:** Doosan E0509 (`DRCF_VER=2`, `GF02100300`, ROS overlay `/home/umm/doosan_ws/install/setup.bash`, `dsr01`), 제어기 TCP 미설정(`posx` = `link_6` 플랜지), `speed_mode = 0`, `change_operation_speed(100)`.
- **그리퍼:** ROBOTIS RH-P12-RN(A) (플랜지 RS-485 Modbus-RTU, ID `1`, `57600 8N1`, `model = 35074`, `firmware = 15`, `operating_mode = 5`, `current_limit_ma = 661`, `hw_error = 0`).
- **카메라·보정:** Intel RealSense D455F (`341522302478`, color `1280×800@30`), `cal/2026-12-21-handeye-341522302478/` (`camera.json`, `T_ee_cam.json`, `PARK`, `19`자세).
- **RH-P12 개방 속도 실측** (`tools/throw_bench/01_gripper_speed.py --open-bench`, `611 → 0 pulse`):
  - `650 mA` (`01_open-bench_20261224T070610Z.jsonl`): `601 → 468` (`225 ms`, `591 pulse/s`), `468 → 3` (`775 ms`, `600 pulse/s`).
  - `300 mA` (`01_open-bench_20261224T070625Z.jsonl`): `602 → 553` (`224 ms`, `219 pulse/s`), `553 → 384` (`776 ms`, `218 pulse/s`).
  - `650 mA`가 `300 mA` 대비 `2.7`배 빠름.

### 1.2 6차 `WHIP-C45-E5-76pct` 실측 성능

원본 로그(`legionpc`): `records/bench/throw_bench/overhand_throw_20261224T072745Z.json`, `overhand_stageA_empty_20261224T072521Z.csv`, `overhand_stageB_live_20261224T072745Z.csv`.

- **공통 궤적 (`+Y` 검증 기준, `J1 = +90°`, `J6 = +90°`):**
  - `P_MID_TRANS = [45.0, -15.0, 75.0, 0.0, 20.0, 45.0]`
  - `P_PRE_START = [90.0, -28.0, 60.0, 0.0, -45.0, 90.0]`
  - `P_START = [90.0, -45.0, 45.0, 0.0, -95.0, 90.0]`
  - `P_END = [90.0, 5.0, 85.0, 0.0, -10.0, 90.0]`
  - `THROW_VEL = [120, 91, 114, 225, 171, 225] °/s`, `THROW_ACC = [240, 182, 228, 450, 342, 450] °/s²` (`76%` 스케일)
  - `OPEN_BOOST_CURRENT_MA = 650 mA`, `TRIG_J5 = -90.5°`, `PREOPEN = 420 pulse @ 450 mA`, `GRASP = 740 pulse @ 250 mA`

| 항목 | Stage A (빈손, `07:25Z`) | Stage B (실물 검은 육각기둥, `07:27Z`) |
|---|---:|---:|
| `move_dur_s` | `0.960 s` | `0.970 s` |
| `v_flange_peak_mps` | `2.421 m/s` | `2.434 m/s` |
| `v_tcp_peak_mps` (시각) | `3.369 m/s` (`530.1 ms`) | `3.382 m/s` (`529.9 ms`) |
| `vy_peak_mps` (시각 / `J5` / 고각) | `3.214 m/s` (`489.9 ms` / `-50.4°` / `-8.79°`) | `3.290 m/s` (`479.8 ms` / `-52.3°` / `-5.96°`) |
| `jvel_peak_dps` (`J1–J6`) | `[0.2, 95.0, 76.2, 0.1, 162.5, 0.0]` | `[0.1, 96.0, 76.5, 0.1, 161.9, 0.1]` |
| `TRIG_J5` 명령 → DRL 기록 | `-90.5° → -89°` | `-90.5° → -85°` |
| `dt_j5_drl_ms` / `vy_peak`까지 리드 | `190.1 ms` / `299.8 ms` | `239.9 ms` / `239.9 ms` (`v_tcp_peak` 리드 `290.0 ms`) |
| `final_pos_pulse` (`cur_ma`) | `1` (`19 mA`) | `0` (`-11 mA`) |
| 종료 알람 | `(1, 1, 2007)` (정상 종료) | `(1, 1, 2007)` (정상 종료) |

- **Stage B 파지·검증 (`z_table = -25.7 mm` 보정 기본값 fallback, `z_flange_grasp = 134.3 mm`):**
  - 검출 좌표: `X = 399.3 mm`, `Y = -51.0 mm`
  - 3중 `GRASP_VERIFY` **PASS**: `pulse = 609` (`450–700`), `cur = 250 mA` (`≥ 100 mA`), `lift_hold = 609 pulse / 249 mA` (`≥ 80 mA`), `vision dark_px 1601 → 0` (제거율 `100.0%`, 밝기 상승 `+112.03`).
  - 사후 작업대 확인: 검은 육각기둥 제거, 흰색 육각기둥 유지.
- **Stage B 물리 분리 추정 구간:** `fire + 250–290 ms` (`dt = 480–540 ms`)에서 `v_tip = 3.03–3.31 m/s`, `vy = 2.98–3.29 m/s`, 고각 `-6.0°`부터 `-20.3°` 구간(기존 5차 `OH-PRO-3`의 약 `-50°` 하향 구간 대비 대폭 개선).
- **사용자 관찰 및 추가 튜닝 요구 (`07:47Z`):** 6차 Stage B는 성공으로 확정하되, **릴리즈를 조금 더 앞당기는 것이 바람직**함(현재 추정 `-6.0°` – `-20.3°` 하향 구간보다 앞선 `dt = 420–460 ms`, 고각 `+8°` – `-1°` 수평 또는 약상향 정점 부근 목표).

---

## 2. 실기 확정 하드웨어·DRL 제약

후속 마커 연동·탄도 제어 구현 시 아래 규칙을 그대로 유지한다.

1. **`global-normal` 속도 한도 `2500.000 mm/s` (`vel_scale ≤ 0.76` 상한):** 제어기 TCP 미설정 상태에서 `link_6` 플랜지 선속도를 감시한다. `WHIP-C45-E5` `100%` 실행(`07:20Z`)에서 `2504.453 mm/s`로 `alarm (2, 2, 9014)` 안전 정지(`robot_state = 5`)가 발생했고, `76%`에서 `2.421–2.434 m/s`로 알람 없이 통과했다. 제어기 안전 한도는 변경하지 않고 `vel_scale ≤ 0.76`으로 제한한다.
2. **RS-485 반이중 충돌 방지:** `amovej` 전에 `write_current_checked(650); wait(0.22)`를 완료하고, 트리거 시 단일 `flange_serial_write(open_frame)`만 송신한다. `cur_frame`과 `open_frame` 연속 송신은 `cur_frame` 누락을 유발한다.
3. **무지연 2루프 DRL 구조:** Loop 1에서는 `get_current_posj()`만 폴링한다(`check_motion()` 호출 시 약 `100 ms` 지연 발생). `fired == 1` 이후 Loop 2에서만 `check_motion() == 0`을 대기한다.
4. **DRL 안전 종료·레지스터·통신 규약:**
   - DRL 내부(주석 포함)에 `exit(` 절대 금지.
   - `READ_TIMEOUT = 0.5` 유지.
   - 음수 `J5` 발사 각도 기록을 위해 출력 레지스터 `23`에 `+120` 오프셋 인코딩 적용(`[-120°, +120°] → [0, 240]`, 수신 측 `- 120`).
   - 스윙 종료 후 `wait(0.80)` → `flange_serial_read(0.25)` RX 드레인 뒤 `read_words(287, 5)` 호출.
   - 모든 DRL 완료 후 `wait_drl_idle()`(`drl_state in (1, 3)`) 확인.
   - 알람 `(1, 1, 2007)`(`LOG_LEVEL_SYSINFO OPERATION_PROGRAM_NORMAL_STOP`)만 정상 종료로 허용하며, `alarm_level >= 2` 또는 비-2007 알람은 즉시 차단한다.
5. **안전 정지 복구 절차 참고:** `alarm (2, 2, 9014)` 발생 시 `CONTROL_RESET_SAFET_STOP(2)` → `ensure_autonomous_mode()` → 정상 종료 DRL 실행 → 저속(`25 °/s`) 경유 복귀 순으로 복구한다(닫힌 포트의 `flange_serial_close()`는 `2018` 런타임 경고를 발생시킴).
6. **DRL 트리거 지터(개선 대상):** 동일 `TRIG_J5 = -90.5°`에서 Stage A(`190.1 ms`, `-89°`)와 Stage B(`239.9 ms`, `-85°`) 간 약 `50 ms` 편차가 관찰됐다. 단일 마커 쓰레기통 반복 시험에서 폴링 주기·호스트 부하·레지스터 지연 원인을 분리하고 전역 지연 편향(`δt_lead`)에 반영한다.

---

## 3. 마커 기반 쓰레기통 위치 인식 → 탄도 결정 → 투척 연동 설계

```text
SCAN_BINS (1–3자세, AprilTag 36h11 ID 0/1/2)
   └─▶ T_base_mouth → bin_<id>_mouth 중심 g = (g_x, g_y, g_z)
           │
YOLO11s-seg 4class 분류 ─▶ target_id ∈ {0, 1, 2} (other/OOD → HOLD)
           │
PICK + 3중 GRASP_VERIFY (pulse + current + lift_hold + vision)
           │
WHIP-C45-E5 역탄도 플래너 (J1_throw + 2차 항력 RK4 → vel_scale, TRIG_J5)
           │
무지연 2루프 DRL 투척 실행 (`vel_scale ≤ 0.76`, `650 mA` 단일 개방)
           │
동적 VERIFY (IN / WRONG_BIN / MISS / UNKNOWN)
```

### 3.1 AprilTag `36h11` 쓰레기통 위치 추정 (`SPEC-200`)

- **마커 자산:** `assets/markers/apriltag_36h11_id0_1_2_a4.pdf`
  - ID 매핑: `0 = plastic` (`PET`), `1 = can` (`CAN`), `2 = general` (`OTHER`)
  - 검은 8×8 사각형 `tag_size = 0.160 m`, 사방 흰 여백 `0.020 m`, 재단 카드 `200.0 × 240.0 mm`
- **영상 및 보정:** 원해상도 `1280×800` RGB 프레임 사용. `cal/2026-12-21-handeye-341522302478/`의 `camera.json`, `T_ee_cam.json`, `SHA256SUMS` 검증 통과 필수.
- **코너 정규화:** OpenCV `cv2.aruco.ArucoDetector(DICT_APRILTAG_36h11)`는 공식 정방향 비트 패턴을 `180°` 회전된 코너 순서로 반환하므로, `SOLVEPNP_IPPE_SQUARE` 호출 전 코너를 `[2, 3, 0, 1]`로 재배열한다.
- **좌표 변환 체인 (`T_A_B` = `B → A`):**
  ```text
  T_base_mouth = T_base_ee(t_capture) @ T_ee_cam @ T_cam_marker @ T_marker_mouth
  ```
  - 평면 밀착 부착 기준: `marker_<id>` = `(+X 우, +Y 상 ^TOP, +Z 통 밖)`, `bin_<id>_mouth` = `(+X 우, +Y 통 안, +Z 상)`
  - `t_marker_mouth = (0, +0.120, -0.125) m`, 회전 열 `(+X, -Z, +Y)` (`250 × 250 × 380 mm` 통 입구 중심 `g = (g_x, g_y, g_z)`)
  - `15°` 상향 웨지 사용 시 별도 6자유도 변환 파일을 사용한다.
- **다중 시점 `SCAN_BINS` 규약:**
  - `1–3`자세 순회(자세당 정지 `200 ms`, 초기 `2–3`장 폐기 후 `10`장 획득).
  - ID별 어느 한 유효 시점에서 `≥ 8/10`장 검출 시 MAD 이상치 제거 + SO(3) 평균으로 융합한다.
  - `{0, 1, 2}` 완료 시 조기 종료하며, 누락 시 `MAP_INCOMPLETE`, 상충·중복·시점 간 이동 시 `MAP_CONFLICT`로 `HOLD`한다(구 지도 재사용 금지).

### 3.2 물체 분류·파지 (`SPEC-300`)

- **분류 모델:** `models/yolo11s_seg_4class_taco_aihub/best.onnx`를 임시 사전학습 기준으로 두고, 대표 시편 3종 확정 후 현장 D455F 탑뷰 파인튜닝 모델로 교체한다.
- **`HOLD` 원칙:** `other`, OOD, 저신뢰, 마진 미달, 다수결 불일치, 파지 폭 초과(`> 106 mm`) 시 즉시 `HOLD`하며 `general`로 대체하지 않는다.
- **파지·검증:** Hand-Eye 2시점 위치 추정(`z_table` 미검출 시 `--default-z-table-mm -25.7` fallback) + 3중 `GRASP_VERIFY`(`pulse_ok`, `cur_ok`, `lift_hold_ok`, `vision_ok`).

### 3.3 `WHIP-C45-E5` 파라미터화 역탄도 매핑 (`SPEC-400` 연동)

#### 방위각(`J1`) 완전 대칭성 (GCE FK 검증 완료)

| 관절 자세 `q` (`deg`) | TCP 위치 `(X, Y, Z)` (`mm`) |
|---|---|
| `[90, -45, 45, 0, -95, 90]` (`P_START`) | `(+0.000, -600.564, +811.783)` |
| `[90, -20, 65, 0, -52, 90]` (정점 부근) | `(+0.000, +94.973, +1154.336)` |
| `[90, 5, 85, 0, -10, 90]` (`P_END`) | `(+0.000, +738.473, +634.791)` |
| `[0, -20, 65, 0, -52, 90]` (`J1 = 0°`) | `(+94.973, -0.000, +1154.336)` |

- 횡방향 오프셋은 **`0.000 mm`**이므로 임의 목표 입구 중심 `g = (g_x, g_y, g_z)`에 대해 `J1`만 회전하면 스윙 평면이 정확히 목표를 통과한다:
  - `J1_throw_deg = degrees(atan2(g_y, g_x))`
  - `P_MID_TRANS = [0.5 * J1_throw_deg, -15.0, 75.0, 0.0, 20.0, 0.5 * J1_throw_deg]` (홈 `J1=0, J6=0`에서 `P_PRE_START`로 부드럽게 전환; 방향별 한계 확인)
  - `P_PRE_START = [J1_throw_deg, -28.0, 60.0, 0.0, -45.0, 90.0]`
  - `P_START = [J1_throw_deg, -45.0, 45.0, 0.0, -95.0, 90.0]`
  - `P_END = [J1_throw_deg, 5.0, 85.0, 0.0, -10.0, 90.0]`
- **충돌 여유 검사:** `J1_throw_deg + 180°` 후방 방향으로 스윙 시작 반경 `0.601 m`(`Z = 0.812 m`), 전방 종료 반경 `0.738 m`(`Z = 0.635 m`)가 확보되어야 한다.

#### 2차 압력항력 ODE 역탄도 (`SPEC-400`)

- 이탈 기준점(`WHIP-C45-E5` 정점 부근): `r_rel = 0.095 m`, `z_rel = 1.154 m`, 이탈 고각 `θ_rel ≈ -4.0°`.
- 수평 자유 비행 거리: `d = hypot(g_x, g_y) - r_rel` (최소 자유 비행 `d ≥ 0.20 m` 검사), 낙차: `h = z_rel - g_z`.
- 운동방정식: `dv/dt = -g e_z - k_nom |v| v` (`g = 9.81 m/s²`, RK4 `dt = 0.5 ms`, 초기 `k_nom = 0.15 /m`), `40`회 이분탐색으로 하강 교차(`v_z < 0`, `z = g_z`) 만족 속도 `v₀`를 구한다.
- 필요 시 `WHIP-C45-E5`의 이탈 위상 `u_rel`을 앞뒤로 옮겨 이탈 고각을 `+8°`부터 `-10°` 범위에서 미세 조정한다.

#### `vel_scale` 및 `TRIG_J5` 매핑 테이블 (6차 실측 `T_76 = 0.970 s` 보정 기준)

| `vel_scale` | `J2_v` (`°/s`) | `T` (`s`) | `v_fl` (`m/s`) | `vy_pk` (고각) | `dt_vy` (`ms`) | `TRIG_J5` (`τ = 270 ms`) | `R_bin` (`z = +0.354 m`, `k = 0 / 0.15`) | `R_bin` (`z = -0.400 m`, `k = 0 / 0.15`) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `30%` | `36` | `2.46` | `0.92` | `1.27 m/s` (`-4.1°`) | `1196` | `-69.6°` (`926 ms`) | `0.57 / 0.56 m` | `0.78 / 0.74 m` |
| `40%` | `48` | `1.84` | `1.22` | `1.69 m/s` (`-4.0°`) | `896` | `-74.6°` (`626 ms`) | `0.74 / 0.71 m` | `1.00 / 0.95 m` |
| `50%` | `60` | `1.47` | `1.53` | `2.11 m/s` (`-4.0°`) | `717` | `-79.1°` (`447 ms`) | `0.89 / 0.86 m` | `1.23 / 1.15 m` |
| `60%` | `72` | `1.23` | `1.84` | `2.53 m/s` (`-3.9°`) | `597` | `-83.2°` (`327 ms`) | `1.05 / 1.00 m` | `1.45 / 1.35 m` |
| `70%` | `84` | `1.05` | `2.14` | `2.95 m/s` (`-3.9°`) | `511` | `-86.6°` (`241 ms`) | `1.21 / 1.14 m` | `1.68 / 1.54 m` |
| `76%` | `91` | `0.97` | `2.33` | `3.21 m/s` (`-4.2°`) | `472` | `-88.3°` (`202 ms`) | `1.30 / 1.22 m` | `1.81 / 1.65 m` |

- **비고:** 위 `R_bin`은 로봇 베이스 원점 기준 수평 도달 거리(`m`)이며, `z = +0.354 m`은 작업대(`-0.026 m`) 위 `380 mm` 높이 통 입구, `z = -0.400 m`은 작업대 아래 바닥 수준 통 입구 기준 참고값이다. `v_fl`이 `76%` 표에서 `2.33 m/s`인 것은 9차 다항 평활 S-커브 기준이며 실측은 `2.42–2.43 m/s`다.
- **필수 스케일링 규칙:** `vel_scale`이 작아지면 스윙 시간 `T(vel_scale) = 0.970 × (0.76 / vel_scale)`이 길어지므로 `TRIG_J5`를 고정하면 조기 릴리즈가 발생한다. 매 회 반드시 아래 식으로 재계산한다.
  ```text
  u_fire = (dt_rel(vel_scale) - tau_total - delta_t_lead) / T(vel_scale)
  trig_j5_deg = J5_start + s_norm(u_fire) * (J5_end - J5_start)
  ```
- **조기 릴리즈 초기 보정 권장 (`07:47Z` 피드백 반영):**
  - `76%` 스케일 기준 `TRIG_J5`를 `-90.5°`에서 **`-92.5°` – `-93.5°`**로 약 `35–65 ms` 앞당겨 시작한다.
  - 일반 `vel_scale` 플래너는 위 표 기준값(`τ = 270 ms`) 대신 `tau_total + delta_t_lead`를 **`310–330 ms`**(`+40–60 ms` 증가, `SPEC-400` 양의 `Δt_lead` = 더 일찍 개방 규약)로 두거나, 목표 이탈 고각 `θ_rel`을 `-4°` 대신 **`+2°` – `+6°`**(정점 직전)로 설정해 전 속도 구간 릴리즈를 앞당긴다.
- **도달 불가 차단:** `v₀ > v_rel(0.76)`이거나, `u_fire ≤ 0`, `d < 0.20 m`, 후방 스윙/관절 한계 위반 시 투척하지 않고 `NO_FEASIBLE_PLAN` (`HOLD`)을 반환한다.

---

## 4. 다음 실기 구현·검증 체크리스트

1. **AprilTag `36h11` 인쇄·변환 동결 (`SPEC-200`):**
   - `assets/markers/apriltag_36h11_id0_1_2_a4.pdf`를 `100%` 크기로 인쇄 후 검은 사각형 양축(`160.0 ± 1 mm`)·`100.0 mm` 스케일 바 실측.
   - OpenCV(`[2, 3, 0, 1]` 재배열) vs `apriltag_ros` 동치성 확인(`ID 100%`, 코너 `≤ 1 px`, 이동 `≤ 3 mm`, 회전 `≤ 0.5°`, 부호 반전 `0`건).
   - ID별 `T_marker_mouth_id{0,1,2}.json` 작성 및 `SHA256SUMS` 갱신.
2. **Hand-Eye 잔여 보정 자산 완료 (`cal/2026-12-21-handeye-341522302478/`):**
   - `depth_camera.json`, `T_color_depth.json`, `depth_scale`, 활성 `Min-Z` 기록.
   - 작업대 `2`높이 독립 `20`점 TCP 접촉·연속 다지점 정적 표적 검증 후 `validation.md` 작성 및 `SHA256SUMS` 재동결.
3. **순수 Python 모듈 구현 및 단위 시험 (`[ON]`):**
   - `sort_perception/bin_mapper.py`: `[2, 3, 0, 1]` 코너 정규화, `T_base_mouth`, `1–3`자세 `8/10`장 MAD+SO(3) 융합, `MAP_INCOMPLETE`/`MAP_CONFLICT`.
   - `sort_motion/ode_solver.py`: `SPEC-400` 6개 기준 속도(`1.19778`, `1.61255`, `2.67622`, `1.21968`, `1.65870`, `2.77894 m/s`) 오차 `≤ 1e-3 m/s`·`≤ 1 mm` 회귀 검증.
   - `sort_motion/whip_throw_planner.py`: `(g_x, g_y, g_z)` → `(J1_throw_deg, vel_scale, trig_j5_deg)` 산출, `vel_scale ≤ 0.76` 상한·충돌 여유·`NO_FEASIBLE_PLAN` 거부 시험.
4. **단일 마커 쓰레기통 실기 캘리브레이션 (`5–10`회, `[OFF]`):**
   - 실제 통 `g`를 인식해 `vel_scale` `40%–76%` 구간 투척, 조기 릴리즈 시작값(`TRIG_J5 = -92.5°` – `-93.5°`, `tau_total = 310–330 ms`) 검증 및 `tau_total` 실측 정교화, Stage B `50 ms` DRL 트리거 지터 원인 분리·저감, 전역 편향 `(δv_bias, δt_lead)` 보정(`SPEC-410`).
5. **3통 임의 이동·맞교환 통합 E2E (`[OFF]`):**
   - `SCAN_BINS → YOLO DETECT → PICK/GRASP_VERIFY → PLAN_THROW → THROW → VERIFY` 전 과정 검증 및 `records/trials.jsonl` 정량 집계.
