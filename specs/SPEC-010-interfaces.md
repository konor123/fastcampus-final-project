# SPEC-010 interfaces

- 버전: v0.1
- 근거: `PLAN.md` 0.2, 3.2–3.4, 6.2절
- REQ 영역: `IF`

## 변경 이력

| 버전 | 날짜 | 내용 |
|---|---|---|
| v0.1 | 2026-12-21 | 초안 작성(메시지/서비스/액션 목록, 키 적용 표, TF bracketing, deadline, QoS, lifecycle) |

## 1. 목적·범위

`sort_interfaces`가 제공하는 모든 ROS 2 msg/srv/action의 공통 헤더, 필드 의미, QoS, 중복·만료 처리, lifecycle 비활성 응답 계약을 정의한다.

- 범위: 토픽 `/bins`, `/detections`, `/throw_result`, `/heartbeat`, `/permit`, `/fault`; 서비스 `PlanThrow`, `Stop`; 액션 `RunRound`, `ScanBins`, `Pick`, `Throw`, `Verify`.
- 범위 밖: 각 노드의 내부 알고리즘(`SPEC-200`–`SPEC-400`), Doosan 드라이버 내부 `.srv` 정의.

## 2. 입력·출력(interface 버전)

- 패키지: `src/sort_interfaces/` (schema `v0.1`).
- 메시지 목록:
  - `BinPose`: `bin_id`, `mouth_pose`(`geometry_msgs/PoseStamped`), `pos_std_m`, `rot_std_rad`, `slot_id`, `slot_err_m`, `valid_frames`
  - `BinMap`: 공통 키, `bins[3]`, `window_frames`, `locked`, `ttl_s`, `expires_at`
  - `ObjectDetection`: `class_id`(`0..3`), `bbox`(`x, y, w, h` px), `mask`(polygon 또는 압축 마스크 참조), `confidence`, `margin`, `ood_score`, `mask_area_px`, `depth_invalid_ratio`, `depth_valid_ratio`(`1 − depth_invalid_ratio`), `grasp_pose`, `grasp_width_m`, `grasp_std_m`, `fallback_used`, `reject_reason` (`stamp`·`calibration_id`는 배열 헤더 상속)
  - `ObjectDetectionArray`: 공통 키, `detections[]`
  - `ThrowPlan`: 공통 키, `specimen_id`, `slot_id`, `slot_radius_m`, `trajectory_version`, `pad_id`, `residual_applied`, `release_pose`, `release_vel_mps`, `lead_time_s`, `min_clearance_m`, `plan_hash`, `valid`
  - `ThrowResult`: 공통 키, `verdict`(`IN|WRONG_BIN|MISS|UNKNOWN`), `obs_count`, `target_changed`, `other_bins_observed`, `evidence_paths[]`
  - `Heartbeat`: `schema_version`, `boot_epoch`, `node_name`, `lifecycle_state`, `seq`, `stamp`, `ready`, `error_code`
  - `SafetyPermit`: `schema_version`, `boot_epoch`, `round_id`, `map_revision`, `calibration_id`, `throw_id`, `plan_hash`, `seq`, `armed`, `issued_at`, `expires_at`, `consumed`
  - `StepRecord`: `schema_version`, `boot_epoch`, `round_id`, `throw_id`(선택), `stamp`, `step_name`, `outcome`, `abort_level`, `reason`, `elapsed_s`
  - `FaultEvent`(`/fault`): `schema_version`, `boot_epoch`, `round_id`, `throw_id`(선택), `stamp`, `abort_level`, `code`, `source_node`, `detail`
- 서비스 목록: `PlanThrow`(부작용 0건 순수 검증), `Stop`(멱등 우선 정지 요청).
- 액션 목록: `RunRound`(외부 진입점), `ScanBins`, `Pick`, `Throw`, `Verify`.

## 3. 파라미터(단위·기본값·근거)

### 3.1 공통 키 적용 표

| 키 | 의미 | 미할당 표기 | 필수 적용 시점 |
|---|---|---|---|
| `schema_version` | 인터페이스 버전(`"0.1"`) | 생략 금지 | 전 메시지·호출 |
| `boot_epoch` | 노드 기동 시 단조 증가 세션 ID | 생략 금지 | 전 메시지·호출 |
| `round_id` | 라운드 고유 ID | `""` (`RunRound` 시작 전) | `ScanBins` 이후 |
| `map_revision` | `BinMap` 확정 세대 번호 | `0` (`MAP_LOCKED` 전) | `DETECT` 이후 |
| `calibration_id` | 보정 패키지 ID + 해시 | `""` (기동 `PRECHECK` 전) | 비전·좌표 사용 전 |
| `throw_id` | 투척 고유 ID(선택; 시도는 `(boot_epoch, round_id)`로 식별) | `""` (`THROW` 계획 전) | `PlanThrow`/`Throw`/`SafetyPermit`/`Verify` |
| `stamp` | 관측=노출 시각, 명령=생성 시각 | 생략 금지 | 전 메시지·호출 |
| `frame_id` | 좌표계 이름(`SPEC-000`) | `""`(비기하 메시지) | 위치·자세 포함 시 |
| `deadline` | 공통 시각 마감(수신 시 단조시계 잔여 예산으로 변환) | `0`(조회·정지) | 모든 액션·`PlanThrow` |

### 3.2 QoS 프로필

| 토픽 | Reliability | Durability | History/Depth | 비고 |
|---|---|---|---|---|
| `/permit` | `RELIABLE` | `VOLATILE` | `KEEP_LAST(1)` | 기본 `armed=false`, 단기 만료·단조 증가 `seq` |
| `/heartbeat` | `BEST_EFFORT` | `VOLATILE` | `KEEP_LAST(1)` | `10 Hz`(100 Hz 제어 감시 대체 금지) |
| `/fault` | `RELIABLE` | `VOLATILE` | `KEEP_LAST(16)` | 유실 방지 |
| `/throw_result` | `RELIABLE` | `VOLATILE` | `KEEP_LAST(10)` | 원 요청 키 반향 |
| `/bins`, `/detections` | `RELIABLE` | `VOLATILE` | `KEEP_LAST(1)` | 최신 유효 관측만 소비 |

## 4. 동작(상태·알고리즘)

1. 관측 메시지 변환 시 `t_capture`를 **양쪽에서 감싸는 유효 동적 TF**가 있어야 하며, 최신 TF 대체·외삽·시계 역행·이전 `boot_epoch`·버전 불일치는 거부한다.
2. `deadline`은 수신 즉시 단조시계 잔여 예산으로 변환한다. 접수·실행 시작·트리거 직전 `now ≥ deadline`이면 실행하지 않고 `TIMEOUT`으로 반환한다. 시간 동기 상태를 알 수 없으면 허가를 발급하지 않는다.
3. 동시 실행 라운드는 최대 `1`개다. 시도 식별자는 `(boot_epoch, round_id)`로 묶고 `throw_id`는 선택 필드로 두며, **중복 `throw_id` 거부는 `Throw` 재실행에 한정**해 `PlanThrow` 저장 결과 재조회와 `Verify` 동일 키 반향을 허용한다.
4. `PlanThrow`는 부작용이 없으며, 동일 요청 키로 재조회하면 저장된 검증 결과만 반환한다.
5. lifecycle 비활성(`UNCONFIGURED`/`INACTIVE`) 상태에서는 새 goal을 거절(`fault` 사유 반환), 서비스는 `INACTIVE`를 응답하고, 진행 중 goal은 안전 중단 후 `ABORTED`로 종료한다.
6. `Stop` 서비스는 버전·lifecycle 상태·중복 호출과 무관하게 멱등 우선 처리하며, **요청 접수**와 **물리 정지 확인**을 응답 필드로 분리한다.
7. `/permit`은 `armed=true` 전환 뒤 소비되면 `consumed=true`로 기록하고 재사용·연결 복구 후 재생을 차단한다.

## 5. 시간 제약(주기·제한시간)

- `/heartbeat` 발행 주기: `10 Hz`(상실 판정 `TBD(측정 G0)`).
- `/permit` 유효 창(`expires_at − issued_at`): `TBD(측정 G1)` — **스윙 확정 직전 발급·검사, 실제 트리거 직전까지 유효·미철회·미소비를 재검사하고 원자적으로 1회 소비, 만료 시 차단**.
- `Stop` 요청 접수 목표: `TBD(측정 G0)`(물리 정지 완료 시간과 분리 기록).
- TF 허용 샘플 간격: `TBD(측정 G2)`(`t_capture` 양측 bracketing 간격 상한).

## 6. 실패 모드와 응답(중단 등급)

- 빈 키·버전 불일치·구 `boot_epoch`·`deadline` 만료 → 요청 거부, 방출 허가 불허(`L2` 또는 `L3`).
- `t_capture` bracketing TF 부재·외삽·시계 역행 → 관측 폐기(`L2`), 구동 `0`건.
- 중복 `throw_id`·동시 2번째 `RunRound` → 즉시 거부, 기존 라운드 영향 없음(`L2`).
- `Stop` 수신 → 타 요청보다 우선 처리, 허가 즉시 철회(`L3`/`L4`).
- 네트워크 재연결 후 이전 `/permit` 수신 → `VOLATILE` + `seq`·만료·`boot_epoch` 검증으로 폐기(`L4`).

## 7. 성공 판정(측정 가능)

- REQ-IF-001: 모든 프로젝트 메시지·요청·결과는 3.1절 공통 키 적용 표를 준수하고, 방출 허가 시 빈 키가 `0`개이며 결과는 원 요청 키를 반향한다. PASS: 스키마 검사·계약 시험에서 필수 키 누락 `0`건, 원 키 반향 일치 `100%`.
- REQ-IF-002: 관측은 `t_capture` bracketing TF와 고정 보정 해시로 결합하고, 모든 `deadline`은 단조시계 잔여 예산으로 검사한다. PASS: 최신 TF 대체·외삽·시계 역행·구 `boot_epoch`·만료 요청 주입 시 구동 허용 `0`건.
- REQ-IF-003: 동시 라운드 `1`개, `Throw` 재실행에 한정한 중복 `throw_id` 거부, 무부작용 `PlanThrow` 재조회 허용, `Verify` 동일 키 반향, 비활성 lifecycle 거절·안전 중단, 멱등 우선 `Stop`을 보장한다. PASS: 경합·중복·비활성 주입 시험 `100%` 통과, `Stop` 접수와 물리 정지 확인 필드 분리 `100%`.
- REQ-IF-004: `/permit`은 `RELIABLE·VOLATILE·KEEP_LAST(1)`, 기본 `false`, 단기 만료·단조 `seq`·1회 소비를 강제하며 `/heartbeat`는 `10 Hz`, `/fault`·`/throw_result`는 `RELIABLE`로 설정한다. PASS: QoS 조회 검증 `100%` 일치, 연결 복구·지연·구 허가 재생 시 방출 `0`건.
- REQ-IF-005: `SPEC-010` 변경 시 인터페이스 스냅숏, mock, 계약 시험을 같은 변경 단위로 갱신한다. PASS: 스키마 스냅숏 diff `0`건, 계약 시험 전체 통과.

## 8. 검증 방법(TC ID, 게이트)

- `TC-IF-001-01` (스키마·공통 키·원 키 반향) — `G0a`
- `TC-IF-002-01` (TF bracketing·시계 역행·단조 `deadline`) — `G0a`, `G2`
- `TC-IF-003-01` (동시 라운드·중복 `throw_id`·`PlanThrow` 무부작용·lifecycle·`Stop`) — `G0a`, `G1`
- `TC-IF-004-01` (QoS 검증·`/permit` 재생 차단) — `G0a`, `G1`, `G5`
- `TC-IF-005-01` (인터페이스 스냅숏·계약 시험 정합) — `G0a`

## 9. 미결 사항

- `TBD(측정 G0)`: ROS 2 Jazzy + FastDDS(`fastdds_large_shm.xml`) 환경에서 `RELIABLE`·`VOLATILE` 실지연 및 `Stop` 응답 지연.
- `TBD(측정 G1)`: `/permit` 최대 유효시간과 DRL 측 `seq` 동기 폭.
- `TBD(측정 G2)`: `t_capture` bracketing TF 최대 허용 간격.
