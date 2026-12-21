# SPEC-010 interfaces

- 버전: v0.2
- 근거: `PLAN.md` 0.2, 3, 4, 6절
- REQ 영역: `IF`

## 변경 이력

| 버전 | 날짜 | 내용 |
|---|---|---|
| v0.2 | 2026-12-21 | schema `v0.2` 전면 개편. 구 `slot_id`/`slot_err_m`/`slot_radius_m`/`min_clearance_m`/`SafetyPermit`/`/permit`/`abort_level` 제거, `PolicyInput`/`VerifyPlan`/부분 `BinMap`/신규 `ThrowPlan`·`ThrowResult` 도입. `REQ-IF-001`/`003`/`004` 폐기 후 `REQ-IF-006`–`009` 신설 |
| v0.1 | 2026-12-21 | 초안 작성(메시지/서비스/액션 목록, 키 적용 표, TF bracketing, deadline, QoS, lifecycle) |

## 1. 목적·범위

`sort_interfaces`가 제공하는 모든 ROS 2 msg/srv/action의 공통 헤더, 필드 의미, QoS, 중복·만료 처리, lifecycle 응답, 정책 입력 직렬화 계약을 정의한다.

- 범위: 토픽 `/bins`, `/detections`, `/throw_result`, `/heartbeat`, `/status`; 서비스 `PlanThrow`, `Stop`; 액션 `RunRound`, `ScanBins`, `Pick`, `Throw`, `Verify`.
- 범위 밖: 각 노드의 내부 알고리즘(`SPEC-200`–`SPEC-410`), Doosan 드라이버 내부 `.srv` 정의.

## 2. 입력·출력(interface 버전)

- 패키지: `src/sort_interfaces/` (schema `v0.2`).
- 메시지 목록:
  - `BinPose`: `bin_id`, `mouth_pose`(`geometry_msgs/PoseStamped`), `covariance[36]`, `view_ids[]`, `first_capture`, `last_capture`, `valid_frames`
  - `BinMap`: 공통 키, `bins[]`, `observed_id_mask`, `locked`, `ttl_s`, `expires_at` (부분 지도와 3-ID 확정 지도 구분)
  - `ObjectDetection`: `class_id`(`0..3`), `bbox`(`x, y, w, h` px), `mask`(polygon 또는 압축 마스크 참조), `confidence`, `margin`, `ood_score`, `mask_area_px`, `depth_invalid_ratio`, `depth_valid_ratio`(`1 − depth_invalid_ratio`), `grasp_pose`, `grasp_width_m`, `grasp_std_m`, `fallback_used`, `reject_reason`
  - `ObjectDetectionArray`: 공통 키, `detections[]`
  - `PolicyInput`: 공통 키, `feature_schema`, `values[]`, `valid_mask[]`, `normalizer_version`
  - `ThrowPlan`: 공통 키, `target_id`, `goal_pose`, `nominal[]`(`v₀, θ₀, φ₀, L₀`), `residual_raw[]`, `bias[]`, `applied_action[]`, `projection_error[]`, `lead_time_s`, `route`, `trajectory_version`, `policy_hash`, `ode_version`, `bias_version`, `plan_hash`, `status` (`specimen_id`는 시험 메타데이터로만 분리)
  - `VerifyPlan`: 공통 키, `per_bin_joint_poses[]`, `predicted_visibility_masks[]`, `reference_image_keys[]`, `visit_order[]`
  - `ThrowResult`: 공통 키, `verdict`(`IN|WRONG_BIN|MISS|UNKNOWN`), `observed_id_mask`, `changed_id_mask`, `per_bin_evidence[]`, `alignment_quality`, `unknown_reason`, `evidence_paths[]`
  - `Heartbeat`: `schema_version`, `boot_epoch`, `node_name`, `lifecycle_state`, `seq`, `stamp`, `ready`, `error_code`
  - `StepRecord`(`/status`): `schema_version`, `boot_epoch`, `round_id`, `throw_id`(선택), `stamp`, `step_name`, `outcome`, `status_code`, `reason`, `elapsed_s`
- 서비스 목록: `PlanThrow`(부작용 0건 순수 검증·계획), `Stop`(멱등 우선 정지 요청).
- 액션 목록: `RunRound`(외부 진입점), `ScanBins`, `Pick`, `Throw`, `Verify`.

## 3. 파라미터(단위·기본값·근거)

### 3.1 공통 키 적용 표

| 키 | 의미 | 미할당 표기 | 필수 적용 시점 |
|---|---|---|---|
| `schema_version` | 인터페이스 버전(`"0.2"`) | 생략 금지 | 전 메시지·호출 |
| `boot_epoch` | 노드 기동 시 단조 증가 세션 ID | 생략 금지 | 전 메시지·호출 |
| `round_id` | 라운드 고유 ID | `""` (`RunRound` 시작 전) | `ScanBins` 이후 |
| `map_revision` | `BinMap` 확정 세대 번호 | `0` (`MAP_LOCKED` 전) | `DETECT` 이후 |
| `calibration_id` | 보정 패키지 ID + 해시 | `""` (`PRECHECK` 전) | 비전·좌표 사용 전 |
| `throw_id` | 투척 고유 ID(선택; 시도는 `(boot_epoch, round_id)`로 식별) | `""` (`PLAN_THROW` 전) | `PlanThrow`/`Throw`/`Verify` |
| `stamp` | 관측=노출 시각, 명령=생성 시각 | 생략 금지 | 전 메시지·호출 |
| `frame_id` | 좌표계 이름(`SPEC-000`) | `""`(비기하 메시지) | 위치·자세 포함 시 |
| `deadline` | 공통 시각 마감(수신 시 단조시계 잔여 예산으로 변환) | `0`(조회·정지) | 모든 액션·`PlanThrow` |

### 3.2 QoS 프로필

| 토픽 | Reliability | Durability | History/Depth | 비고 |
|---|---|---|---|---|
| `/bins`, `/detections` | `RELIABLE` | `VOLATILE` | `KEEP_LAST(1)` | 최신 유효 관측만 소비 |
| `/throw_result`, `/status` | `RELIABLE` | `VOLATILE` | `KEEP_LAST(10)` | 원 요청 키 반향, 유실 방지 |
| `/heartbeat` | `BEST_EFFORT` | `VOLATILE` | `KEEP_LAST(1)` | `10 Hz` |

## 4. 동작(상태·알고리즘)

1. 관측 메시지 변환 시 `t_capture`를 **양쪽에서 감싸는 유효 동적 TF**가 있어야 하며, 최신 TF 대체·외삽·시계 역행·이전 `boot_epoch`·버전 불일치는 거부한다.
2. `deadline`은 수신 즉시 단조시계 잔여 예산으로 변환한다. 접수·실행 시작 직전 `now ≥ deadline`이면 실행하지 않고 `TIMEOUT`으로 반환한다.
3. 동시 실행 라운드는 최대 `1`개다. 시도 식별자는 `(boot_epoch, round_id)`로 묶고 **중복 `throw_id` 거부는 `Throw` 재실행에 한정**해 `PlanThrow` 저장 결과 재조회와 `Verify` 동일 키 반향을 허용한다.
4. `PlanThrow`는 부작용이 없으며, 동일 요청 키로 재조회하면 저장된 계획 결과만 반환한다.
5. `PolicyInput`과 `ThrowPlan`의 직렬화·역직렬화는 `feature_schema`, `normalizer_version`, `values[]`, `valid_mask[]` 순서와 SI 단위를 고정한다.
6. lifecycle 비활성(`UNCONFIGURED`/`INACTIVE`) 상태에서는 새 goal을 거절하고 서비스는 `INACTIVE`를 응답하며 진행 중 goal은 중단 후 `ABORTED`로 종료한다.
7. `Stop` 서비스는 버전·lifecycle 상태·중복 호출과 무관하게 멱등 우선 처리하며 요청 접수와 물리 정지 확인 필드를 분리한다.

## 5. 시간 제약(주기·제한시간)

- `/heartbeat` 발행 주기: `10 Hz`.
- `Stop` 요청 접수 지연: `TBD(실측 Phase 0)`.
- TF 허용 샘플 간격: `TBD(실측 Phase 1)`(`t_capture` 양측 bracketing 간격 상한).

## 6. 실패·결과 코드와 응답

- 빈 키·버전 불일치·구 `boot_epoch`·`deadline` 만료 → 요청 거부(`INVALID_HEADER` / `TIMEOUT`).
- `t_capture` bracketing TF 부재·외삽·시계 역행 → 관측 폐기(`STALE_TF`), 구동 `0`건.
- 중복 `throw_id`·동시 2번째 `RunRound` → 요청 거부(`DUPLICATE_ID` / `BUSY`).
- `PlanThrow` 실행 가능 해 없음 → `status = NO_FEASIBLE_PLAN` 반환.
- `Stop` 수신 → 우선 처리, 접수/정지 확인 상태 분리 응답.

## 7. 성공 판정(측정 가능)

- REQ-IF-002: 관측은 `t_capture` bracketing TF와 고정 보정 해시로 결합하고, 모든 `deadline`은 단조시계 잔여 예산으로 검사한다. PASS: 최신 TF 대체·외삽·시계 역행·구 `boot_epoch`·만료 요청 주입 시 구동 허용 `0`건.
- REQ-IF-005: `SPEC-010` 변경 시 인터페이스 스냅숏, mock, 계약 시험을 같은 변경 단위로 갱신한다. PASS: 스키마 스냅숏 diff `0`건, 계약 시험 전체 통과.
- REQ-IF-006: 모든 메시지·요청·결과는 3.1절 공통 키 적용 표와 schema `v0.2`를 준수한다. PASS: 스키마 검사·계약 시험에서 필수 키 누락 `0`건, 버전 불일치 수용 `0`건.
- REQ-IF-007: 동시 라운드 `1`개, `Throw` 재실행에 한정한 중복 `throw_id` 거부, 무부작용 `PlanThrow` 재조회, `Verify` 동일 키 반향, 비활성 lifecycle 거절, 멱등 우선 `Stop`을 보장한다. PASS: 중복 `Throw` 실행 `0`건, `PlanThrow` 부작용 `0`건, `Stop` 접수/정지 필드 분리 `100%`.
- REQ-IF-008: 지도(`/bins`), 검출(`/detections`), 판정(`/throw_result`), 상태(`/status`), 생존(`/heartbeat`) QoS 프로필과 원 요청 키 반향을 준수한다. PASS: QoS 조회 검증 `100%` 일치, 원 키 반향 일치 `100%`.
- REQ-IF-009: `PolicyInput`과 `ThrowPlan` 적용 명령의 직렬화·역직렬화 왕복 정밀도를 보장한다. PASS: `values[]`·`applied_action[]` 왕복 최대 오차 `≤ 1e-6`, `valid_mask[]` 불일치 `0`건.

## 8. 검증 방법 및 데이터 분할

- `TC-IF-002-01` (TF bracketing·시계 역행·단조 `deadline`) — Phase 0 `[ON]`, Phase 1 `[OFF]`
- `TC-IF-005-01` (인터페이스 스냅숏·계약 시험 정합) — Phase 0 `[ON]`
- `TC-IF-006-01` (공통 키·schema `v0.2`) — Phase 0 `[ON]`
- `TC-IF-007-01` (동시 라운드·중복 `Throw`·`PlanThrow` 무부작용·lifecycle·`Stop`) — Phase 0 `[ON]`
- `TC-IF-008-01` (QoS 검증·원 키 반향) — Phase 0 `[ON]`
- `TC-IF-009-01` (`PolicyInput`/`ThrowPlan` 직렬화 왕복) — Phase 0 `[ON]`, Phase 2 `[ON]`

## 9. 미결 사항

- `TBD(실측 Phase 0)`: FastDDS(`fastdds_large_shm.xml`) 환경에서 schema `v0.2` 토픽 실지연 및 `Stop` 응답 지연.
- `TBD(실측 Phase 1)`: `t_capture` bracketing TF 최대 허용 간격.
