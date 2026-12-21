# SPEC-500 mocks and records

- 버전: v0.1
- 근거: `PLAN.md` 3.2, 7, 8.1절
- REQ 영역: `MCK`, `REC`

## 변경 이력

| 버전 | 날짜 | 내용 |
|---|---|---|
| v0.1 | 2026-12-21 | 초안 작성(오류 주입 mock, 계약 시험, `trials.jsonl` 확장 시각/결측 필드, 분위수 `⌈pN⌉`·분모 규칙) |

## 1. 목적·범위

오프라인 병렬 검증용 `sort_mocks`와 정량 기록(`records/`)·통계 집계 규약을 정의한다.

- 범위: 동일 인터페이스 가짜 시계·카메라·로봇·그리퍼 대역, 결정적 시드 오류 주입(`G3` 30건·`G5` 50건), 계약 시험 매트릭스, `trials.jsonl`·`param_changes.csv` 스키마, 분위수·분모 규칙.
- 범위 밖: 실기 제어 로직(`SPEC-400`), 인지 알고리즘(`SPEC-300`).

## 2. 입력·출력(interface 버전)

- 기준 인터페이스: `SPEC-010` schema `v0.1`.
- 대역 패키지: `src/sort_mocks/` (실제 노드와 동일한 msg/srv/action 및 lifecycle 계약).
- 기록 파일:
  - `records/trials.jsonl` (시도별 시작·종결 레코드)
  - `records/param_changes.csv` (변경 시각, 키, 전/후 값, 근거 기록, 승인자)
  - `records/calib/`, `records/bench/`, `records/gates/`

## 3. 파라미터(단위·기본값·근거)

| 항목 | 기본값 | 근거 |
|---|---|---|
| 오류 주입 시나리오 | `G3` `30`건, `G5` `50`건 (결정적 seed) | `PLAN.md` 7절 |
| 분위수 정의 | 오름차순 정렬 후 `⌈pN⌉`번째 값(`N=10` `p90`→9번째, `N=20` `p95`→19번째) | `PLAN.md` 7절 |
| 결측 표기 | `null` + `missing_reason` (`ack` 등 대체값 사용 금지) | `PLAN.md` 8.1절 |

## 4. 동작(상태·알고리즘)

1. `sort_mocks`는 가짜 시계와 결정적 seed로 6순열 통 배치, 중복/누락/미지 ID, 마커 가림, `BinMap` TTL 만료, `t_capture` stale TF, 취소 경합, 통신 단절·재연결, 재기동(`boot_epoch` 증가), 알람 `1216`/`3206`, `/permit` 유실·재생을 재현한다.
2. 계약 시험은 mock과 실제 노드 모두에 동일한 테스트 스위트를 실행해 인터페이스 정합을 검증한다.
3. 모든 시도는 무투척(`HOLD`/미파지/`L3`/`L4`)까지 포함해 **동일 키(`boot_epoch`, `round_id`; `throw_id`는 선택)** 로 시작과 종결을 `records/trials.jsonl`에 기록한다.
4. `ac-async-summary.json`의 `joint_onsets_s: null` 같은 미계측 값은 `null` + `missing_reason`으로 보존하며 `t_ack` 등으로 덮어쓰지 않는다.
5. `R`과 `E`는 림 평면 실측 좌표에서 분리 계산하며, 기계 판정(`verdict_machine`)과 관찰자 판정(`verdict_observer`)을 별도 필드에 남긴다.

## 5. 시간 제약(주기·제한시간)

- 가짜 시계 배속 재생은 벽시계 지연 없이 결정적으로 실행한다(`timeout` `TBD(측정 G0)`).
- 실기 로그 플러시 지연은 투척·제어 루프를 막지 않는 비동기 방식으로 처리한다.

## 6. 실패 모드와 응답(중단 등급)

- 필수 계측 필드 결손(`t_sep`, 림 교차 좌표 등) → 해당 게이트를 **미판정**으로 기록(통과 처리 금지).
- 보정군과 검증군 표본 중복 발견 → 게이트 판정 무효(`L2` 기록 감사 실패).
- mock 시나리오 중 무허가 방출 `≥ 1`건 → CI/테스트 즉시 실패.

## 7. 성공 판정(측정 가능)

- REQ-MCK-001: `sort_mocks`는 `SPEC-010` 동일 인터페이스·가짜 시계·결정적 seed로 6순열 및 오류 10종을 재현한다. PASS: 동일 seed 2회 재생 결과 일치 `100%`, 실기 `/dsr01/*` 접속 `0`건.
- REQ-MCK-002: `G3` 오류 `30`건, `G5` 이상·재기동 `50`건 시나리오를 자동 실행한다. PASS: 전 시나리오 기대 등급/보류 일치 `100%`, 무허가 방출 `0`건.
- REQ-MCK-003: 계약 시험 스위트가 `SPEC-010` 변경 시 mock과 실제 노드의 호환성을 검증한다. PASS: 계약 위반 `0`건.
- REQ-REC-001: `records/trials.jsonl`은 `(boot_epoch, round_id)`(`throw_id` 선택)로 시작·종결 쌍을 묶고 필수 메타/시각 필드(`boot_epoch`, `round_id`, `throw_id`, `specimen_id`, `class_pred`, `class_conf`, `class_margin`, `ood_score`, `bin_id`, `slot_id`, `slot_radius_m`, `map_revision`, `calibration_id`, `cal_sha256`, `trajectory_version`, `pad_id`, `residual_applied`, `t_cmd`, `t_ack`, `t_motion_onset`, `t_release_cmd`, `t_ref_plane`, `t_open_start`, `t_open_done`, `t_sep`, `t_rim_cross`, `t_land_check`, `ref_sep_rim_coords_frame`, `clock_id`, `uncertainty`, `missing_reason`, `verdict_machine`, `verdict_observer`, `abort_level`, `cycle_s`, `alarm_codes`)를 무투척 시도까지 100% 기록한다. PASS: 키 미매칭·누락 `0`건, 미계측 값 대체 채움 `0`건.
- REQ-REC-002: `R`(중앙점 기준)과 `E`(목표 중심 기준)를 분리 계산하고 분위수는 정렬 후 `⌈pN⌉`번째로 고정한다. PASS: 합성 표본 단위 시험 일치 `100%`.
- REQ-REC-003: E2E 분모에 정상 입력의 `HOLD`·미파지·`UNKNOWN`을 모두 포함하고, 잔류·E2E·분류·지도를 별도 집계한다. PASS: 정상 입력 분모 제외 `0`건.
- REQ-REC-004: 보정군과 검증군 표본 중복을 차단하고, 파라미터·보정·시편 변경을 `records/param_changes.csv`에 기록한다. PASS: 중복 검출 테스트 `100%`, 필수 변경 기록 누락 `0`건.

## 8. 검증 방법(TC ID, 게이트)

- `TC-MCK-001-01`–`TC-MCK-003-01` (결정적 재생·`G3` 30건·`G5` 50건·계약 시험) — `G0a`, `G3`, `G5`
- `TC-REC-001-01`–`TC-REC-004-01` (스키마·결측 보존·`⌈pN⌉`·분모·중복 차단) — `G0a`, `G1`–`G5`

## 9. 미결 사항

- `TBD(측정 G0)`: 시계 ID(`clock_id`) 동기 오차 및 로그 비동기 플러시 주기.
- `TBD(측정 G1)`: `t_sep`·`t_rim_cross` 외부 계측 장치 출력 형식과 `uncertainty` 기록 단위.
