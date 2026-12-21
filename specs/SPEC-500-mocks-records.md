# SPEC-500 mocks and records

- 버전: v0.2
- 근거: `PLAN.md` 3, 7, 8절
- REQ 영역: `MCK`, `REC`

## 변경 이력

| 버전 | 날짜 | 내용 |
|---|---|---|
| v0.2 | 2026-12-21 | 임의 연속 위치·다중 시점 스캔·동적 `VERIFY`·실기/시뮬레이션 기록 분리 반영. 구 `REQ-MCK-001`/`002`·`REQ-REC-001`/`002` 폐기 후 `REQ-MCK-004`/`005`·`REQ-REC-005`–`007` 신설 |
| v0.1 | 2026-12-21 | 초안 작성(오류 주입 mock, 계약 시험, `trials.jsonl`·분위수·분모 규칙) |

## 1. 목적·범위

오프라인 병렬 검증용 `sort_mocks`와 실기/시뮬레이션 분리 기록(`records/`)·통계 지표 규약을 정의한다.

- 범위: 동일 인터페이스 가짜 시계·카메라·로봇·그리퍼 대역, 결정적 시드 연속 배치/부분 지도/동적 판정 오류 주입, 계약 시험, `trials.jsonl`(실기) vs `sim_trials.jsonl`(시뮬레이션) 분리, `param_changes.csv`, 판정률/성공률/결측 구간/`⌈pN⌉` 분위수/분할 감사.
- 범위 밖: 실기 제어 로직(`SPEC-400`), 인지 알고리즘(`SPEC-300`), MJX 물리 학습(`SPEC-410`).

## 2. 입력·출력(interface 버전)

- 기준 인터페이스: `SPEC-010` schema `v0.2`.
- 대역 패키지: `src/sort_mocks/`.
- 기록 파일:
  - `records/trials.jsonl` (실기 전용 — 명령과 실관측만)
  - `records/sim_trials.jsonl` (시뮬레이션 전용 — `pred_*` 및 `sim_*` 잠재 참값·접촉·보상)
  - `records/param_changes.csv` (변경 시각, 키, 전/후 값, 근거, 승인자)
  - `records/calib/`, `records/bench/`

## 3. 파라미터(단위·기본값·근거)

| 항목 | 기본값 | 근거 |
|---|---|---|
| 분위수 정의 | 오름차순 정렬 후 `⌈pN⌉`번째 값(`N=10` `p90`→9번째, `N=20` `p95`→19번째) | `PLAN.md` 7절 |
| 결측 표기 | `null` + `missing_reason` (`ack`·모델 예측 대체 금지) | `PLAN.md` 8절 |
| 실기 지표(`T`, `U`, `I`) | 판정률 `(T−U)/T`, 판정 가능분 `I/(T−U)`, 확인 성공률 `I/T`, 구간 `[I/T, (I+U)/T]` | `PLAN.md` 7절 |

## 4. 동작(상태·알고리즘)

1. `sort_mocks`는 가짜 시계와 결정적 seed로 임의 연속 위치 배치, 시점별 부분 지도(`1`–`2`개 ID), 가림, 중복·미등록 ID, `first_capture` 만료, `t_capture` stale TF, 동적 IK 불가, 공동 사영 실패, 판정 불능(`UNKNOWN`), 중복 `Throw`·재기동(`boot_epoch` 증가), 알람 `1216`/`3206`을 재현한다.
2. 계약 시험은 mock과 실제 노드 모두에 동일 스위트를 실행한다.
3. 실기 `records/trials.jsonl`에는 `(boot_epoch, round_id)`(`throw_id` 선택)로 무투척(`HOLD`/미파지/`NO_FEASIBLE_PLAN`/`ERROR`)까지 시작·종결을 모두 저장한다. **실측 불가 필드(`t_sep`, `t_rim_cross`, 실제 림 좌표, 참 `k`)는 실기 스키마에서 제외**한다.
4. 모델 예측값은 `pred_*`, 시뮬레이션 잠재 참값·접촉·보상은 `sim_*`로 `records/sim_trials.jsonl`에 분리 저장한다.
5. `T`는 실제 투척 시도 수, `U`는 `UNKNOWN`, `I`는 `IN`이다. 분모 `0`이면 지표는 미산출(`null`)로 둔다. `WRONG_BIN` 건수·비율은 별도로 집계한다.

## 5. 시간 제약(주기·제한시간)

- 가짜 시계 배속 재생은 벽시계 지연 없이 결정적으로 실행한다.
- 실기 로그 플러시는 제어 루프를 막지 않는 비동기 방식으로 처리한다.

## 6. 실패·결과 코드와 응답

- 실기 레코드에 시뮬레이션 참값 또는 `ack` 대체값 유입 → 스키마 검증 실패.
- 학습·적응·독립 검증 간 배치 그룹(`layout_group`) 또는 표본 중복 → 평가 무효.
- mock 계약 시험에서 기대 코드 불일치 → 테스트 즉시 실패.

## 7. 성공 판정(측정 가능)

- REQ-MCK-003: 계약 시험 스위트가 `SPEC-010` schema `v0.2` 변경 시 mock과 실제 노드의 호환성을 검증한다. PASS: 계약 위반 `0`건.
- REQ-MCK-004: `sort_mocks`는 결정적 seed로 시점별 부분 지도, 가림, 중복·미등록 ID, `stale TF`, 재기동, 연속 위치 이동·교환을 재현한다. PASS: 동일 seed 2회 재생 일치 `100%`, 실기 `/dsr01/*` 접속 `0`건.
- REQ-MCK-005: 동적 IK 불가, 4축 공동 사영 실패, `UNKNOWN`, 중복 `Throw`·결과, 알람 `1216`/`3206` 주입 시 기대 결과 코드를 검증한다. PASS: 전 시나리오 기대 결과 코드 일치 `100%`.
- REQ-REC-003: 정상 입력 E2E 분모에 `HOLD`·미파지·`NO_FEASIBLE_PLAN`·`UNKNOWN`을 모두 포함하고, 판정률·성공률·`WRONG_BIN`을 분리 집계한다. PASS: 정상 입력 분모 제외 `0`건.
- REQ-REC-004: 파라미터·보정·시편·정책·편향 변경을 `records/param_changes.csv`에 기록한다. PASS: 필수 변경 기록 누락 `0`건.
- REQ-REC-005: 실기(`records/trials.jsonl`)와 시뮬레이션(`records/sim_trials.jsonl`) 스키마를 분리하고 무단 참값 대체를 금지한다. PASS: 실기 레코드 내 `t_sep`/`t_rim_cross`/참 `k`/`sim_*` 필드 `0`건, 시계·명령 로그 결측 시 `null + missing_reason` 보존 `100%`.
- REQ-REC-006: 판정률 `(T−U)/T`, 판정 가능분 `I/(T−U)`, 전체 확인 성공률 `I/T`, 결측 민감도 구간 `[I/T, (I+U)/T]`, `⌈pN⌉` 분위수를 정확히 산출한다. PASS: 분모 `0` 및 누락 경계값 합성 시험 일치 `100%`.
- REQ-REC-007: 학습·적응 탐색·확인·독립 평가 간 `split` 및 `layout_group` 중복을 차단한다. PASS: 중복 검출 단위 시험 `100%`, 실제 분할 파일 간 중복 `0`건.

## 8. 검증 방법 및 데이터 분할

- `TC-MCK-003-01`–`TC-MCK-005-01` (계약 정합·부분 지도/재기동·동적 IK/사영/알람 주입) — Phase 0 `[ON]`, Phase 4 `[ON]`
- `TC-REC-003-01`–`TC-REC-007-01` (분모·변경 이력·실기/시뮬 분리·지표 경계·분할 중복 차단) — Phase 0 `[ON]`, Phase 2 `[ON]`, Phase 4 `[ON]`

## 9. 미결 사항

- `TBD(실측 Phase 0)`: `clock_id` 동기 오차 및 로그 비동기 플러시 주기.
