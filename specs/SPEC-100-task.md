# SPEC-100 task

- 버전: v0.2
- 근거: `PLAN.md` 6, 7절
- REQ 영역: `ORC`

## 변경 이력

| 버전 | 날짜 | 내용 |
|---|---|---|
| v0.2 | 2026-12-21 | 구 `SPEC-100-task-safety.md` 대체. 구 `REQ-ORC-001`–`004`·`REQ-ABT-001`–`004` 폐기, `REQ-ORC-005`–`008` 신설(다중 시점 스캔, 연속 위치 계획, 동적 `VERIFY`, 직결망·알람 처리) |
| v0.1 | 2026-12-21 | 구 초안 작성(`SPEC-100-task-safety.md`) |

## 1. 목적·범위

`sort_task`의 라운드 상태 머신(`round_manager`), 상태별 유효성·재탐색·종결 코드, 직결망 및 드라이버 알람 처리를 정의한다.

- 범위: `IDLE`–`PARK`/`HOLD`/`ERROR` 전이, 3-ID 미확정 차단, 지도 무효화·재탐색, 해 없음·판정 불능 분리 코드, 동적 `VERIFY` 방문 동선 조율, 직결망 영구 수동 IPv4(`enp129s0`) 및 알람 `1216`/`3206` 처리, E2E 사이클 시간·분모.
- 범위 밖: 보정·마커 융합 상세(`SPEC-200`), 검출·`VERIFY` 알고리즘(`SPEC-300`), 탄도·스플라인/DRL(`SPEC-400`), MJX·잔차 정책·편향 적응(`SPEC-410`).

## 2. 입력·출력(interface 버전)

- 기준 인터페이스: `SPEC-010` schema `v0.2`.
- `round_manager`: `RunRound` 액션 서버, `ScanBins`/`Pick`/`Throw`/`Verify`·`PlanThrow`·`Stop` 클라이언트, `StepRecord`(`/status`) 및 `trials.jsonl` 기록 요청.

## 3. 파라미터(단위·기본값·근거)

| 파라미터 | 기본값/단위 | 근거 |
|---|---|---|
| `bin_map_ttl_s` | `TBD(실측 Phase 1)` (초기 `30–60 s`, `first_capture` 기준) | `PLAN.md` 4.2, 6절 |
| `cycle_median_target_s` | `TBD(실측 Phase 4)` (초기 참고 `45 s`, 인간 이동·교환 제외) | `PLAN.md` 6절 |
| `grasp_lift_range_m` | `0.050–0.080 m` | `PLAN.md` 5절 |
| `max_scan_views` | `3`자세(누락 시 빈손 `1`회 재탐색) | `PLAN.md` 4.2절 |
| `direct_ipv4` | `enp129s0`, `110.120.1.4/24`, GW·DNS·기본경로 없음 | `PLAN.md` 1.1, 6절 |

## 4. 동작(상태·알고리즘)

### 4.1 상태 전이

`IDLE → PRECHECK → SCAN_BINS → MAP_LOCKED → DETECT → PICK → GRASP_VERIFY → PLAN_THROW → THROW → VERIFY → PARK → IDLE`

1. `PRECHECK`: 카메라 시리얼(`341522302478`), 검증된 보정 해시, 정책·편향 해시, 직결망 IPv4, DRL 생존, 알람 `0`건을 확인한다.
2. `SCAN_BINS`: 빈손 `1–3`자세로 다중 시점 스캔을 실행한다. 유효 ID 집합 `{0, 1, 2}`가 완성되지 않으면 `PLAN_THROW`/`PICK`으로 진입하지 않고 1회 재탐색 후 `HOLD`(`MAP_INCOMPLETE`)로 종결한다. 상충 기하·중복/미등록 ID는 즉시 `HOLD`(`MAP_CONFLICT`)로 종결한다.
3. `MAP_LOCKED`: `round_id`, `map_revision`, `BinMap`을 고정하고, 동적 `VERIFY` 계획(6순서 최소 이동 경로)으로 세 통의 빈손 **직전 점유 기준 영상**을 저장한다.
4. `DETECT`: 작업대 정지 촬영으로 4클래스 분류·OOD·depth 폴백을 수행한다. 보류 시 1회 재관측 후 `HOLD`.
5. `PICK` → `GRASP_VERIFY`: `move_line` 접근·파지 후 `50–80 mm` 리프트, 폭·전류·영상 차분으로 파지를 확인한다. 미파지 시 1회 재시도 후 `HOLD`.
6. `PLAN_THROW`: `BinMap` 신선도(`first_capture` 기준 만료 미도달), `PolicyInput` 유효성, `PlanThrow` 결과를 확인한다. `NO_FEASIBLE_PLAN` 시 회수 트레이 반환 후 `HOLD`.
7. `THROW`: `sort_motion`이 단일 스플라인+DRL 1회 능동 개방을 실행한다.
8. `VERIFY`: 목표 통 → 최근접 타 통 → 잔여 통 순서로 동적 관측을 수행한다. 목표 `IN` 확증 시 조기 종료 가능. 결과는 `IN`/`WRONG_BIN`/`MISS`/`UNKNOWN` 중 하나이며 자동 재투척하지 않는다.
9. `PARK`: 대기 자세 복귀, 시도 종결 레코드 저장 후 `IDLE`로 전이한다.

### 4.2 직결망 및 드라이버 알람 처리

- `enp129s0`은 NetworkManager 영구 수동 IPv4(`110.120.1.4/24`, 게이트웨이·DNS·기본경로 없음)로 고정한다.
- 통신 단절 또는 드라이버 알람(`1216`, `3206`) 발생 시 현재 시도를 `ERROR`로 기록하고 전체 알람 이력을 보존한 채 실행을 중단한다.

## 5. 시간 제약(주기·제한시간)

- 단계별 제한시간(스캔 `1–3`자세, 세 통 기준 영상, 인식, 파지, 계획, 스윙, 동적 `VERIFY`): `TBD(실측 Phase 1)` / `TBD(실측 Phase 4)`.
- 만료 판정은 항상 `first_capture` 기준 잔여 예산과 후속 단계 소요시간 합을 비교해 수행한다.

## 6. 실패·결과 코드와 응답

| 코드 | 발생 조건 | 응답 |
|---|---|---|
| `MAP_INCOMPLETE` | 3시점+재탐색 후에도 ID `0/1/2` 미완성 | `HOLD`(부분 지도 확정 금지) |
| `MAP_CONFLICT` | 중복 ID·미등록 ID·상충 기하·시점 간 이동 | 지도 폐기, `HOLD` |
| `OOD_OR_LOW_CONF` | `other`·OOD·저신뢰·마진 미달·다수결 불일치 | `HOLD`(회수/미파지) |
| `NO_FEASIBLE_PLAN` | 연속 작업공간 밖·IK/한계 불가·사영 실패 | 회수 후 `HOLD` |
| `GRASP_FAILED` | 파지 확인 실패(재시도 소진) | `HOLD` |
| `UNKNOWN` | `VERIFY` 가시 부족·가림·정렬 불일치·1회 관측 | 기록 후 종료(자동 재투척 금지) |
| `WRONG_BIN` | 타 통 신규 잔류 확증 | 기록 후 종료(재스캔 권고) |
| `LINK_OR_ALARM` | 직결망 단절, 보정 불일치, 알람 `1216`/`3206` | `ERROR` 중단, 전체 이력 보존 |

## 7. 성공 판정(측정 가능)

- REQ-ORC-005: `SCAN_BINS`에서 유효 ID 집합 `{0, 1, 2}`가 확정되기 전에는 `DETECT` 이후 파지·계획(`PLAN_THROW`)으로 진입하지 않는다. PASS: 부분 지도(`1`–`2`개 ID) 및 `MAP_CONFLICT` 주입 시 계획·투척 호출 `0`건.
- REQ-ORC-006: 누락 재탐색(`1`회), 지도 무효화(`first_capture` 만료/이동), `NO_FEASIBLE_PLAN`, 동적 `VERIFY` 동선(목표→최근접 타 통→잔여 통), `UNKNOWN` 자동 재투척 차단을 일관되게 처리한다. PASS: 시나리오 단위 시험에서 기대 전이·결과 코드 일치 `100%`, `UNKNOWN` 자동 재투척 `0`건.
- REQ-ORC-007: 무투척(`HOLD`/미파지/`NO_FEASIBLE_PLAN`/`ERROR`) 포함 모든 `RunRound` 시도의 시작·종결 레코드(`(boot_epoch, round_id)`)와 단계 소요시간을 누락 없이 저장한다. PASS: 정상·예외 시나리오 종결 기록 누락 `0`건.
- REQ-ORC-008: `enp129s0` 영구 수동 IPv4(`110.120.1.4/24`) 유지와 알람 `1216`/`3206`·단절 시 `ERROR` 중단 및 전체 알람 이력 보존을 검증한다. PASS: `5 min` 무동작 IP 삭제 `0`건, 알람 주입 시 전체 이력 보존·즉시 중단 `100%`.

## 8. 검증 방법 및 데이터 분할

- `TC-ORC-005-01` (부분 지도·`MAP_CONFLICT` 계획 차단) — Phase 0 `[ON]`
- `TC-ORC-006-01` (재탐색·만료·`NO_FEASIBLE_PLAN`·`VERIFY` 동선·`UNKNOWN` 재투척 차단) — Phase 0 `[ON]`, Phase 4 `[OFF]`
- `TC-ORC-007-01` (전체 시도 종결 기록·소요시간) — Phase 0 `[ON]`, Phase 4 `[OFF]`
- `TC-ORC-008-01` (영구 수동 IPv4 `5 min`·알람 `1216`/`3206` 전체 이력) — Phase 0 `[OFF]`

## 9. 미결 사항

- `TBD(실측 Phase 1)`: 다중 시점 `SCAN_BINS`와 3통 동적 `VERIFY` 기준 영상 수집의 실제 소요시간 분포 및 `BinMap` TTL 확정값.
- `TBD(실측 Phase 4)`: 연속 배치 혼합 E2E 중앙값·`p95` 사이클 시간.
