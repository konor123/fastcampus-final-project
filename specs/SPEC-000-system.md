# SPEC-000 system

- 버전: v0.1
- 근거: `PLAN.md` 0, 1, 3절
- REQ 영역: `SYS`

## 변경 이력

| 버전 | 날짜 | 내용 |
|---|---|---|
| v0.1 | 2026-12-21 | 초안 작성(패키지 6종, 권한 단일화, SI·시각·`T_A_B` 규약, 보정 해시 강제, 공통 0건 불변조건) |

## 1. 목적·범위

AI 기반 쓰레기 분리배출 투척 로봇 전체에 공통으로 적용되는 시스템 경계, 권한, 단위·좌표·시각 규약, 안전 불변조건을 정의한다.

- 범위: ROS 2 Jazzy 패키지 6종(`e0509_bringup`, `sort_interfaces`, `sort_perception`, `sort_motion`, `sort_task`, `sort_mocks`)과 보조 도구(`tools/generate_markers.py`, `tools/yolo/`), 실행 프로필(`mock`/`virtual`/`real`), SI 단위·회전 표현, 단일 변환 어댑터, `t_capture` 시각 규약, 보정 시리얼·해시 강제, 공통 하드 불변조건.
- 범위 밖: 개별 메시지 필드·QoS(`SPEC-010`), 상태 머신·중단 등급(`SPEC-100`), 보정 절차(`SPEC-200`), 검출·판정 알고리즘(`SPEC-300`), 탄도·DRL 제어(`SPEC-400`), 기록 스키마(`SPEC-500`).

## 2. 입력·출력(interface 버전)

- 기준 인터페이스: `SPEC-010` schema `v0.1`.
- 실행 프로필 인자: `mode:=mock|virtual|real` (`e0509_bringup` 기본값 `virtual`).
- 표준 좌표계 이름:
  - `base`: 로봇 베이스 기준 좌표계
  - `ee`: E0509 플랜지 기준 좌표계
  - `cam_color_optical`: D455F color 광학 프레임(`+X` 우, `+Y` 하, `+Z` 전방)
  - `cam_depth_optical`: D455F depth 광학 프레임(`+X` 우, `+Y` 하, `+Z` 전방)
  - `marker_<id>`: 정면 인쇄물 기준 AprilTag 프레임(`+X` 우, `+Y` 상 `^TOP`, `+Z` 통 밖)
  - `bin_<id>_mouth`: 통 입구 중심 프레임(`+X` 우, `+Y` 통 안, `+Z` 상)

## 3. 파라미터(단위·기본값·근거)

| 항목 | 값/단위 | 근거 |
|---|---|---|
| 내부 물리 단위 | `m`, `s`, `rad`, `m/s`, `m/s²`, `quaternion (x, y, z, w)` | `PLAN.md` 0.2절 |
| 변환 표기 | `T_A_B` = `B → A` 동차변환 | `PLAN.md` 4.2절 |
| 현장 카메라 시리얼 | `341522302478` (구 시리얼 `313522301601` 거부) | `src/e0509_bringup/README.md` |
| ID–클래스 매핑 | `0: plastic`, `1: can`, `2: general` (`3: other`는 통 없음 → `HOLD`) | `PLAN.md` 1.1, 4.3절 |
| 제어기 주소(`real`) | `110.120.1.63:12345` (PC `enp129s0` `110.120.1.4/24`) | `src/e0509_bringup/README.md` |

## 4. 동작(상태·알고리즘)

1. 라운드 진행 결정은 `round_manager`(`sort_task`) 단일 주체만 수행하고, 로봇·그리퍼 구동 지령은 `sort_motion` 단일 executor만 발행한다.
2. `safety_supervisor`는 독립 프로세스로 허가 철회·정지 요청·`FAULT` 잠금을 행사하며 직접 구동 지령을 보내지 않는다.
3. Doosan `mm`/`deg`/Euler(ZYZ) 변환은 `sort_motion`의 `motion_adapter` 한 곳에서만 수행한다.
4. 모든 관측의 `header.stamp`는 영상 노출 시각(`t_capture`)을 보존한다. 변환·추론 지연 때문에 수신 시각으로 덮어쓰지 않는다.
5. `mock`·`virtual` 모드에서는 `/dsr01/*` 실기 제어기 접속 경로를 활성화하지 않는다. `real` 모드는 3단계로 구분한다: `G0a`(구동 없는 정적 검사·fixture·카메라 프로파일 확인) → `G0b` 및 최초 보정(방호 승인된 교시 좌표 무방출 전용, 비전 좌표 구동 금지) → 일반 `RunRound`(완성·해시 검증된 보정 필수).
6. ID–클래스 매핑(`0/1/2`)은 위치가 아닌 마커 ID 기준으로 고정되어 6순열 배치 변화에 불변이다.

## 5. 시간 제약(주기·제한시간)

- `real` 기동 시 `PRECHECK`에서 시리얼·보정 해시·실행 모드 확인을 완료해야 하며, 완료 전 구동 대기 시간 상한은 `TBD(측정 G0)`.
- 관절 상태 피드백 감시 주기는 `100 Hz` 기준(`SPEC-100`).

## 6. 실패 모드와 응답(중단 등급)

- `mock`/`virtual`에서 실기 지령 경로 활성화 시도 → 기동 즉시 거부(`L4`).
- 카메라 시리얼 불일치·구 보정 ID(`cal-2026-11-07-handeye-01`)·`SHA256SUMS` 변조 → 구동 거부·`FAULT`(`L4`).
- `other` 또는 미인식 입력을 `general`로 치환하려는 코드/설정 경로 → 테스트 실패 및 `HOLD`(`L2`).
- 오목표 선택, 타 통 잔류, 무허가 방출, 차폐 밖 이탈 중 하나라도 발생 → 즉시 전면 중단(`L4`), 축소·재시도 금지.

## 7. 성공 판정(측정 가능)

- REQ-SYS-001: 라운드 결정자 1개(`round_manager`), 구동 지령 소유자 1개(`sort_motion`), 독립 안전 거부권(`safety_supervisor`)을 유지한다. PASS: 정적 import/호출 검사에서 타 패키지의 `/dsr01/motion/*` 직접 호출 `0`건, `mock`/`virtual` 모드에서 실기 명령 발행 `0`건.
- REQ-SYS-002: 내부 코드와 메시지는 SI·quaternion·`T_A_B`(`B→A`)만 사용하고 Doosan 단위 변환은 `motion_adapter` 1곳에서만 수행한다. PASS: 단위 변환 왕복 테스트 오차 `≤ 1e-6 m` / `≤ 1e-6 rad`, 어댑터 외 `mm`/`deg`/ZYZ 변환 `0`건.
- REQ-SYS-003: 관측 메시지는 `t_capture` 노출 시각을 유지하고 `cam_color_optical`·`cam_depth_optical`·REP-103 축을 명시적으로 구분한다. PASS: 파이프라인 재생 시 입력 대비 `header.stamp` 변조 `0`건, 광학축 방향 단위 테스트 `100%` 통과.
- REQ-SYS-004: 비전 좌표 구동은 시리얼 `341522302478`과 `SHA256SUMS`가 검증된 신규 보정 패키지에서만 허용한다. PASS: 구 시리얼(`313522301601`)·구 보정 ID(`cal-2026-11-07-handeye-01`)·해시 변조 fixture에서 비전 구동 허용 `0`건.
- REQ-SYS-005: ID–클래스 매핑(`0=plastic`, `1=can`, `2=general`)은 6순열 배치에서 불변이며 공통 안전 불변조건 위반을 `0`건으로 유지한다. PASS: 6순열 계약 시험 매핑 오차 `0`건, 오목표 선택·타 통 잔류·무허가 방출·차폐 이탈 각 `0`건.

## 8. 검증 방법(TC ID, 게이트)

- `TC-SYS-001-01` (권한 단일화 정적 검사·`mock` 실기 차단) — `G0a`
- `TC-SYS-002-01` (SI/Doosan 변환 왕복) — `G0a`
- `TC-SYS-003-01` (`t_capture` 보존·광학축 변환) — `G0a`, `G2`
- `TC-SYS-004-01` (시리얼·해시·구 보정 거부) — `G0a`, `G2`
- `TC-SYS-005-01` (6순열 매핑 불변·공통 0건 불변조건) — `G3`, `G5`

## 9. 미결 사항

- `TBD(측정 G0)`: `legionpc` ROS 2 Jazzy 실행 환경의 `e0509_bringup` + `sort_*` 패키지 통합 빌드 결과 및 `real` 기동 `PRECHECK` 소요 시간.
- `TBD(측정 G0)`: 현장 PC–제어기 간 시계 동기 방식과 드리프트 상한.
