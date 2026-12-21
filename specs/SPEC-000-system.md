# SPEC-000 system

- 버전: v0.3
- 근거: `PLAN.md` 0, 1, 3절
- REQ 영역: `SYS`

## 변경 이력

| 버전 | 날짜 | 내용 |
|---|---|---|
| v0.3 | 2026-12-21 | PR #1(`cal/2026-12-21-handeye-341522302478/`, `tools/handeye/`) 반영 및 ROS 프레임명(`link_6`, `camera_color_optical_frame`, `camera_depth_optical_frame`)·`DRCF_VER=2` 빌드 정합화 |
| v0.2 | 2026-12-21 | 임의 연속 통 위치·D455F 단독 관측 출처·MuJoCo(MJX) `sim/mujoco_throw/` 반영. `REQ-SYS-001`/`005` 폐기 후 `REQ-SYS-006`/`007`/`008` 신설 |
| v0.1 | 2026-12-21 | 초안 작성(패키지 6종, 권한 단일화, SI·시각·`T_A_B` 규약, 보정 해시 강제) |

## 1. 목적·범위

AI 기반 쓰레기 분리배출 투척 로봇 전체에 공통으로 적용되는 시스템 경계, 주체 단일화, 단위·좌표·시각 규약, 보정 해시 강제, 관측 출처 계약을 정의한다.

- 범위: ROS 2 Jazzy 패키지 6종(`e0509_bringup`, `sort_interfaces`, `sort_perception`, `sort_motion`, `sort_task`, `sort_mocks`), 시뮬레이션·학습 디렉터리(`sim/mujoco_throw/`), 보조 도구(`tools/handeye/`, `tools/generate_markers.py`, `tools/yolo/`), 실행 프로필(`mock`/`virtual`/`real`), SI·`T_A_B`·`t_capture` 규약, 실기/시뮬레이션 데이터 경계.
- 범위 밖: 메시지 필드·QoS(`SPEC-010`), 상태 머신(`SPEC-100-task.md`), 보정·스캔 절차(`SPEC-200`), 검출·동적 `VERIFY`(`SPEC-300`), 연속 ODE·스플라인/DRL(`SPEC-400`), MJX·잔차 RL·적응(`SPEC-410`), 기록 스키마(`SPEC-500`).

## 2. 입력·출력(interface 버전)

- 기준 인터페이스: `SPEC-010` schema `v0.2`.
- 실행 프로필 인자: `mode:=mock|virtual|real` (`e0509_bringup` 기본값 `virtual`).
- 표준 좌표계 이름:
  - `base`: 로봇 베이스 기준 좌표계
  - `link_6`: E0509 플랜지 기준 좌표계(약칭 `ee`, 제어기 TCP 미설정 시 `posx` 기준)
  - `camera_color_optical_frame`: D455F color 광학 프레임(`+X` 우, `+Y` 하, `+Z` 전방)
  - `camera_depth_optical_frame`: D455F depth 광학 프레임(`+X` 우, `+Y` 하, `+Z` 전방)
  - `marker_<id>`: 정면 인쇄물 기준 AprilTag 프레임(`+X` 우, `+Y` 상 `^TOP`, `+Z` 통 밖)
  - `bin_<id>_mouth`: 통 입구 중심 프레임(`+X` 우, `+Y` 통 안, `+Z` 상)

## 3. 파라미터(단위·기본값·근거)

| 항목 | 값/단위 | 근거 |
|---|---|---|
| 내부 물리 단위 | `m`, `s`, `rad`, `m/s`, `m/s²`, `quaternion (x, y, z, w)` | `PLAN.md` 0.2절 |
| 변환 표기 | `T_A_B` = `B → A` 동차변환 | `PLAN.md` 0.2절 |
| 현장 카메라 시리얼 | `341522302478` (구 시리얼 `313522301601` 거부) | `src/e0509_bringup/README.md` |
| 보정 패키지 | `cal/2026-12-21-handeye-341522302478/` (`SHA256SUMS` 동결) | `cal/2026-12-21-handeye-341522302478/README.md` |
| 로봇 드라이버 빌드 | `doosan-robot2` `dade65d` (`DRCF_VER=2` 필수) | `tools/handeye/README.md` |
| ID–클래스 매핑 | `0: plastic`, `1: can`, `2: general` (`3: other`는 통 없음 → `HOLD`) | `PLAN.md` 1.1, 4.3절 |
| 제어기 주소(`real`) | `110.120.1.63:12345` (PC `enp129s0` `110.120.1.4/24`) | `src/e0509_bringup/README.md` |

## 4. 동작(상태·알고리즘)

1. 라운드 진행 결정은 `round_manager`(`sort_task`) 단일 주체만 수행하고, 로봇·그리퍼 구동 지령은 `sort_motion` 단일 executor만 발행한다.
2. Doosan `mm`/`deg`/Euler(ZYZ) 변환은 `sort_motion`의 `motion_adapter` 한 곳에서만 수행한다.
3. 모든 관측의 `header.stamp`는 영상 노출 시각(`t_capture`)을 보존하며, 수신·추론 완료 시각으로 덮어쓰지 않는다.
4. `mock`·`virtual` 모드와 `sim/mujoco_throw/` 학습 스크립트에서는 `/dsr01/*` 실기 접속 경로를 활성화하지 않는다.
5. ID–클래스 매핑(`0/1/2`)은 배치 위치가 아닌 마커 ID 기준으로 고정되어 연속 이동 및 6순열 교환에서 불변이다.
6. 정책 입력에는 D455F·E0509·RH-P12에서 실측 가능한 값과 동일 버전 계획기 출력만 허용하며, 시뮬레이션 잠재 참값(실제 질량, 참 `k`, 분리 시각 등)은 절대 유입하지 않는다.

## 5. 시간 제약(주기·제한시간)

- `real` 기동 시 `PRECHECK`에서 카메라 시리얼·보정 해시·정책/편향 해시·실행 모드를 검증하며, 소요 시간은 `TBD(실측 Phase 0)`.
- `sim/mujoco_throw/` 오프라인 학습·평가와 실기 ROS 2 런타임은 프로세스를 분리한다.

## 6. 실패·결과 코드와 응답

- `mock`/`virtual`/학습 스크립트의 실기 `/dsr01/*` 호출 시도 → 기동 즉시 거부(`ERROR`).
- 카메라 시리얼 불일치·구 보정 ID(`cal-2026-11-07-handeye-01`)·`SHA256SUMS` 변조 → 구동 거부(`ERROR`).
- `other` 또는 미인식 입력을 `general`로 치환하려는 경로 → 테스트 실패 및 `HOLD`.
- 정책 입력에 금지 필드 포함 → 로더 예외 및 배포 차단(`ERROR`).

## 7. 성공 판정(측정 가능)

- REQ-SYS-002: 내부 코드와 메시지는 SI·quaternion·`T_A_B`(`B→A`)만 사용하고 Doosan 단위 변환은 `motion_adapter` 1곳에서만 수행한다. PASS: 단위 변환 왕복 테스트 오차 `≤ 1e-6 m` / `≤ 1e-6 rad`, 어댑터 외 `mm`/`deg`/ZYZ 변환 `0`건.
- REQ-SYS-003: 관측 메시지는 `t_capture` 노출 시각을 유지하고 `camera_color_optical_frame`·`camera_depth_optical_frame`·REP-103 축을 명시적으로 구분한다. PASS: 파이프라인 재생 시 입력 대비 `header.stamp` 변조 `0`건, 광학축 방향 단위 테스트 `100%` 통과.
- REQ-SYS-004: 비전 좌표 구동은 시리얼 `341522302478`과 `SHA256SUMS`가 검증된 신규 보정 패키지에서만 허용한다. PASS: 구 시리얼(`313522301601`)·구 보정 ID(`cal-2026-11-07-handeye-01`)·해시 변조 fixture에서 비전 구동 허용 `0`건.
- REQ-SYS-006: 라운드 결정자(`round_manager`)와 구동 주체(`sort_motion`)를 각 1개로 단일화하고 `mock`/`virtual`/`sim`의 실기 호출을 차단한다. PASS: 정적 import/호출 검사에서 타 패키지의 `/dsr01/motion/*` 직접 호출 `0`건, `mock`/`virtual`/`sim` 실기 명령 발행 `0`건.
- REQ-SYS-007: ID–클래스 매핑(`0=plastic`, `1=can`, `2=general`)은 임의 연속 이동 및 6순열 교환에서 불변이다. PASS: 연속 좌표 이동·교환 계약 시험 매핑 오류 `0`건.
- REQ-SYS-008: 실기·시뮬레이션 정책 입력의 금지 필드(잠재 참값) 유입을 차단한다. PASS: 스키마 감사에서 실제 정책 입력 내 금지 필드 `0`개, `general` 기본값 폴백 `0`건.

## 8. 검증 방법 및 데이터 분할

- `TC-SYS-002-01` (SI/Doosan 변환 왕복) — Phase 0 `[ON]`
- `TC-SYS-003-01` (`t_capture` 보존·광학축 변환) — Phase 0 `[ON]`, Phase 1 `[OFF]`
- `TC-SYS-004-01` (시리얼·해시·구 보정 거부) — Phase 0 `[ON]`, Phase 1 `[OFF]`
- `TC-SYS-006-01` (권한 단일화·`mock`/`sim` 실기 차단) — Phase 0 `[ON]`
- `TC-SYS-007-01` (연속 이동·6순열 ID 불변) — Phase 0 `[ON]`, Phase 4 `[OFF]`
- `TC-SYS-008-01` (정책 입력 금지 필드 차단) — Phase 2 `[ON]`

## 9. 미결 사항

- `TBD(실측 Phase 0)`: `legionpc` ROS 2 Jazzy + `sort_*` 통합 빌드 결과 및 `real` 기동 `PRECHECK` 소요 시간.
- `TBD(실측 Phase 0)`: PC–제어기 시계 동기 방식과 드리프트 상한.
