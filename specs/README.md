# specs

요구사항 명세 모음. 전체 계획은 `PLAN.md`, 실행 순서와 완료 기준은 `TODOs.md`에 둔다. 시험 케이스 원문은 추후 저장소 루트 `TEST_SPEC.md`에 작성하며, 각 SPEC은 `TC-*` ID만 참조한다.

## 파일

| 파일 | 범위 | REQ 영역 |
|---|---|---|
| `SPEC-000-system.md` | 워크스페이스 구성, 권한 단일화, SI·좌표·시각·보정 해시·관측 출처 규약 | `SYS` |
| `SPEC-010-interfaces.md` | msg/srv/action 스키마(`v0.2`), 공통 키, TF/deadline, lifecycle, QoS | `IF` |
| `SPEC-100-task.md` | 상태 머신, 지도 미완성·계획 불가·판정 불능 처리, 직결망·알람 | `ORC` |
| `SPEC-200-calibration.md` | D455F `1280×800`/`1280×720` 보정, Hand-Eye, `T_marker_mouth`, 다중 시점 `SCAN_BINS` | `CAL`, `MRK` |
| `SPEC-300-perception.md` | `YOLO11s-seg` 4클래스(`tools/yolo/`), OOD 보류, depth 폴백, 동적 `VERIFY` | `VIS`, `VRF` |
| `SPEC-400-throwing-control.md` | 연속 2차 압력항력 ODE, `W_throw∩W_verify`, 스플라인/DRL 능동 RH-P12 제어 | `PLN`, `ROB`, `GRP` |
| `SPEC-410-sim-rl.md` | MuJoCo(MJX) 6-DOF DR 환경, `CEM→1-step PPO` 잔차 정책, `10–30`회 이진 편향 적응 | `SIM`, `POL`, `ADP` |
| `SPEC-500-mocks-records.md` | mock 대역·시나리오 주입·계약 시험, `trials.jsonl`/`sim_trials.jsonl` 분리·지표 | `MCK`, `REC` |

## 템플릿 (9개 절)

각 SPEC은 다음 9개 절을 모두 갖춘다. 실측 전 확정할 수 없는 값은 `TBD(실측 <단계>)`(예: `TBD(실측 Phase 1)`, `TBD(실측 Phase 2)`)처럼 결정 단계를 명시한다.

1. 목적·범위
2. 입력·출력(interface 버전)
3. 파라미터(단위·기본값·근거)
4. 동작(상태·알고리즘)
5. 시간 제약(주기·제한시간)
6. 실패·결과 코드와 응답
7. 성공 판정(측정 가능)
8. 검증 방법 및 데이터 분할
9. 미결 사항

## ID 체계 및 버전

- 요구사항: 줄 머리에 `- REQ-<영역>-<번호>: <내용>`(번호 3자리)으로 정의하며, 정량 합격 기준을 1개 이상 포함한다. 의미가 바뀐 요구사항은 구 번호를 각 파일의 변경 이력에 폐기 표시하고 새 번호를 발급한다.
- 시험 케이스: `TC-<영역>-<REQ 번호>-<순번>`(예: `TC-SIM-001-01` → `REQ-SIM-001`).
- 영역 코드(15개): `SYS`, `IF`, `ORC`, `CAL`, `MRK`, `VIS`, `VRF`, `PLN`, `ROB`, `GRP`, `SIM`, `POL`, `ADP`, `MCK`, `REC`.
- 각 SPEC은 `v0.x` 버전과 변경 이력을 유지한다. 인터페이스(`SPEC-010` schema `v0.2`) 변경 시 mock과 계약 시험을 같은 변경 단위로 갱신한다.
