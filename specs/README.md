# specs

요구사항 명세 모음. 전체 계획은 `PLAN.md`, 실행 순서와 완료 기준은 `TODOs.md`에 둔다. 시험 케이스 원문은 추후 저장소 루트 `TEST_SPEC.md`에 작성하며, 각 SPEC은 `TC-*` ID만 참조한다.

## 파일

| 파일 | 범위 | REQ 영역 |
|---|---|---|
| `SPEC-000-system.md` | 워크스페이스 구성, 권한 단일화, SI·좌표·시각·보정 해시 규약 | `SYS` |
| `SPEC-010-interfaces.md` | msg/srv/action 스키마, 필수 키, TF/deadline, lifecycle, QoS | `IF` |
| `SPEC-100-task-safety.md` | 상태 머신, 중단 등급(`L4>L3>L2>L1`), `G0a`/`G0b` 안전·직결망·알람 | `ORC`, `ABT` |
| `SPEC-200-calibration.md` | D455F `1280×800`/`1280×720` 보정, Hand-Eye, `T_marker_mouth`, 마커·스캔 FOV | `CAL`, `MRK` |
| `SPEC-300-perception.md` | `YOLO11s-seg` 4클래스(`tools/yolo/`), OOD 보류, depth 폴백, 손목 단독 `VERIFY` | `VIS`, `VRF` |
| `SPEC-400-throwing-control.md` | 탄도·충돌·IK, 스플라인/DRL 능동 RH-P12 릴리즈, 오프라인 잔차표, `G1`–`G4` | `PLN`, `ROB`, `GRP` |
| `SPEC-500-mocks-records.md` | mock 대역·오류 주입·계약 시험, `trials.jsonl`·분위수·분모 규칙 | `MCK`, `REC` |

## 템플릿 (9개 절)

각 SPEC은 다음 9개 절을 모두 갖춘다. 실측 전 확정할 수 없는 값은 `TBD(측정 G0)`, `TBD(측정 G1)`, `TBD(측정 G2)`처럼 결정 게이트를 명시한다.

1. 목적·범위
2. 입력·출력(interface 버전)
3. 파라미터(단위·기본값·근거)
4. 동작(상태·알고리즘)
5. 시간 제약(주기·제한시간)
6. 실패 모드와 응답(중단 등급)
7. 성공 판정(측정 가능)
8. 검증 방법(TC ID, 게이트)
9. 미결 사항

## ID 체계 및 버전

- 요구사항: 줄 머리에 `- REQ-<영역>-<번호>: <내용>`(번호 3자리)으로 정의하며, 정량 합격 기준을 1개 이상 포함한다.
- 시험 케이스: `TC-<영역>-<REQ 번호>-<순번>`(예: `TC-CAL-003-01` → `REQ-CAL-003`).
- 영역 코드: `SYS`, `IF`, `ORC`, `ABT`, `CAL`, `MRK`, `VIS`, `VRF`, `PLN`, `ROB`, `GRP`, `MCK`, `REC`.
- 각 SPEC은 `v0.x` 버전과 변경 이력을 유지한다. 구현이 SPEC과 달라져야 하면 SPEC을 먼저 수정한다. 인터페이스(`SPEC-010`) 변경 시 mock과 계약 시험을 같은 변경 단위로 갱신한다.
