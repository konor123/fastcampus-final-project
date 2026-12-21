# SPEC-300 perception

- 버전: v0.3
- 근거: `PLAN.md` 1.1, 4.1, 4.3–4.4절, `tools/yolo/README.md`
- REQ 영역: `VIS`, `VRF`

## 변경 이력

| 버전 | 날짜 | 내용 |
|---|---|---|
| v0.3 | 2026-12-21 | PR #1 보정 디렉터리 경로 `cal/2026-12-21-handeye-341522302478/` 구체화 |
| v0.2 | 2026-12-21 | 임의 연속 위치 동적 `VERIFY` IK·가시성 마스크·깊이 광학축 `Z_cut`·상호 배타 판정 반영. 구 `REQ-VIS-009`·`REQ-VRF-001`–`003`·`006` 폐기 후 `REQ-VIS-010`·`REQ-VRF-007`–`010` 신설(스캔 유효성은 `SPEC-200` `MRK`로 단일화) |
| v0.1 | 2026-12-21 | 초안 작성(`YOLO11s-seg` 4클래스·`tools/yolo/` 연동, OOD 우선순위, depth 폴백, `VERIFY`) |

## 1. 목적·범위

`sort_perception`의 4클래스(`plastic`, `can`, `general`, `other`) 세그멘테이션, OOD/저신뢰 보류, 투명·정반사 depth 결손 폴백, 소형 시편 파지점 추정, 임의 연속 `BinPose` 기반 동적 `VERIFY` 사후 판정을 정의한다.

- 범위: `tools/yolo/` 학습·검증 연계, 인스턴스/장면 단위 `70/15/15` 분할, validation 전용 임계값 동결, `HOLD` 우선순위, depth 결손 폴백, 동적 `VERIFY` IK·가시 마스크·직전 점유 기준 영상·4종 상호 배타 판정(`IN`, `WRONG_BIN`, `MISS`, `UNKNOWN`).
- 범위 밖: 보정 산출·다중 시점 `SCAN_BINS`(`SPEC-200`), 탄도·DRL(`SPEC-400`), MJX·RL(`SPEC-410`).

## 2. 입력·출력(interface 버전)

- 기준 인터페이스: `SPEC-010` schema `v0.2`.
- 입력: D455F color `1280×800@30`, depth `1280×720@30`(또는 `SPEC-200` 확정 aligned), `cal/2026-12-21-handeye-341522302478/`, `/bins`(`BinMap`), `/dsr01/joint_states`, `VERIFY` 직전 점유 기준 영상.
- 학습 산출물: `download_meta.json`, `dataset_report.json`, `prepare_manifest.json`, `train_summary.json`, 별도 `dataset_manifest.json`·split hash·`thresholds-v1.yaml`·`model-meta.yaml`.
- 출력 토픽: `/detections`(`ObjectDetectionArray`), `/throw_result`(`ThrowResult`).

## 3. 파라미터(단위·기본값·근거)

| 파라미터 | 기본값/단위 | 근거 |
|---|---|---|
| 모델 / 입력 | `YOLO11s-seg`, `640×640` letterbox(color `120 px` 패딩) | `PLAN.md` 4.3절, `tools/yolo/` |
| 클래스 | `0: plastic`, `1: can`, `2: general`, `3: other` | `PLAN.md` 4.3절 |
| 데이터 분할 | 물체 인스턴스·장면 단위 `70 / 15 / 15` (프레임 랜덤 금지) | `PLAN.md` 4.3절 |
| `confidence τ` / `margin` | `TBD(실측 Phase 3)` (초기 `0.75–0.85` / `0.15–0.20`) | `PLAN.md` 4.3절 |
| `depth_invalid_ratio` | `TBD(실측 Phase 3)` (초기 `0.30–0.40`) | `PLAN.md` 4.3절 |
| 파지점 표준편차 / 최대 폭 | `≤ 0.015 m` / `≤ 0.106 m`(RH-P12 행정) | `PLAN.md` 1.1, 4.3절 |
| 다수결 윈도우 | `5`프레임(`≥ 2`표 불일치 시 `HOLD`) | `PLAN.md` 4.3절 |
| 통 기하 (`mouth` 프레임) | 바닥 `z = −0.380 m`, 반폭 `a = 0.125 m` | 확정 치수 |
| `VERIFY` 깊이 컷오프 | `Z_cut = max(0.520 m, Z_active) + 0.050 m` | D400 데이터시트 |
| `VERIFY` 관측 타이밍 | 예상 도착 `+1.0 s` 뒤 `0.5 s` 간격 `2`회 | `PLAN.md` 4.4절 |

## 4. 동작(상태·알고리즘)

### 4.1 학습 파이프라인 (`tools/yolo/` 연계)

1. `tools/yolo/download_roboflow.py` + `inspect_dataset.py --dedup-splits`로 `plastic`/`can` 2클래스 베이스라인 손상·중복·누수를 제거하고, `legionpc` RTX 5070 Ti(`tools/yolo/setup_legionpc_env.sh`)에서 스모크 학습을 검증한다.
2. 대표 시편 동결 후 현장 D455F 탑뷰 4클래스 세그멘테이션 데이터를 결합한다. `inspect_dataset.py --schema 4class`는 bbox를 polygon으로 변환하지 않으므로, 병합 전 bbox 라벨을 재라벨링하거나 제외하고 4종 실제 polygon 및 인스턴스·장면 분리를 감사한다. 실행: `inspect_dataset.py <병합셋> --schema 4class --prepare-out <출력> --dedup-splits`.
3. 학습용 `<출력>/data.yaml`에서 `test:` 키를 제거한 뒤 `train_yolo.py --data <출력>/data.yaml --model yolo11s-seg.pt --export-onnx`를 실행한다. OOD 점수 수식, `τ`, `margin`은 validation split에서만 보정해 `thresholds-v1.yaml`로 동결하고 `test` split은 동결 후 전용 평가에서만 1회 사용한다.

### 4.2 `HOLD` 우선순위 및 Depth 결손 폴백

어떤 실패에서도 `general`로 대체하지 않는다.

1. `other` 출력 → 2. OOD 점수 초과(`thresholds-v1.yaml`) → 3. `confidence < τ` → 4. `top1 − top2 margin` 미달 → 5. 다중 병합/경계 걸림 → 6. 기하/파지 폭(`> 106 mm`) 불일치 → 7. `5`프레임 다수결 `≥ 2`표 불일치.

마스크 내 무효 depth 비율이 임계값 이상이면 RANSAC 평면 + RGB 광선 교차 → 빈 작업대 RGB 배경 차분 → 클래스 치수 prior → 필요 시 `±150–200 mm` 측방 `2–3`시점 융합을 수행한다(`σ > 15 mm` 시 `HOLD`, `Min-Z` 미만 점 폐기).

### 4.3 임의 위치 동적 `VERIFY`

1. **가시성 필요조건 및 깊이 범위:** `mouth` 프레임에서 광학 중심 `C = (c_x, c_y, h_c)`로부터 바닥 점 `B = (b_x, b_y, −D)` 광선이 입구를 지나는 조건은 `r_xy = (D C_xy + h_c B_xy)/(D + h_c)`, 네 모서리 여유 `m` 확보 조건은 `|c_i| ≤ a − m(1 + h_c/D)`이다(예: `h_c = 0.30 m`, `m = 10 mm` 시 약 `107 mm`). 각 점의 depth 광학축 `Z ≥ Z_cut`을 검사하되, 근거리 림은 RGB+기하로 정렬하고 깊이 증거는 바닥·시편에 한정한다.
2. **동적 관측 IK 및 기준 영상:** 임의 `BinPose`마다 `T_base_ee* = T_base_mouth T_mouth_color* inverse(T_ee_color)`를 풀어 단일(부족 시 2시점 합집합) 관측 자세와 가시 마스크를 생성해 `VerifyPlan`을 만든다. 6순서 최소 이동 경로로 세 통을 빈손 순회해 동일 관절·수동 노출·화이트밸런스로 `map_revision`에 묶인 **직전 점유 기준 영상**을 저장한다.
3. **투척 후 판정 및 동선:** 도착 `+1.0 s` 뒤 `0.5 s` 간격 `2`회 정지 촬영한다. 방문 순서는 **목표 통 → 최근접 타 통 → 잔여 통**(목표 `IN` 확증 시 조기 종료 가능). 통별 `NEW / CLEAR / UNCERTAIN`을 조합해 상호 배타 판정을 반환한다:
   - `IN`: 목표 통 `2/2` 동일 신규 잔류 확증, 모순 없음(생략된 타 통 관측 비트 그대로 보존)
   - `WRONG_BIN`: 목표 통 신규 잔류 없음 + 타 통 한 곳 `2/2` 확증(ID·방문 순서 기록)
   - `MISS`: 세 통 모두 검증 가능한 가시 범위에서 신규 잔류 없음
   - `UNKNOWN`: 복수 통 동시 변화, 지도 불일치, 1회 관측, 목표 불명확한 타 통 변화, 부재 판정에 필요한 사각/미관측 영역 존재

## 5. 시간 제약(주기·제한시간)

- `DETECT` 및 동적 `VERIFY` 단계 소요시간(3통 기준 영상 + 투척 후 방문 동선): `TBD(실측 Phase 3)` / `TBD(실측 Phase 4)`.

## 6. 실패·결과 코드와 응답

- `other`/OOD/저신뢰/마진 미달/다수결 불일치 → `HOLD`(`OOD_OR_LOW_CONF`).
- 원해상도 마스크·파지 입력 누락·단위 오류 → 조용한 대체 금지, `HOLD`.
- 평면 추정 실패 또는 다시점 `σ > 15 mm` → `HOLD`.
- `VERIFY` 가시성 부족·가림·정렬 오차 초과·1회 관측 → `UNKNOWN`(자동 성공·자동 재투척 금지).
- 타 통 신규 잔류 확증 → `WRONG_BIN`.

## 7. 성공 판정(측정 가능)

- REQ-VIS-001: `YOLO11s-seg` 4클래스를 `tools/yolo/` 파이프라인으로 학습하고 물체 인스턴스·장면 단위 `70/15/15` 분할을 유지한다. PASS: 프레임 랜덤 분할 `0`건, split 간 누출 `0`건, 클래스별 test 전용 `≥ 1`종, `general` test `N ≥ 30`, OOD test `N ≥ 40`(최종 `N ≥ 60`).
- REQ-VIS-002: OOD 점수 수식·`τ`·`margin`을 validation split에서만 보정해 `thresholds-v1.yaml` 해시로 동결한다. PASS: 미지 `N ≥ 40`(최종 `N ≥ 60`) 보류 `≥ 95%`, `general` `N ≥ 30` 오분류 `0`건(목표), test 재조정 `0`회.
- REQ-VIS-003: 4.2절 `HOLD` 우선순위를 엄수하고 미인식 입력의 `general` 폴백을 금지한다. PASS: 주입 시험 `100%` `HOLD`, 5프레임 중 `≥ 2`표 불일치 `100%` 보류, `general` 폴백 `0`건.
- REQ-VIS-004: depth 무효 비율 초과 시 RANSAC 평면+RGB 차분+치수 prior+다시점 폴백을 수행한다. PASS: `σ ≤ 15 mm`일 때만 `PICK` 허용, `σ > 15 mm` `100%` `HOLD`.
- REQ-VIS-005: 활성 `1280×720` depth `Min-Z` 미만 점으로 파지 좌표를 갱신하지 않는다. PASS: 컷오프 미만 주입 점 폐기 `100%`.
- REQ-VIS-006: 소형 시편(`≤ 80–100 mm`)이 최소 크기 미달 시 원해상도 ROI 재추론 또는 `HOLD`한다. PASS: 파지 폭 `> 106 mm` 거부 `100%`, 소형 미달 강제 파지 `0`건.
- REQ-VIS-007: `ObjectDetection`은 `bbox`·`mask`·`mask_area_px`·`depth_invalid_ratio`·`depth_valid_ratio`·`confidence`·`margin`·`ood_score`·`reject_reason`을 포함한다. PASS: 필수 필드 누락 `0`건.
- REQ-VIS-008: YOLO만 `640×640` letterbox(`120 px` 패딩)로 추론하고 bbox·마스크·파지점은 원해상도 `1280×800`으로 역변환한다. PASS: 역변환 최대 오차 `≤ 1 px`, `640` 축소 영상 PnP `0`건.
- REQ-VIS-010: 원해상도 마스크·파지 폭/전류 입력 누락 또는 단위 오류 시 조용한 기본값 대체를 금지하고 유효성 비트를 전파한다. PASS: 결측·단위 오류 주입 시험에서 묵시적 대체 `0`건.
- REQ-VRF-004: 무광 라이너·수동 노출/WB·광도 정규화·벽/림 hotspot 제외·RGB/depth 높이 증거 일관성을 적용한다. PASS: 그림자·정반사 단독 대조군 오판 `IN` `0`건.
- REQ-VRF-005: 투명·정반사·소형 시편에서 증거 부족 시 `IN` 대신 `UNKNOWN`을 반환한다. PASS: 소형·투명·정반사 부정 대조군 `N ≥ 30` 오판 `IN` `0`건.
- REQ-VRF-007: 임의 `BinPose`로부터 가시성 조건(`|c_i| ≤ a − m(1 + h_c/D)`)과 `Z ≥ Z_cut`을 만족하는 통별 동적 IK와 가시 마스크를 산출하고 `6`순서 최소 이동 경로를 생성한다. PASS: `h_c = 0.30 m`, `m = 10 mm` 예제 한도(`107.11 mm`) 회귀 일치, 사각 잔여 통 부재 판정 허용 `0`건.
- REQ-VRF-008: 직전 점유 기준 영상의 `map_revision`·관절 자세·노출/WB가 일치할 때만 전후 차분을 채택한다. PASS: `map_revision` 불일치 기준 영상 채택 `0`건, 정렬 오차 목표 `p95 ≤ 2 px`·`≤ 5 mm`.
- REQ-VRF-009: `IN`/`WRONG_BIN`/`MISS`/`UNKNOWN` 상호 배타 판정 규칙을 준수하고 통제 장면(빈 통, 누적 `0–3`개, 타 통 배치)에서 검증한다. PASS: 경계 fixture 일치 `100%`, 누적 `0–3`개 오판 `IN` `0`건, 빈 통 대조군 `N ≥ 30` 오판 `IN` `0`건.
- REQ-VRF-010: 부재 판정에 필요한 사각 영역 또는 타 통 미관측 상태에서 `MISS`를 확정하지 않고 `UNKNOWN`으로 반환한다. PASS: 사각·미관측 주입 시험에서 `MISS` 확정 `0`건.

## 8. 검증 방법 및 데이터 분할

- `TC-VIS-001-01`–`TC-VIS-008-01`, `TC-VIS-010-01` (4클래스 누수·임계값 동결·`HOLD` 우선순위·depth 폴백·역변환·결측 차단) — Phase 3 `[ON]`/`[OFF]`
- `TC-VRF-004-01`, `TC-VRF-005-01`, `TC-VRF-007-01`–`TC-VRF-010-01` (동적 IK·`107.11 mm` 가시성·`map_revision` 일치·4종 판정·사각 `MISS` 차단) — Phase 1 `[ON]`, Phase 3 `[ON]`/`[OFF]`, Phase 4 `[OFF]`

## 9. 미결 사항

- `TBD(실측 Phase 3)`: `confidence τ`, `margin`, OOD 수식·임계값, `depth_invalid_ratio`, RANSAC 기준, 추론 백엔드(ONNX/TensorRT/OpenVINO) parity(`≥ 99%` 목표).
- `TBD(실측 Phase 3)`: 동적 `VERIFY` 정착 시간·ROI 가시율·누적 물체 검출 recall·그림자/반사 정합 오차.
