# SPEC-300 perception

- 버전: v0.1
- 근거: `PLAN.md` 1.1, 4.1–4.4절, `tools/yolo/README.md`
- REQ 영역: `VIS`, `VRF`

## 변경 이력

| 버전 | 날짜 | 내용 |
|---|---|---|
| v0.1 | 2026-12-21 | 초안 작성(`YOLO11s-seg` 4클래스·`tools/yolo/` 연동, OOD 우선순위, depth 폴백, 손목 단독 직전 기준 `VERIFY`) |

## 1. 목적·범위

`sort_perception`의 4클래스(`plastic`, `can`, `general`, `other`) 세그멘테이션, OOD/저신뢰 보류, 투명·정반사 depth 결손 폴백, 소형 시편 파지점 추정, 손목 카메라 단독 `VERIFY` 사후 판정을 정의한다.

- 범위: `tools/yolo/` 학습·검증 파이프라인 연계, 인스턴스/장면 단위 `70/15/15` 분할, validation 전용 임계값 동결, `HOLD` 우선순위, depth 결손 폴백, 직전 점유 기준 영상 기반 `VERIFY`, 누적 `0–3`개·`WRONG_BIN` 판정.
- 범위 밖: 보정 산출·마커 PnP 규칙(`SPEC-200`), 탄도·DRL 제어(`SPEC-400`).

## 2. 입력·출력(interface 버전)

- 기준 인터페이스: `SPEC-010` schema `v0.1`.
- 입력: D455F color `1280×800@30`, depth `1280×720@30`(또는 `SPEC-200` 확정 aligned), `cal/<date>-handeye-341522302478/`, `/dsr01/joint_states`, `VERIFY` 직전 점유 기준 영상.
- 학습 산출물(`tools/yolo/` 및 별도 생성): `download_meta.json`, `dataset_report.json`, `prepare_manifest.json`(`inspect_dataset.py` 출력), `train_summary.json`; 별도 생성 `dataset_manifest.json`·split hash·`thresholds-v1.yaml`(해시 고정)·`model-meta.yaml`(letterbox manifest 해시 포함).
- 출력 토픽: `/detections`(`ObjectDetectionArray`), `/throw_result`(`ThrowResult`), `/bins`(`BinMap`, `SPEC-200` 규칙).

## 3. 파라미터(단위·기본값·근거)

| 파라미터 | 기본값/단위 | 근거 |
|---|---|---|
| 모델 / 입력 | `YOLO11s-seg`, `640×640` letterbox(color `120 px` 패딩) | `PLAN.md` 4.3절, `tools/yolo/` |
| 클래스 | `0: plastic`, `1: can`, `2: general`, `3: other` | `PLAN.md` 4.3절 |
| 데이터 분할 | 물체 인스턴스·장면 단위 `70 / 15 / 15` (프레임 랜덤 금지) | `PLAN.md` 4.3절 |
| `confidence τ` / `margin` | `TBD(측정 G2)` (초기 `0.75–0.85` / `0.15–0.20`) | `PLAN.md` 4.3절 |
| `depth_invalid_ratio` | `TBD(측정 G2)` (초기 `0.30–0.40`) | `PLAN.md` 4.3절 |
| 다시점 측방 오프셋 | `±0.150–0.200 m`, 2–3시점 | `PLAN.md` 4.3절 |
| 파지점 표준편차 / 최대 폭 | `≤ 0.015 m` / `≤ 0.106 m`(RH-P12 행정) | `PLAN.md` 1.1, 4.3절 |
| 다수결 윈도우 | `5`프레임(`≥ 2`표 불일치 시 `HOLD`) | `PLAN.md` 4.3절 |
| `VERIFY` 관측 타이밍 | 예상 도착 `+1.0 s` 뒤 `0.5 s` 간격 `2`회 | `PLAN.md` 4.4절 |

## 4. 동작(상태·알고리즘)

### 4.1 학습 파이프라인 (`tools/yolo/` 연계)

1. `tools/yolo/download_roboflow.py` + `inspect_dataset.py --dedup-splits`로 `plastic`/`can` 2클래스 베이스라인의 손상·중복·누수를 제거하고, `legionpc` RTX 5070 Ti(`tools/yolo/setup_legionpc_env.sh`)에서 스모크 학습을 검증한다.
2. 대표 시편 동결 후 현장 D455F 탑뷰 `plastic`/`can`/`general`/`other` 세그멘테이션 데이터를 결합한다. `inspect_dataset.py --schema 4class`는 **기존 좌표를 유지하며 bbox를 polygon으로 변환하지 않으므로**, 병합 전 bbox 라벨은 재라벨링하거나 제외하고 4종 실제 polygon 분포 및 인스턴스·장면 분리를 별도 감사한다. 실행: `inspect_dataset.py <병합셋> --schema 4class --prepare-out <출력> --dedup-splits` (`prepare_manifest.json` 생성).
3. `train_yolo.py`는 `data.yaml`에 `test:` 키가 있으면 학습 직후 자동 평가하므로, **학습용 `<출력>/data.yaml`에서 `test:` 키를 제거**한 뒤 `train_yolo.py --data <출력>/data.yaml --model yolo11s-seg.pt --export-onnx`를 실행한다. OOD 점수 수식(예: energy/feature-distance), `τ`, `margin`은 validation split에서만 보정해 `thresholds-v1.yaml`로 동결하고 `dataset_manifest.json`·`model-meta.yaml`을 별도 생성하며, `test` split은 동결 후 전용 평가에서만 1회 연다.

### 4.2 `HOLD` 우선순위 및 Depth 결손 폴백

`HOLD` 판정 우선순위는 아래 순서를 엄수하며, 어떤 실패에서도 `general`로 대체하지 않는다.

1. `other` 출력
2. OOD 점수 초과(`thresholds-v1.yaml`)
3. `confidence < τ`
4. `top1 − top2 margin < 임계값`
5. 다중 물체 병합 또는 화면 경계 걸림
6. 기하/파지 폭(`> 106 mm`) 불일치
7. `5`프레임 시간 다수결 `≥ 2`표 불일치

투명 미니 PET·정반사 미니 캔에서 마스크 내 무효 depth 비율이 임계값 이상이면 다음 폴백을 수행한다.

1. 빈 작업대 ROI RANSAC 평면(`inlier`/RMS `TBD(측정 G2)`) + RGB 광선 교차로 바닥 접촉점 추정
2. 빈 작업대 RGB 배경 차분으로 실루엣 보강(그림자 영역 제외, 조명 변화 시 기준 영상 무효화)
3. 클래스 치수 prior(`≤ 80–100 mm`, 폭 `50–70 mm`)로 파지 높이 산출
4. 필요 시 충돌·사이클 예산 검사 후 `±150–200 mm` 측방 2–3시점 융합
5. 파지점 표준편차 `> 15 mm`이면 `HOLD`; 활성 `1280×720` depth `Min-Z` 미만 점은 무조건 폐기.

### 4.3 손목 카메라 단독 `VERIFY`

- 빈 통 기준 영상은 최초 설치·보정에만 사용한다. 매 라운드 `MAP_LOCKED`에서 빈손으로, 투척 후와 **동일한 `VERIFY` 관절 자세·수동 노출·화이트밸런스**에서 각 통의 직전 점유 기준 영상을 저장한다.
- 태그 스캔 자세와 통 내부 관측 자세를 분리하고, 바닥·가장자리 가시 마스크 및 카메라–바닥 거리 `≥ 활성 Min-Z + 50 mm`를 만족해야 한다.
- 투척 후 예상 도착 `+1.0 s` 뒤 `0.5 s` 간격 2회 정지 촬영해 고정 슬롯·`t_capture` TF(및 가시 시 마커)로 정렬하고, 무광 라이너 ROI에서 광도 정규화·벽/림 hotspot 제외·RGB/depth 높이 증거 일관성 검사로 신규 잔류를 판정한다.
- 상호 배타 규칙: 타 통 신규 잔류 확증 즉시 `WRONG_BIN`(`L4`), 목표 `2/2` 확증 시 `IN`, 그 외 **타 통 미관측은 `UNKNOWN`**, **전 통 관측 완료 후 신규 잔류 없음만 `MISS`**다.

## 5. 시간 제약(주기·제한시간)

- `DETECT` 단계 예산: `≤ 4 s`(초기값, `PLAN.md` 6.4절).
- `VERIFY` + `PARK` 단계 예산: `≤ 10 s`(초기값, `PLAN.md` 6.4절).
- 소형 시편 추론 지연(`legionpc` GPU 기준) 및 `±150–200 mm` 다시점 추가 시간: `TBD(측정 G2)`.

## 6. 실패 모드와 응답(중단 등급)

- `other`/OOD/저신뢰/마진 미달/다수결 불일치 → `HOLD`(`L2`), 파지·투척 금지.
- 실제 유리병·건전지·공구 OOD는 구동 분리 인지 시험에만 사용, 라이브 시연은 안전한 대체 OOD 시편 사용(미승인 파지·방출 `0`건).
- 빈 작업대 평면 추정 실패 또는 다시점 불일치(`σ > 15 mm`) → `HOLD`(`L2`).
- `VERIFY` 시 조명 급변·정렬 오차 초과·ROI 가림 초과·타 통 미관측 → `UNKNOWN`(자동 성공·자동 재투척 금지).
- 타 통 신규 잔류 확증(`WRONG_BIN`) → 즉시 `L4`/`FAULT`.

## 7. 성공 판정(측정 가능)

- REQ-VIS-001: `YOLO11s-seg` 4클래스(`plastic`, `can`, `general`, `other`)를 `tools/yolo/` 파이프라인으로 학습하고 물체 인스턴스·장면 단위 `70/15/15` 분할을 유지한다. PASS: 프레임 랜덤 분할 `0`건, split 간 누출 `0`건, 클래스별 test 전용 `≥ 1`종, `general` test `N ≥ 30`, OOD test `N ≥ 40`(최종 `G4` `N ≥ 60`).
- REQ-VIS-002: OOD 점수 수식·`τ`·`margin`을 validation split에서만 보정해 `thresholds-v1.yaml` 해시로 동결한다. PASS: 미지 `N ≥ 40`(`G4` `N ≥ 60`) 보류 `≥ 95%`, `general` `N ≥ 30`의 `plastic`/`can` 오분류 `0`건(목표), test split 재조정 `0`회.
- REQ-VIS-003: 4.2절 `HOLD` 우선순위를 엄수하고 미인식 입력의 `general` 폴백 경로를 금지한다. PASS: 주입 시험 `100%` `HOLD`, 5프레임 중 `≥ 2`표 불일치 `100%` 보류, `general` 폴백 `0`건.
- REQ-VIS-004: depth 무효 비율 임계값(`TBD(측정 G2)`, 초기 `30–40%`) 초과 시 RANSAC 평면+RGB 차분+치수 prior+다시점 폴백을 수행한다. PASS: 파지점 `σ ≤ 15 mm`일 때만 `PICK` 허용, `σ > 15 mm` `100%` `HOLD`.
- REQ-VIS-005: 활성 `1280×720` depth `Min-Z`(`TBD(측정 G0)`) 및 안전 여유 미만 점으로 파지 좌표를 갱신하지 않는다. PASS: 컷오프 미만 주입 점 폐기 `100%`.
- REQ-VIS-006: 소형 시편(`≤ 80–100 mm`)이 `640×640` 입력 최소 크기(`TBD(측정 G2)`) 미달이면 원해상도 ROI 재추론 또는 `HOLD`한다. PASS: 파지 폭 `> 106 mm` 거부 `100%`, 소형 미달 입력 강제 파지 `0`건.
- REQ-VIS-007: `ObjectDetection`은 `bbox`·`mask`·`mask_area_px`·`depth_invalid_ratio`·`depth_valid_ratio`(`1 − depth_invalid_ratio`)·`confidence`·`margin`·`ood_score`·`reject_reason`을 포함하고 `stamp`·`calibration_id`는 배열 헤더에서 상속한다. PASS: 필수 필드 누락 `0`건.
- REQ-VIS-008: YOLO만 `640×640` letterbox(`120 px` 패딩)로 추론하고 bbox·마스크·파지점은 원해상도 `1280×800`으로 역변환한다. PASS: 역변환 최대 오차 `≤ 1 px`, `640` 축소 영상 PnP `0`건.
- REQ-VIS-009: `AprilTag` 검출은 `SPEC-200` 10프레임 MAD 중앙값 규칙을 따른다(일시 누락 `≥ 8/10` 허용·빈손 1회 재시도, 중복·미지·모순 즉시 `HOLD`). PASS: 3슬롯 `30`회 지도 `p95 ≤ 15 mm`·최대 `≤ 20 mm`, 오류 주입 `100%` `HOLD`.
- REQ-VRF-001: 매 라운드 `MAP_LOCKED`에서 빈손으로 동일 `VERIFY` 자세의 점유 기준 영상을 저장하고 예상 도착 `+1.0 s` 뒤 `0.5 s` 간격 2회 촬영한다. PASS: 누적 `0/1/2/3`개 각 `N ≥ 20`에서 기존 잔류물 오판 `0`건.
- REQ-VRF-002: 고정 슬롯·`t_capture` TF 정렬, 바닥·가장자리 가시 마스크, 카메라–바닥 거리 `≥ Min-Z + 50 mm`를 강제한다. PASS: 정렬 오차 `p95 ≤ 2 px`·`≤ 5 mm`, 가림/정렬 불일치 `100%` `UNKNOWN`.
- REQ-VRF-003: 판정 코드는 상호 배타 규칙으로 고정한다: 타 통 신규 잔류 확증 즉시 `WRONG_BIN`(`L4`), 목표 `2/2` 확증 `IN`, 그 외 타 통 미관측 `UNKNOWN`, 전 통 관측 후 신규 잔류 없음만 `MISS`. PASS: `G5` 판정–관찰 일치 `≥ 34/36`, 빈 통·`MISS` 대조군 `N ≥ 30` 오판 `IN` `0`건.
- REQ-VRF-004: 무광 라이너·노출/WB 고정·광도 정규화·벽/림 hotspot 제외·RGB/depth 높이 증거 일관성을 적용한다. PASS: 그림자·정반사 단독 대조군 오판 `IN` `0`건.
- REQ-VRF-005: 투명·정반사·소형 시편에서 증거 부족 시 `IN` 대신 `UNKNOWN`을 반환한다. PASS: 소형·투명·정반사 부정 대조군 `N ≥ 30` 오판 `IN` `0`건.
- REQ-VRF-006: `WRONG_BIN` 확증 즉시 `L4` 잠금하며, 타 통 미관측 상태에서는 `MISS`를 확정하지 않는다. PASS: `WRONG_BIN` 주입 `3/3` 검출, 타 통 미관측 `MISS` 확정 `0`건(반드시 `UNKNOWN`).

## 8. 검증 방법(TC ID, 게이트)

- `TC-VIS-001-01`–`TC-VIS-003-01` (데이터 누수·임계값 동결·`HOLD` 우선순위) — `G2`, `G4`
- `TC-VIS-004-01`–`TC-VIS-009-01` (depth 폴백·Min-Z·소형 시편·역변환·3슬롯) — `G0a`, `G2`
- `TC-VRF-001-01`–`TC-VRF-006-01` (직전 기준 누적 `0–3`·정렬·그림자/반사·`WRONG_BIN`) — `G2`, `G5`

## 9. 미결 사항

- `TBD(측정 G2)`: `confidence τ`, `margin`, OOD 점수 수식·임계값, 소형/투명/정반사 `depth_invalid_ratio`·RANSAC inlier/RMS·최소 입력 크기, 추론 지연.
- `TBD(측정 G2)`: `VERIFY` 관절 자세·반복 오차·ROI 가시율·물체 정착 시간·연결요소 면적/높이 임계값·신규 물체 검출 recall.
- `TBD(측정 G2)`: ONNX/TensorRT/OpenVINO 중 `legionpc` 최종 추론 백엔드 및 PyTorch 대비 parity(`≥ 99%` 목표).
