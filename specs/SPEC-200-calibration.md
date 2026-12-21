# SPEC-200 calibration

- 버전: v0.1
- 근거: `PLAN.md` 1.1, 2.1, 4.1–4.2절, `assets/markers/README.md`
- REQ 영역: `CAL`, `MRK`

## 변경 이력

| 버전 | 날짜 | 내용 |
|---|---|---|
| v0.1 | 2026-12-21 | 초안 작성(듀얼 스트림·`T_color_depth`·`depth_scale`, `640×640` letterbox, Hand-Eye, `T_marker_mouth`, OpenCV/`apriltag_ros` 동치, 스캔 FOV) |

## 1. 목적·범위

현장 D455F(`341522302478`)의 내부·상호 외부·Eye-in-Hand 보정과 `AprilTag 36h11` 마커 기준계·`T_marker_mouth`·3통 단일 프레임 스캔 자세 계약을 정의한다.

- 범위: color `1280×800@30` / depth `1280×720@30` 보정, `T_color_depth`·`depth_scale`, `T_ee_cam`(color optical frame 기준), `cal/<date>-handeye-341522302478/` 저장 구조, 구 보정 거부, `640×640` letterbox manifest, `AprilTag 36h11` 코너 정규화·`T_marker_mouth`·FOV·`BinMap` 잠금.
- 범위 밖: YOLO 4클래스 분류·depth 폴백·`VERIFY`(`SPEC-300`), 탄도·릴리즈(`SPEC-400`).

## 2. 입력·출력(interface 버전)

- 기준 인터페이스: `SPEC-010` schema `v0.1`.
- 보정 산출물 디렉터리: `cal/<date>-handeye-341522302478/` (해시 대상 기본 **9개 파일 + `SHA256SUMS` 1개, 총 10개**)
  - `meta.yaml` (`calibration_id`, `camera_serial`, `firmware`, 활성 해상도, 프레임명, 생성 시각, 도구 버전, `mount_variant`, 측정 불확도)
  - `intrinsics_color_1280x800.yaml`
  - `intrinsics_depth_1280x720.yaml`
  - `T_color_depth.yaml` (`depth_scale` 포함)
  - `T_ee_cam.yaml` (`parent=ee, child=cam_color_optical`, 점 변환 `cam_color_optical → ee`)
  - `T_marker_mouth_id0.yaml`, `T_marker_mouth_id1.yaml`, `T_marker_mouth_id2.yaml` (15° 웨지 시 `*_wedge15.yaml` 별도)
  - `validation.md` (원자료 경로, 재투영·leave-out·접촉·원거리 검증, `p95`/최대 분리 표기)
  - `SHA256SUMS`
- 출력 토픽: `/bins` (`BinMap`).

## 3. 파라미터(단위·기본값·근거)

| 파라미터 | 기본값/단위 | 근거 |
|---|---|---|
| 활성 color / depth | `1280×800@30` (16:10) / `1280×720@30` (16:9) | `2026-12-14` 실측 |
| 활성 depth `Min-Z` | `TBD(측정 G0)` (약 `0.52 m`; 미사용 `848×480` 약 `0.40 m` 분리) | `PLAN.md` 1.1절 |
| `640×640` letterbox | color: `640×400` + 상하 `120 px` / raw depth: `640×360` + 상하 `140 px` (aligned `1280×800`은 `120 px`) | `PLAN.md` 4.1절 |
| Hand-Eye 수집 자세 | 비평행 회전 `15–30`자세, 거리 `0.55–1.0 m`, yaw/pitch/roll `±20–30°` | `PLAN.md` 4.1절 |
| `tag_size` (명목) | `0.160 m` (8×8 검은 사각형, 셀 `0.020 m`; 카드 `0.200 × 0.200 m`, 여백 `0.020 m`) | `assets/markers/README.md` |
| 평면 부착 `t_marker_mouth` | `(0, +0.120, −0.125) m`, 회전 열 `(+X, −Z, +Y)` | `PLAN.md` 4.2절(얇은 플라스틱 통) |
| 스캔 카메라 반경 상한(추정) | `r_cam ≤ 0.318 m`(Gold) / `≤ 0.271 m`(Silver) (`fx=646`, `cx=640`, 여백 `≥ 20 px`; 보장값 아님, 실측 재검증) | `PLAN.md` 2.1절 |
| `BinMap` 윈도우 / 슬롯 편차 | `10`장 중 완전 3-ID `≥ 8`장 / 슬롯 편차 `≤ 0.020 m` | `PLAN.md` 4.2절 |

## 4. 동작(상태·알고리즘)

1. **듀얼 스트림 보정:** color ChArUco `30–50`장으로 `intrinsics_color_1280x800.yaml`을 추정하고, depth intrinsics·`T_color_depth.yaml`·`depth_scale`을 분리 저장한다. raw `1280×720` 투영 방식 또는 aligned `1280×800` 방식을 `meta.yaml`에 단일 고정한다.
2. **Eye-in-Hand(`AX=XB`):** `G0b` 승인 교시 좌표 무방출 모드에서 비평행 자세를 수집한 뒤 `PARK`/`TSAI`/`HORAUD`/`ANDREFF`/`DANIILIDIS` 해를 비교하고 비선형 LM 정제를 수행해 `T_ee_cam.yaml`(`parent=ee, child=cam_color_optical`, 점 변환 `cam_color_optical → ee`)을 산출한다.
3. **보정 로더 강제:** `meta.yaml`·`T_ee_cam.yaml`·실기 장치 시리얼이 `341522302478`과 일치하고 `SHA256SUMS`가 100% 통과해야 로드한다. 구 시리얼 `313522301601`, 구 보정 ID `cal-2026-11-07-handeye-01`, 해시 불일치, 누락 파일은 즉시 거부하며 기본/factory intrinsics 폴백을 금지한다.
4. **코너 정규화 및 `T_marker_mouth`:** `marker_<id>` = `(우, 상 ^TOP, 통 밖)`, `bin_<id>_mouth` = `(우, 통 안, 상)`으로 고정한다. OpenCV `DICT_APRILTAG_36h11` 코너는 `[2, 3, 0, 1]`로 재배열(또는 `Rz(π)` 1회 적용)해 canonical `[TL, TR, BR, BL]` 순서로 통일한 뒤 원해상도 `1280×800`에서만 PnP를 수행한다.
5. **마커 실측 반영:** ID별 인쇄물 검은 변 양축 길이(`tag_size`)를 측정해 보정 패키지와 해시에 포함한다. `15°` 웨지 사용 시 별도 파일(`*_wedge15.yaml`)과 `mount_variant`를 사용한다.
6. **빈손 `SCAN_BINS` → `MAP_LOCKED`:** 관절 정지 `200 ms` 유지 + 2–3프레임 폐기 후 10프레임 윈도우에서 완전한 3-ID 대응이 `≥ 8`장(부족 시 빈손 1회 재시도)일 때 MAD 이상치 제거 중앙값으로 `BinMap`을 만든다. 중복·미지·모순 ID는 즉시 `HOLD`다.

## 5. 시간 제약(주기·제한시간)

- `SCAN_BINS` 전체 단계 예산: `≤ 8 s`(초기값, `PLAN.md` 6.4절).
- `BinMap` 유효 수명(TTL): 최초 유효 촬영 시각부터 스윙 허가까지 `≤ 30 s`.
- 10프레임 버스트 획득 시간: `30 fps` 기준 약 `0.33 s`(정지 대기·처리 시간 제외, `TBD(측정 G2)`).

## 6. 실패 모드와 응답(중단 등급)

- 구 보정·시리얼 불일치·해시 변조·필수 파일 누락 → 기동 거부, `FAULT`(`L4`).
- color/depth 스트림 해상도 불일치·패딩 혼용 → 처리 중단, `FAULT`(`L4`).
- 중복 ID·미지 ID·슬롯 간 ID 모순·편차 `> 20 mm` → 즉시 `HOLD`(`L2`), 재시도 없이 지도 폐기.
- 일시 누락(`10`장 중 완전 3-ID `< 8`장) → 빈손 1회 재시도, 재실패 시 `HOLD`(`L2`).
- 보정 파일 변경 감지 → 기존 해시 로드 거부(`L4`), 새 `calibration_id` 발급 전 구동 금지.

## 7. 성공 판정(측정 가능)

- REQ-CAL-001: color `1280×800@30`과 depth `1280×720@30` native intrinsics를 분리 고정한다. PASS: 두 `CameraInfo` 해상도 정확 일치, color ChArUco `30–50`장 RMS 재투영 `< 0.5 px`, 프로파일 불일치 기동 거부 `100%`.
- REQ-CAL-002: `T_color_depth.yaml`, `depth_scale`, 활성 운용 모드(raw vs aligned) 및 `1280×720` Min-Z를 기록·고정한다. PASS: `0.55–1.0 m` 표적 depth→color 재투영 `p95 ≤ 2 px`, depth scale 오차 `≤ 1%`(`TBD(측정 G0)`), Min-Z 미만 점 폐기 `100%`.
- REQ-CAL-003: 비평행 `15–30`자세 `AX=XB`+LM으로 `T_ee_cam`을 산출하고 미사용 점으로 접촉·원거리 검증한다. PASS: 작업대 2높이 `20`점 접촉 위치 `p95 ≤ 5 mm`·최대 `≤ 8 mm`, 독립 자세 회전 `p95 ≤ 0.3°`·최대 `≤ 0.5°`, 3슬롯 `30`회 지도 `p95 ≤ 15 mm`·최대 `≤ 20 mm`.
- REQ-CAL-004: `cal/<date>-handeye-341522302478/`에 해시 대상 기본 9개 파일(메타·내부 2·외부 2·입구 3·검증서)과 `SHA256SUMS` 1개(총 10개)를 모두 갖춘다. PASS: 필수 파일 `100%` 존재, `SHA256SUMS` `100%` 일치, `validation.md` 내 `p95`/최대 분리 표기.
- REQ-CAL-005: 로더는 시리얼 `341522302478`을 교차 검증하고 구 시리얼(`313522301601`)·구 ID(`cal-2026-11-07-handeye-01`)·변조를 거부한다. PASS: 정상 `1/1` 허용, 오류 fixture `100%` 거부, factory intrinsics 폴백 `0`건.
- REQ-CAL-006: `640×640` letterbox manifest를 고정하고 역변환(`x_orig = 2x`, `y_orig = 2(y − pad_top)`)을 테스트한다. PASS: 네 모서리·중앙 왕복 오차 `≤ 1 px`, color(`120 px`)/raw depth(`140 px`) 패딩 혼용 `0`건.
- REQ-CAL-007: `T_ee_cam` 부모·자식 프레임, 광학축 vs REP-103 구분, `T_base_ee(t_capture)` 결합 규칙을 강제한다. PASS: 표적 재투영 `p95 ≤ 2 px`(`TBD(측정 G2)`), 광학축 단위 시험 `100%` 통과.
- REQ-CAL-008: 보정·임계값은 불변 버전으로 동결하고 변경 시 새 ID·해시·`records/param_changes.csv`를 남긴다. PASS: 변조 파일 기존 해시 로드 `100%` 거부, 변경 기록 누락 `0`건.
- REQ-MRK-001: `AprilTag 36h11`(ID `0/1/2`, 명목 `tag_size = 0.160 m`, 카드 `0.200 × 0.200 m`, 여백 `0.020 m`) 실측 양축 길이와 인쇄 버전을 해시에 포함한다. PASS: 실측 검은 변 `160.0 ± 1 mm`(편차 시 ID별 실측값 반영), 스케일 바 `100.0 ± 1 mm`, quiet zone 침범 `0`건.
- REQ-MRK-002: OpenCV와 `apriltag_ros`의 코너를 canonical `[TL, TR, BR, BL]`로 통일해 동치 검증한다. PASS: 동일 마커 ID 일치 `100%`, 코너 대응 오차 `≤ 1 px`, 이동 차 `≤ 3 mm`, 회전 차 `≤ 0.5°`, 부호 반전·거울상 `0`건.
- REQ-MRK-003: `T_marker_mouth`는 `mouth → marker` 변환으로 정의하고 평면 밀착 초기값 `t = (0, +0.120, −0.125) m`, 회전 열 `(+X, −Z, +Y)`를 실측 검증한다. PASS: 림 네 모서리 변환 잔차 `≤ 2 mm`, `Y > 0`·`Z < 0` 부호 검증 통과, 15° 웨지 별도 파일 분리.
- REQ-MRK-004: 마커 검출·PnP는 원해상도 `1280×800`에서 수행하고 윈도우 조건(`≥ 8/10`)과 별도 검증 프레임 검출률(`≥ 98%`)을 분리 집계한다. PASS: PnP 위치 `p95 ≤ 10 mm`·회전 `p95 ≤ 0.5°`, 최외곽 검은 변 `≥ 70 px`, `640` 축소 영상 PnP 경로 `0`건.
- REQ-MRK-005: Gold(`R=1.10 m ±25°`)·Silver(`R=1.00 m ±25°`) 스캔 카메라 자세를 설정 파일에 고정한다(`r_cam` 추정 Gold `≤ 0.318 m`, Silver `≤ 0.271 m`는 보장값이 아닌 초기 참고). PASS: `1280×800` 내 3카드 네 모서리 모두 여백 `≥ 20 px`, 최외곽 검은 변 `≥ 70 px`, 실기 `30/30` 검출.
- REQ-MRK-006: 일시 누락은 완전 3-ID 대응 `≥ 8/10`장 허용(미달 시 빈손 1회 재시도 후 재실패만 `HOLD`), 중복·미지·모순 ID 및 승인 슬롯 편차 `> 20 mm`는 즉시 `HOLD`다. PASS: 오류 주입 일치 `100%`, 6순열 지도 일치 `30/30`.
- REQ-MRK-007: 통 교환 후 빈손 재스캔으로 새 ID–슬롯 매핑을 확정하고 구 지도·옛 통 투척을 차단한다. PASS: 교환 6순열×5회 `30/30`, 옛 통 투척 `0`건.

## 8. 검증 방법(TC ID, 게이트)

- `TC-CAL-001-01`, `TC-CAL-002-01` (프로파일·`T_color_depth`·Min-Z) — `G0a`, `G2`
- `TC-CAL-003-01` (`AX=XB`·20점 접촉·3슬롯 30회) — `G2`
- `TC-CAL-004-01`, `TC-CAL-005-01`, `TC-CAL-008-01` (파일 9종·구 보정 거부·불변 버전) — `G0a`, `G2`
- `TC-CAL-006-01`, `TC-CAL-007-01` (letterbox 역변환·프레임 축) — `G0a`, `G2`
- `TC-MRK-001-01`–`TC-MRK-007-01` (인쇄 QA·코너 동치·`T_marker_mouth`·FOV·6순열 잠금) — `G0a`, `G2`, `G3`

## 9. 미결 사항

- `TBD(측정 G0)`: D455F `341522302478`의 실제 `1280×720` Min-Z, `depth_scale`, `T_color_depth`, raw vs aligned 운용 선택.
- `TBD(측정 G2)`: 실제 보정된 `fx/fy/cx/cy`, ChArUco RMS, OpenCV vs `apriltag_ros` 실측 편차, ID별 인쇄 `tag_size`, 15° 웨지 필요 여부, Gold/Silver 스캔 자세 및 quiet zone `20 mm`(1셀)의 실제 배경 대비 검출률.
