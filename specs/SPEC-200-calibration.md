# SPEC-200 calibration

- 버전: v0.2
- 근거: `PLAN.md` 1.1, 4.1–4.2절, `assets/markers/README.md`
- REQ 영역: `CAL`, `MRK`

## 변경 이력

| 버전 | 날짜 | 내용 |
|---|---|---|
| v0.2 | 2026-12-21 | 임의 연속 통 위치 다중 시점(`1–3`자세) 스캔 반영. 구 `REQ-CAL-003`·`REQ-MRK-005`–`007` 폐기 후 `REQ-CAL-009`·`REQ-MRK-008`–`010` 신설 |
| v0.1 | 2026-12-21 | 초안 작성(듀얼 스트림·`T_color_depth`·`depth_scale`, `640×640` letterbox, Hand-Eye, `T_marker_mouth`, OpenCV 동치) |

## 1. 목적·범위

현장 D455F(`341522302478`)의 내부·상호 외부·Eye-in-Hand 보정, `AprilTag 36h11` 마커 기준계·`T_marker_mouth`, 임의 연속 위치 대응 다중 시점(`1–3`자세) 빈손 `SCAN_BINS` 융합 계약을 정의한다.

- 범위: color `1280×800@30` / depth `1280×720@30` 보정, `T_color_depth`·`depth_scale`, `T_ee_cam`, `cal/<date>-handeye-341522302478/`, 구 보정 거부, `640×640` letterbox manifest, `AprilTag 36h11` 코너 정규화, ID별 다중 시점 융합·조기 종료·지도 무효화.
- 범위 밖: YOLO 4클래스 분류·depth 폴백·동적 `VERIFY`(`SPEC-300`), 탄도·릴리즈(`SPEC-400`), MJX·RL(`SPEC-410`).

## 2. 입력·출력(interface 버전)

- 기준 인터페이스: `SPEC-010` schema `v0.2`.
- 보정 산출물 디렉터리: `cal/<date>-handeye-341522302478/` (해시 대상 기본 **9개 파일 + `SHA256SUMS` 1개, 총 10개**)
  - `meta.yaml` (`calibration_id`, `camera_serial`, `firmware`, 활성 해상도, 프레임명, 생성 시각, 도구 버전, `mount_variant`, 측정 불확도)
  - `intrinsics_color_1280x800.yaml`
  - `intrinsics_depth_1280x720.yaml`
  - `T_color_depth.yaml` (`depth_scale` 포함)
  - `T_ee_cam.yaml` (`parent=ee, child=cam_color_optical`, 점 변환 `cam_color_optical → ee`)
  - `T_marker_mouth_id0.yaml`, `T_marker_mouth_id1.yaml`, `T_marker_mouth_id2.yaml` (15° 웨지 시 `*_wedge15.yaml` 별도)
  - `validation.md` (원자료 경로, 재투영·접촉·연속 정적 표적 검증, `p95`/최대 분리 표기)
  - `SHA256SUMS`
- 출력 토픽: `/bins` (`BinMap`).

## 3. 파라미터(단위·기본값·근거)

| 파라미터 | 기본값/단위 | 근거 |
|---|---|---|
| 활성 color / depth | `1280×800@30` (16:10) / `1280×720@30` (16:9) | `2026-12-14` 실측 |
| 활성 depth `Min-Z` | `TBD(실측 Phase 1)` (데이터시트 `0.520 m`) | D400 데이터시트 |
| `640×640` letterbox | color: `640×400` + 상하 `120 px` / raw depth: `640×360` + 상하 `140 px` (aligned `1280×800`은 `120 px`) | `PLAN.md` 4.1절 |
| Hand-Eye 수집 자세 | 비평행 회전 `15–30`자세, 거리 `0.55–1.0 m`, yaw/pitch/roll `±20–30°` | `PLAN.md` 4.1절 |
| `tag_size` (명목) | `0.160 m` (8×8 검은 사각형, 셀 `0.020 m`; 카드 `0.200 × 0.200 m`, 여백 `0.020 m`) | `assets/markers/README.md` |
| 평면 부착 `t_marker_mouth` | `(0, +0.120, −0.125) m`, 회전 열 `(+X, −Z, +Y)` | `PLAN.md` 4.2절 |
| 스캔 시점 / 윈도우 | `1–3`자세 / ID별 어느 한 유효 시점 `≥ 8/10`장 | `PLAN.md` 4.2절 |
| 마커 초기 화질 기준 | 모서리 여백 `≥ 20 px`, 최외곽 검은 변 `≥ 70 px` | `PLAN.md` 4.2절 |

## 4. 동작(상태·알고리즘)

1. **듀얼 스트림 보정:** color ChArUco `30–50`장으로 `intrinsics_color_1280x800.yaml`을 추정하고 depth intrinsics·`T_color_depth.yaml`·`depth_scale`을 분리 저장한다. raw `1280×720` 투영 또는 aligned `1280×800` 운용 방식을 `meta.yaml`에 단일 고정한다.
2. **Eye-in-Hand(`AX=XB`):** 비평행 회전 자세 수집 후 `PARK`/`TSAI`/`HORAUD`/`ANDREFF`/`DANIILIDIS` 해 비교 및 비선형 LM 정제로 `T_ee_cam.yaml`(`parent=ee, child=cam_color_optical`)을 산출하고 미사용 자세·연속 다지점 정적 표적에서 검증한다.
3. **보정 로더 강제:** `meta.yaml`·`T_ee_cam.yaml`·장치 시리얼이 `341522302478`과 일치하고 `SHA256SUMS`가 100% 통과해야 로드한다. 구 시리얼 `313522301601`, 구 ID `cal-2026-11-07-handeye-01`, 해시 불일치, 누락 파일은 즉시 거부하며 factory intrinsics 폴백을 금지한다.
4. **코너 정규화 및 `T_marker_mouth`:** `marker_<id>` = `(우, 상 ^TOP, 통 밖)`, `bin_<id>_mouth` = `(우, 통 안, 상)`으로 고정한다. OpenCV `DICT_APRILTAG_36h11` 코너는 `[2, 3, 0, 1]`로 재배열(또는 `Rz(π)` 1회 적용)해 canonical `[TL, TR, BR, BL]`로 통일한 뒤 원해상도 `1280×800`에서만 PnP를 수행한다.
5. **다중 시점 빈손 `SCAN_BINS`(`1–3`자세):**
   - 첫 자세: 연속 작업공간 전체를 넓게 조망하는 광역 사선 시점.
   - 두 번째 자세: 미관측 영역과 가림 면을 줄이는 좌우·높이 변경 시점.
   - 세 번째 자세: 누락 영역·불확실도가 큰 ID의 시차를 키우는 시점.
   - 정지 `200 ms` + 초기 2–3장 폐기 후 `10`장 획득. **세 ID가 한 프레임에 동시 등장할 필요가 없으며**, 각 ID가 어느 한 유효 시점에서 `≥ 8/10`장 검출되면 MAD 이상치 제거 + 부호 정렬 쿼터니언/SO(3) 평균으로 융합한다.
   - 중복 관측은 위치·방향 신뢰구간이 합치할 때만 융합하고, 상충 기하·중복 ID·미등록 ID·시점 간 통 이동은 즉시 `MAP_CONFLICT`로 처리한다.
   - 유효 집합 `{0, 1, 2}` 완료 시 조기 종료하고, 3시점 후 누락 시 빈손 `1`회 재탐색 후 `MAP_INCOMPLETE`/`HOLD`로 종결한다. 부분 지도를 확정하거나 이전 지도로 채우지 않는다.
6. **지도 메타데이터:** 각 `BinPose`에 `first_capture`, `last_capture`, `view_ids`, `covariance[36]`을 기록하고, 만료 계산은 `first_capture` 기준(`BinMap`)으로 수행한다.

## 5. 시간 제약(주기·제한시간)

- `10`프레임 버스트 획득 시간: `30 fps` 기준 약 `0.33 s`(시점 이동·정지 대기·처리 시간 제외).
- 다중 시점(`1–3`자세) `SCAN_BINS` 예산 및 `BinMap` TTL: `TBD(실측 Phase 1)`.

## 6. 실패·결과 코드와 응답

- 구 보정·시리얼 불일치·해시 변조·필수 파일 누락 → 기동 거부(`ERROR`).
- color/depth 해상도 불일치·패딩 혼용 → 처리 중단(`ERROR`).
- 중복 ID·미등록 ID·상충 기하·시점 간 이동 → `MAP_CONFLICT`(`HOLD`), 구 지도 전체 폐기.
- `3`시점+재탐색 후에도 `{0, 1, 2}` 미완성 → `MAP_INCOMPLETE`(`HOLD`), 부분 지도 확정 금지.

## 7. 성공 판정(측정 가능)

- REQ-CAL-001: color `1280×800@30`과 depth `1280×720@30` native intrinsics를 분리 고정한다. PASS: 두 `CameraInfo` 해상도 정확 일치, color ChArUco `30–50`장 RMS 재투영 `< 0.5 px`, 프로파일 불일치 기동 거부 `100%`.
- REQ-CAL-002: `T_color_depth.yaml`, `depth_scale`, 운용 모드(raw vs aligned) 및 `1280×720` `Min-Z`를 기록·고정한다. PASS: `0.55–1.0 m` 표적 depth→color 재투영 `p95 ≤ 2 px`, depth scale 오차 `≤ 1%`(`TBD(실측 Phase 1)`), `Min-Z` 미만 점 폐기 `100%`.
- REQ-CAL-004: `cal/<date>-handeye-341522302478/`에 해시 대상 기본 9개 파일과 `SHA256SUMS` 1개(총 10개)를 모두 갖춘다. PASS: 필수 파일 `100%` 존재, `SHA256SUMS` `100%` 일치, `validation.md` 내 `p95`/최대 분리 표기.
- REQ-CAL-005: 로더는 시리얼 `341522302478`을 교차 검증하고 구 시리얼(`313522301601`)·구 ID(`cal-2026-11-07-handeye-01`)·변조를 거부한다. PASS: 정상 `1/1` 허용, 오류 fixture `100%` 거부, factory intrinsics 폴백 `0`건.
- REQ-CAL-006: `640×640` letterbox manifest를 고정하고 역변환(`x_orig = 2x`, `y_orig = 2(y − pad_top)`)을 테스트한다. PASS: 네 모서리·중앙 왕복 오차 `≤ 1 px`, color(`120 px`)/raw depth(`140 px`) 패딩 혼용 `0`건.
- REQ-CAL-007: `T_ee_cam` 부모·자식 프레임, 광학축 vs REP-103 구분, `T_base_ee(t_capture)` 결합 규칙을 강제한다. PASS: 표적 재투영 `p95 ≤ 2 px`(`TBD(실측 Phase 1)`), 광학축 단위 시험 `100%` 통과.
- REQ-CAL-008: 보정·임계값은 불변 버전으로 동결하고 변경 시 새 ID·해시·`records/param_changes.csv`를 남긴다. PASS: 변조 파일 기존 해시 로드 `100%` 거부, 변경 기록 누락 `0`건.
- REQ-CAL-009: Hand-Eye 미사용 자세 및 연속 작업공간 내 다지점 정적 표적에서 위치·회전 오차를 검증하고 현장 진값 미보유 구간은 반복 정밀도와 절대 정확도를 분리 기록한다. PASS: 작업대 2높이 `20`점 접촉 위치 `p95 ≤ 5 mm`·최대 `≤ 8 mm`, 회전 `p95 ≤ 0.3°`·최대 `≤ 0.5°`, 연속 다지점 정적 지도 초기 목표 `p95 ≤ 15 mm`·최대 `≤ 20 mm`.
- REQ-MRK-001: `AprilTag 36h11`(ID `0/1/2`, 명목 `tag_size = 0.160 m`, 카드 `0.200 × 0.200 m`, 여백 `0.020 m`) 실측 양축 길이와 인쇄 버전을 해시에 포함한다. PASS: 실측 검은 변 `160.0 ± 1 mm`(편차 시 ID별 실측값 반영), 스케일 바 `100.0 ± 1 mm`, quiet zone 침범 `0`건.
- REQ-MRK-002: OpenCV와 `apriltag_ros` 코너를 canonical `[TL, TR, BR, BL]`로 통일해 동치 검증한다. PASS: 동일 마커 ID 일치 `100%`, 코너 오차 `≤ 1 px`, 이동 차 `≤ 3 mm`, 회전 차 `≤ 0.5°`, 부호 반전 `0`건.
- REQ-MRK-003: `T_marker_mouth`는 `mouth → marker` 변환으로 정의하고 평면 밀착 초기값 `t = (0, +0.120, −0.125) m`, 회전 열 `(+X, −Z, +Y)`를 실측 검증한다. PASS: 림 네 모서리 변환 잔차 `≤ 2 mm`, `Y > 0`·`Z < 0` 부호 검증 통과, 15° 웨지 별도 파일 분리.
- REQ-MRK-004: 마커 검출·PnP는 원해상도 `1280×800`에서 수행하고 ID별 PnP 통계를 분리 기록한다. PASS: PnP 위치 `p95 ≤ 10 mm`·회전 `p95 ≤ 0.5°`, 최외곽 검은 변 `≥ 70 px`, `640` 축소 영상 PnP 경로 `0`건.
- REQ-MRK-008: 연속 작업공간 배치 `B`에 대해 빈손 `1–3`시점의 가시 범위 `W_scan(B)`를 검증하고 여백 `≥ 20 px`·검은 변 `≥ 70 px` 조건을 반영한다. PASS: 배치 시뮬레이션·실기 표본에서 시점 선택·조기 종료 동작 일치 `100%`.
- REQ-MRK-009: 각 ID가 어느 한 유효 시점에서 `≥ 8/10`장 검출되면 MAD+SO(3) 평균으로 융합하고 세 ID 합집합 `{0, 1, 2}` 확보 시 조기 종료한다. PASS: 서로 다른 3시점에 1개 ID씩만 보이는 정상 사례 통과 `100%`, 끝내 누락 시 `MAP_INCOMPLETE` `100%`.
- REQ-MRK-010: 교환·이동·모순(`MAP_CONFLICT`)·만료(`first_capture` 기준) 발생 시 구 지도를 즉시 폐기하고 재사용을 차단한다. PASS: 오류 주입 시 구 지도 재사용 `0`건, 연속 이동·교환 재스캔 후 ID 오매핑 `0`건.

## 8. 검증 방법 및 데이터 분할

- `TC-CAL-001-01`, `TC-CAL-002-01` (프로파일·`T_color_depth`·`Min-Z`) — Phase 1 `[OFF]`
- `TC-CAL-004-01`, `TC-CAL-005-01`, `TC-CAL-008-01` (파일 9종·구 보정 거부·불변 버전) — Phase 0 `[ON]`, Phase 1 `[OFF]`
- `TC-CAL-006-01`, `TC-CAL-007-01` (letterbox 역변환·프레임 축) — Phase 0 `[ON]`, Phase 1 `[OFF]`
- `TC-CAL-009-01` (Hand-Eye 2높이 20점 접촉·연속 다지점 정적 표적) — Phase 1 `[OFF]`
- `TC-MRK-001-01`–`TC-MRK-004-01` (인쇄 QA·코너 동치·`T_marker_mouth`·원해상도 PnP) — Phase 1 `[OFF]`
- `TC-MRK-008-01`–`TC-MRK-010-01` (`1–3`시점 커버리지·ID별 `8/10` 합집합·구 지도 무효화) — Phase 1 `[ON]`/`[OFF]`, Phase 4 `[OFF]`

## 9. 미결 사항

- `TBD(실측 Phase 1)`: D455F `341522302478` 활성 `1280×720` `Min-Z`, `depth_scale`, `T_color_depth`, raw vs aligned 선택.
- `TBD(실측 Phase 1)`: 실제 보정된 `fx/fy/cx/cy`, ChArUco RMS, ID별 인쇄 `tag_size`, 15° 웨지 필요 여부, `1–3`자세 광역/보조 스캔 관절 자세와 실제 `W_scan(B)` 경계.
