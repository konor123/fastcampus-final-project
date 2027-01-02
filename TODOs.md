# TODOs — AI 기반 쓰레기 분리배출 투척 로봇 실행 체크리스트

기준 문서: `PLAN.md`, `specs/SPEC-000`–`SPEC-500`, `docs/BALLISTICS_AND_CONTROL_FORMULATION.md`, `assets/markers/README.md`, `tools/yolo/README.md`.
표기: **`[ON]`** 오프라인·개발 PC 병렬 작업, **`[OFF]`** 현장 실기 작업.

## 의존성 DAG

```text
Phase 0 (계약 v0.2 · mock · 직결망)
   ├──▶ Phase 1 (D455F 보정 · Hand-Eye · 다중 시점 SCAN_BINS · 동적 VERIFY IK) ──┐
   ├──▶ Phase 2 (연속 ODE · 스플라인/DRL · MuJoCo MJX · CEM→PPO 정책) ─────────┼──▶ Phase 3.5 (비전·그리퍼 능동 촉진 물성 인지) ──▶ Phase 4 (배포 동치 · 10–30회 적응 · 연속 E2E)
   └──▶ Phase 3 (YOLO 4클래스 · depth 폴백 · 동적 VERIFY 판정) ───────────────┘
```

하드 블로커:
1. **Phase 1(`SPEC-200`) 신규 Hand-Eye 접촉 검증 완료 전:** 비전 좌표 기반 로봇 구동 금지.
2. **대표 시편 3종 동결 전:** 최종 4클래스 YOLO 라벨링·본 학습 금지.
3. **시뮬레이션 미사용 연속 영역 검증 및 배포 동치 통과 전:** 잔차 정책 실기 탑재 금지.

---

## Phase 0 — 계약 `v0.2` · Mock · 직결망

- [ ] `[ON]` `sort_interfaces` schema `v0.2`(`BinPose`, `BinMap`, `PolicyInput`, `ThrowPlan`, `VerifyPlan`, `ThrowResult`, `Heartbeat`, `StepRecord`) 및 스냅숏 생성 — 산출물: `src/sort_interfaces/` / PASS: 필수 키 누락 `0`건, QoS·원 키 반향·직렬화 왕복 `≤ 1e-6`, 스냅숏 일치 (`SPEC-010`, `REQ-IF-002`, `REQ-IF-005`, `REQ-IF-006`, `REQ-IF-007`, `REQ-IF-008`, `REQ-IF-009`)
- [ ] `[ON]` `sort_mocks` 결정적 seed·연속 배치·시점별 부분 지도·오류 주입 및 `trials.jsonl`/`sim_trials.jsonl` 분리 로거·지표 계산기 구현 — 산출물: `src/sort_mocks/`, 기록 검증기 / PASS: 동일 seed 재현 `100%`, 기대 코드 일치 `100%`, 실기/시뮬 필드 분리 `100%`, `⌈pN⌉`·결측 구간·`split`/`layout_group` 중복 차단 통과 (`SPEC-500`, `REQ-MCK-003`, `REQ-MCK-004`, `REQ-MCK-005`, `REQ-REC-003`, `REQ-REC-004`, `REQ-REC-005`, `REQ-REC-006`, `REQ-REC-007`)
- [ ] `[ON]` `sort_task` 상태 머신(`IDLE`–`PARK`/`HOLD`/`ERROR`)·권한 단일화 정적 검사·SI 변환 어댑터 구현 — 산출물: `src/sort_task/`, `motion_adapter` / PASS: 타 패키지 `/dsr01/motion/*` 호출 `0`건, `mock`/`virtual`/`sim` 실기 호출 `0`건, 변환 오차 `≤ 1e-6 m/rad`, 부분 지도 계획 차단 `100%`, `UNKNOWN` 재투척 `0`건 (`SPEC-000`, `SPEC-100-task.md`, `REQ-SYS-002`, `REQ-SYS-003`, `REQ-SYS-006`, `REQ-SYS-007`, `REQ-ORC-005`, `REQ-ORC-006`, `REQ-ORC-007`)
- [ ] `[OFF]` NetworkManager 영구 수동 IPv4(`enp129s0`, `110.120.1.4/24`, GW·DNS·기본경로 없음) 및 알람 `1216`/`3206` 기록 확인 — 산출물: `records/bench/network-alarm.md` / PASS: `5 min` 무동작 IP 삭제 `0`건, 알람 발생 시 전체 이력 보존·즉시 중단 `100%` (`SPEC-100-task.md`, `REQ-ORC-008`)

---

## Phase 1 — D455F 보정 · Hand-Eye · 다중 시점 `SCAN_BINS`

- [x] `[OFF]` `tools/handeye/`(`collect.py`·`calibrate.py`)로 D455F `341522302478` color `1280×800` 내부(`camera.json`) 및 `19`자세 `PARK` Eye-in-Hand(`T_ee_cam.json`, 재투영 `0.36 px`, 보드 흩어짐 `0.72 mm`/`0.19°`, `poses.json`, `calibrate_log.txt`, `SHA256SUMS`) 산출 완료 — 산출물: `cal/2026-12-21-handeye-341522302478/` (`SPEC-200`)
- [ ] `[ON]` JSON 보정 스키마(`camera.json`/`T_ee_cam.json` 등)·구 보정 거부(`313522301601`, `cal-2026-11-07-handeye-01`)·`SHA256SUMS` 로더 및 `640×640` letterbox 역변환(color `120 px`, raw depth `140 px`) 단위 시험 — 산출물: `hand_eye` 로더, 전처리 manifest / PASS: 오류 fixture `100%` 거부, 왕복 `≤ 1 px` (`SPEC-000`, `SPEC-200`, `REQ-SYS-004`, `REQ-CAL-004`, `REQ-CAL-005`, `REQ-CAL-006`, `REQ-CAL-008`)
- [ ] `[OFF]` D455F `341522302478` depth `1280×720@30` 내부(`depth_camera.json`), `T_color_depth.json`, `depth_scale`, 활성 `Min-Z`, raw vs aligned 고정 — 산출물: `cal/2026-12-21-handeye-341522302478/` depth·외부 JSON / PASS: 해상도 정확 일치, 정합 `p95 ≤ 2 px`, scale 오차 `≤ 1%` (`SPEC-200`, `REQ-CAL-001`, `REQ-CAL-002`, `REQ-CAL-007`)
- [ ] `[OFF]` `T_ee_cam.json` 기반 작업대 2높이 독립 `20`점 TCP 접촉 및 연속 다지점 정적 표적 검증(기준 초과 시 ChArUco 재보정) — 산출물: `validation.md`, `SHA256SUMS` 갱신 / PASS: 접촉 `p95 ≤ 5 mm`·최대 `≤ 8 mm`·회전 `p95 ≤ 0.3°`, 정적 지도 `p95 ≤ 15 mm`·최대 `≤ 20 mm` (`SPEC-200`, `REQ-CAL-009`)
- [ ] `[OFF]` AprilTag `36h11` 3종 인쇄·양축 실측 QA, OpenCV(`[2,3,0,1]`) vs `apriltag_ros` 동치 시험 및 ID별 `T_marker_mouth_id{0,1,2}.json` 실측·해시 반영 — 산출물: `records/calib/marker-print-qa.md`, `T_marker_mouth_id{0,1,2}.json` / PASS: `160.0 ± 1 mm`, 코너 `≤ 1 px`, 이동 `≤ 3 mm`·회전 `≤ 0.5°`, 림 잔차 `≤ 2 mm` (`SPEC-200`, `REQ-MRK-001`, `REQ-MRK-002`, `REQ-MRK-003`, `REQ-MRK-004`)
- [ ] `[ON]`/`[OFF]` 임의 연속 위치 다중 시점(`1–3`자세) `SCAN_BINS` 융합(ID별 어느 한 시점 `≥ 8/10`장)·조기 종료·누락 재탐색·`MAP_CONFLICT` 무효화 검증 및 `W_scan(B)` 측정 — 산출물: `bin_mapper`, `records/calib/scan-coverage.md` / PASS: 3시점 분리 검출 통과 `100%`, 구 지도 재사용 `0`건 (`SPEC-200`, `REQ-MRK-008`, `REQ-MRK-009`, `REQ-MRK-010`)

---

## Phase 2 — 연속 ODE · 스플라인/DRL · MuJoCo(MJX) · 잔차 RL

- [ ] `[ON]` 연속 2차 압력항력 ODE(RK4 `dt ≤ 0.5–1 ms` + 이분탐색), `W_throw(c) ∩ W_verify` 합집합 마스크·온라인 재검사, 4축 잔차 공동 사영, 경로 배타성·`speedl`/`servol` 배제·3조건 정착·Mode 5 선행시간 부호/1회 개방 구현 — 산출물: `src/sort_motion/` / PASS: 6개 기준 속도(`1.19778–2.77894 m/s`) 오차 `≤ 1e-3 m/s`·`≤ 1 mm`, 공백 주입 거부 `100%`, 사영 실패 실행 `0`건, 위상 중복 발행 `0`건 (`SPEC-400`, `REQ-PLN-005`, `REQ-PLN-006`, `REQ-PLN-007`, `REQ-ROB-001`, `REQ-ROB-002`, `REQ-ROB-003`, `REQ-ROB-004`, `REQ-GRP-005`, `REQ-GRP-006`)
- [ ] `[OFF]` 대표 시편 3종(`10–30 g`, `≤ 80–100 mm`) 실측 동결 및 `move_spline_joint(sync_type=1)` + 상주 DRL 공존·위상 해상도 실측(불가 시 별도 버전 `amovesj` 전환) — 산출물: `records/calib/specimens.yaml`, `records/bench/spline-drl.md` / PASS: `k_max ≤ 0.30 /m`·시편/목표 극값 편차 `≤ 15 mm`, 경로별 실행 재현성 확인 (`SPEC-400`, `REQ-ROB-001`, `REQ-ROB-004`)
- [ ] `[ON]` MuJoCo(MJX/Python) 6-DOF 자유 물체(`xfrc_applied` 자세 의존 2차 항력)·3개 오픈형 통(바닥 1 + 벽 4 box)·확률 이탈 모델·`dt` 벽 뚫림 감사·DR 결합 제약 구현 및 `legionpc` RTX 5070 Ti 배치 `64–2048` 벤치마크 — 산출물: `sim/mujoco_throw/`, `records/bench/mjx-throughput.md` / PASS: 외력 이중 적용 `0`건, 정착 분류 `100%`, 벽 통과 누락 `0`건, 결합 제약 위반 `0`건 (`SPEC-410`, `REQ-SIM-001`, `REQ-SIM-002`, `REQ-SIM-003`, `REQ-SIM-004`)
- [ ] `[ON]` 실기 동일 관측(`PolicyInput` 금지 필드 차단)·1-step 종결 보상·`ODE → CEM 증류 → 1-step PPO` 학습 및 미사용 연속 영역(방위/높이/반경/DR 편향) 대조 평가·배포 동치 시험 — 산출물: 동결 정책 모델, `dr_version`, 평가 리포트 / PASS: 금지 필드 유입 `0`건, 참값 변경 불변성 `0`, 보상 순위 역전 `0`건, 학습–배포 행동 차 `≤ 1e-4` (`SPEC-000`, `SPEC-400`, `SPEC-410`, `REQ-SYS-008`, `REQ-PLN-008`, `REQ-POL-001`, `REQ-POL-002`, `REQ-POL-003`)

---

## Phase 3 — `YOLO11s-seg` · Depth 폴백 · 동적 `VERIFY`

- [x] `[ON]` `tools/yolo/` 2클래스 베이스라인 검사 및 `legionpc` RTX 5070 Ti 본 학습·ONNX 검증 완료 — 산출물: `download_meta.json`, `dataset_report.json`, `prepare_manifest.json`, `train_summary.json`, `best.onnx` / 실측: `datasets/plastic-bottle-and-can-prepared` 누수 `0`건, `100` epoch, `test mAP50 0.9632`, `mAP50-95 0.8317`, `onnxruntime` 추론 통과 (`tools/yolo/README.md`)
- [x] `[ON]` **4클래스 경로 1 — 공개 사전 코퍼스 구축 및 사전학습:** `ians-research/trashscan` v5 단일화 제외(`waste 4,622 / botella 5`) 확인 완료; 공식 TACO(`taco4`) 이식형 `70/15/15` 구축·검증 및 `home` PC(WSL2 RX 6700 XT ROCm, `HIP_VISIBLE_DEVICES=1`, `TORCH_DISABLE_NATIVE_JIT=1`, `TORCH_DISABLE_NATIVE_AOT=1`) `YOLO11s-seg` 사전학습·ONNX 검증 완료 — 산출물: `datasets/taco_4class_seg_portable/`, `runs/taco_4class_seg_homepc/`, `models/yolo11s_seg_4class_taco/`(`best.pt`, `best.onnx`, `train_summary.json`, `SHA256SUMS`) / 실측: `96/100` epoch(`25분 11초`, 최고 Ep76), `val Box 0.4409 / Mask 0.4328`, `test Box 0.3290 / Mask 0.3315`(소규모 야외 사전학습 기준), `onnxruntime` 2출력 검증 통과 (`tools/yolo/README.md`, `models/README.md`, `SPEC-300`)
- [x] `[ON]` **4클래스 경로 2 — 국내 실물 외형 보강(AI-Hub `71362` `VS_1`):** `71362`(재활용품 분류 및 선별 데이터) 핵심 4클래스 `VS_1`+`VL_1` zip `8`개(`9.2 GB`, `testzip()` 통과)에서 `pure_polygon` `5,098`장 선별 추출, `convert_aihub_seg.py`(`IMAGE_HEIGHT`·`Nx2` 폴리곤·`BOX` 혼재 제외·버스트 중복제거 `--frame-burst-gap 15 --max-per-burst 3`)로 `2,085`장(`1,270`개 버스트) 변환, `merge_seg_datasets.py --preserve-source-splits`로 TACO와 병합(`train 2,350` / `val 332` / `test 331`, `polygon 4,906`개, 누출 `0 / 0`), `home` PC(`best.pt` 시작) `YOLO11s-seg` `60` epoch 파인튜닝·ONNX 검증·GCE/`legionpc` 동기화 완료 — 산출물: `runs/waste_4class_seg_taco_aihub_homepc/`, `models/yolo11s_seg_4class_taco_aihub/`(`best.pt`, `best.onnx`, `train_summary.json`, `eval_taco_test_metrics.json`, `SHA256SUMS`) / 실측: 통합 `val Box 0.5872 / Mask 0.5873`(`mAP50-95 0.5150 / 0.4959`), 통합 `test Box 0.5133 / Mask 0.5188`, 동일 TACO `test 140`장 대조 `Box 0.3290→0.4020 / Mask 0.3315→0.4112`, `onnxruntime` 2출력 통과 (`tools/yolo/README.md`, `models/README.md`, `SPEC-300`)
- [ ] `[OFF]`/`[ON]` 대표 시편 동결 후 현장 D455F 탑뷰 4클래스(`plastic`/`can`/`general`/`other`) 촬영·polygon 확인·인스턴스/장면 `70/15/15` 분할·`test:` 제거 학습·`thresholds-v1.yaml` 동결 및 1회 `test` 평가 — 산출물: 가중치(git 제외)·ONNX·`model-meta.yaml`·`thresholds-v1.yaml` / PASS: 누출 `0`건, 미지 `N ≥ 40` 보류 `≥ 95%`, `general` `N ≥ 30` 오분류 `0`건 목표 (`SPEC-300`, `REQ-VIS-001`, `REQ-VIS-002`)
- [ ] `[ON]`/`[OFF]` `HOLD` 우선순위, 결측·단위 오류 대체 금지, depth 결손 폴백(RANSAC+RGB 차분+prior+다시점), `Min-Z` 컷오프, 소형 시편 및 `640×640` 역변환 검증 — 산출물: `records/calib/small-objects.md`, 단위 시험 로그 / PASS: `general` 폴백 `0`건, 결측 묵시 대체 `0`건, `σ > 15 mm`·폭 `> 106 mm` `100%` `HOLD`, 역변환 `≤ 1 px` (`SPEC-300`, `REQ-VIS-003`, `REQ-VIS-004`, `REQ-VIS-005`, `REQ-VIS-006`, `REQ-VIS-007`, `REQ-VIS-008`, `REQ-VIS-010`)
- [ ] `[ON]`/`[OFF]` 임의 `BinPose` 동적 `VERIFY` IK(`|c_i| ≤ a − m(1 + h_c/D)`, `Z ≥ Z_cut`, `6`순서 최소 이동)·`map_revision` 기준 영상 정렬·4종 상호 배타 판정 및 통제 장면(누적 `0–3`·빈 통·그림자·투명·사각) 검증 — 산출물: `dynamic_verifier`, `records/calib/dynamic-verify.md` / PASS: `107.11 mm` 회귀 일치, 불일치 기준 영상 채택 `0`건, 사각 `MISS` 확정 `0`건, 대조군 오판 `IN` `0`건 (`SPEC-300`, `REQ-VRF-004`, `REQ-VRF-005`, `REQ-VRF-007`, `REQ-VRF-008`, `REQ-VRF-009`, `REQ-VRF-010`)

---

## Phase 3.5 — 비전 + 그리퍼 능동 촉진(쪼물딱) 물성 인지

### Step 0 — 기반 계측 선행

- [ ] `[OFF]` `flange_serial_read` `timeout(1/0.5/0.35/0.25 s)` × 선대기`(0/0.25 s)` × `100`회 지연 벤치(p50/p95/최대·CRC·freshness) 및 `284..291` 워드 순서·부호·`Tick mod 32768` 정정 — 산출물: `records/bench/modbus-latency.md` / PASS: 무오류 최소 조합 확정, 호스트 기한(`15 s`) 대비 촉진 사이클 예산 산출 (`PLAN.md` 4.5)
- [ ] `[OFF]` RH-P12 전 행정 `10`구간 양방향 실측 `w(p)`·손끝 높이 `z(p)` 보정, `grasp_z` 하한(`135 mm` 명목 간극 `−4.9 mm` 포함 전 행정 간극 검증), 빈손 냉·온간 기동전류 `I_empty(p, v, dir, T)` P99 계측 및 `gripper_control.py` `cal_table` 주입(명목 선형식 `740 pulse = 106 mm` 대체) — 산출물: `records/calib/gripper-wp-zp.json`, `records/bench/gripper-friction.md` / PASS: 방향별 `w(p)`·`z(p)` 보정표 동결·`cal_table` 연동, 테이블 간섭 `0`건 (`PLAN.md` 4.5, `docs/BALLISTICS_AND_CONTROL_FORMULATION.md` 5.1)

### Step 1 — 비전 사전 촉진 · 안전 보완 · 2점 강성

- [x] `[ON]` `sort_perception/core/mask_geometry.py` · `physical_prior.py` · `planner.py`(`evaluate_k_drag_envelope`) 구현, `vision_worker.py` 스칼라/`physical_prior` 노출(기존 `HOLD` 계약 불변), GCE 단위 테스트 `55/55`·D455F 현장 8장 ONNX·`home` PC `val 332`장 검증 완료 — 산출물: `4cbc9a2`, `records/bench/vision-material-prior-and-palpation-design-2026-12-31.md`
- [x] `[ON]` 공기저항 탄도·관절/그리퍼 제어·비전+촉각 연속 베이지안 이중 밀도 추정 수식 명세 및 오프라인 코어 모듈 구현·검증 — 산출물: `docs/BALLISTICS_AND_CONTROL_FORMULATION.md`, `specs/SPEC-400-throwing-control.md` `v0.4`, `physical_prior.py`(`BAYESIAN_REGIME_SPECS`, `estimate_density_posterior`), `ballistics.py`(3D RK4·민감도), `kinematics.py`(`6×6` 야코비안·이탈 속도 역산), `gripper_control.py`, `registers.py`/`drl.py`(`render_palpate_drl`, 레지스터 `16..23` 무손실 패킹), `planner.py`(`evaluate_posterior_landing_envelope`, `project_throw_action_4dof`, `plan_density_aware_throw`), `sort_task/core/palpation.py`(`plan_vision_tactile_throw`) / 실측: GCE 오프라인 스위트 `70/70` 통과, 비순환 의존·기존 패리티 유지
- [ ] `[ON]`/`[OFF]` `workflows.py` 고정 `home_ori` yaw 해제·`J6` 비대칭 정렬·스테레오 `height_mm`·`evaluate_k_drag_envelope` 및 `plan_vision_tactile_throw`·`render_palpate_drl`·`decode_palpate_registers` 연동(부하 중 `FC16(275..283)` 실기 검증 후 활성화), D455F 고정 거리 `other` 실물(종이공·스펀지·종이컵·접힌 상자) 임계값 재보정 — 산출물: `src/sort_task/`, `records/bench/palpation-vision-calib.md` / PASS: 고정 yaw 해제, `other` 실물 오분류율 확인, 기존 테스트 회귀 `0`건 (`PLAN.md` 4.5, `docs/BALLISTICS_AND_CONTROL_FORMULATION.md` 6–7)
- [ ] `[ON]`/`[OFF]` `workflows.py`·`guards.py`·`drl.py` 안전 보완(`10 mm` 저고도 무재명령 리프트·`485 mm` 선리프트 제거, 촉진 후 `Profile_Velocity` 복구 확인, 실측 `w(p)` 기반 `GRASP_TARGET_PULSE`/`pulse_ok` 창 재설정, `FC16(275..283)` 부하 중 실기 검증) — 산출물: `src/sort_motion/`, `src/sort_task/`, `records/bench/fc16-loaded.md` / PASS: 부하 중 `FC16` 정상 개방·압착 이탈 `0`건, 저속 프로파일 복사 `0`건 (`PLAN.md` 4.5, 5)
- [ ] `[OFF]` 1차 2점 강성 실기 검증 및 캔 반복 `3σ` 강체 문턱 `delta_mm`(초기 `1.2 mm`) 실측·`compute_palpation_metrics` 반영 — 산출물: `records/param_changes.csv`, 실측 로그 / PASS: `c < delta_mm` 강체 판정 일관성 확인, 얇은 PET 좌굴 손상 `0`건 (`PLAN.md` 4.5, `docs/BALLISTICS_AND_CONTROL_FORMULATION.md` 5.1, 7)

### Step 2 — 3점 히스테리시스 · 12종 시편 키트 · 동기 `τ_g` · 대시보드

- [ ] `[OFF]` `3`점 히스테리시스(`render_palpate_drl` + `decode_palpate_registers`) 실기 검증 및 `6`종 원형 판정(`c, ρ`, 캡 blob 교차, `P_in ≥ 0.80` 포락선 게이트) 현장 시험 — 산출물: 현장 실측 로그, `records/bench/palpation-step2.md` / PASS: `6`종 축퇴 구분(두꺼운/밀봉 얇은/캡 제거 얇은/압착 PET · 구긴 종이공 · 스펀지), `0/0` 특이점·폴백 누락 `0`건 (`PLAN.md` 4.5, `docs/BALLISTICS_AND_CONTROL_FORMULATION.md` 5–6)
- [ ] `[OFF]` 빈 용기·건조 투척 시편 `12`종(정상·찌그러진 `250 mL` 캔, 두꺼운/얇은 `500 mL` PET 밀봉·개봉·압착, 허리 있는 `500–600 mL` PET, 구긴 종이공 `2`종, 건조 스펀지, 빈 종이컵/접힌 `10 cm` 상자) 실기 수집 및 파라미터 재보정: `BAYESIAN_REGIME_SPECS` 촉각 우도(`c0_mm_per_ma`, `beta_density`, `tau_ln_c`, `rho_rec_mean`, `rho_rec_std`), `ARCHETYPE_GRIPPER_POLICY` 전류/`pulse_ok`/`tau_rebound_s`(패드·물체 동기 고속 영상 실측), `compute_release_lead_time_s`(`tau_act_delay_s`, `delta_p_clear`, Stage A `drl_lag_s` 지터) 갱신, `SPEC-410` `u_class[i]` 원형 편향 연동 — 산출물: `records/calib/palpation-kit.yaml`, `records/bench/palpation-tau-g.md`, `records/param_changes.csv` / PASS: 시편 ID 단위 holdout 평가 완료 (`PLAN.md` 1.1, 2.5, 4.5, `docs/BALLISTICS_AND_CONTROL_FORMULATION.md` 2.3, 5.2, 7)
- [ ] `[OFF]` 현장 `legionpc` 동기화 후 `colcon build --packages-select e0509_bringup sort_motion sort_perception sort_task` 및 `colcon test` 재검증 — 산출물: 현장 빌드·테스트 로그 / PASS: 빌드 오류·테스트 실패 `0`건 (`docs/BALLISTICS_AND_CONTROL_FORMULATION.md` 7)
- [ ] `[ON]` 대시보드 "로봇이 느낀 물성 카드"(`_emit_event("PALPATE", card=...)`, 마스크 단축선·캡 썸네일, `w–I` 히스테리시스 삼각형, `c`/`ρ` 막대, 판정 원형·선정 제어값) 연동 — 산출물: `tools/dashboard/static/{app.js,index.html,style.css}` / PASS: 무효 지표 회색 표시, 실시간 이벤트 렌더링 정상 (`PLAN.md` 4.5)

---

## Phase 4 — 실기 편향 적응 · 연속 배치 독립 E2E

- [ ] `[ON]` 전역 1–2축 편향 적응기(특이값 비 검사, 베르누이 로지스틱 + 제한 Thompson Sampling, 예산 `10/20/30`회, `UNKNOWN` 제외, `b=0` 복원) 단위 시험 — 산출물: `sim/mujoco_throw/adapter.py`, 테스트 로그 / PASS: 예산 초과 `0`회, `UNKNOWN` 파라미터 변화 `0`, `policy_hash` 불변 `100%` (`SPEC-410`, `REQ-ADP-001`, `REQ-ADP-002`, `REQ-ADP-003`)
- [ ] `[OFF]` 동결 정책 실기 `10–30`회 적응(기준/탐색/확인 분리; 증거 미달 시 `b=0` 유지) — 산출물: `bias_config.yaml`, `records/trials.jsonl`, `records/param_changes.csv` / PASS: 확인군 재튜닝 유입 `0`건, 판정률·결측 구간·`WRONG_BIN` 기록 완료 (`SPEC-410`, `REQ-ADP-001`, `REQ-ADP-002`, `REQ-ADP-003`)
- [ ] `[OFF]` **최종 연속 배치 독립 E2E 평가 및 리허설:** 임의 연속 위치 이동·6순열 맞교환·혼합 3종·OOD 보류 실행 및 지표 산출 — 산출물: `records/eval-final.md`, `records/trials.jsonl` / PASS: 판정률 `(T−U)/T`, 판정 가능분 `I/(T−U)`, 확인 성공률 `I/T`, 구간 `[I/T, (I+U)/T]`, `WRONG_BIN`, E2E 전체 분모 집계 누락 `0`건 (`SPEC-500`, `REQ-REC-003`, `REQ-REC-006`, `REQ-REC-007`)
