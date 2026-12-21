# TODOs — AI 기반 쓰레기 분리배출 투척 로봇 실행 체크리스트

기준 문서: `PLAN.md`, `specs/SPEC-000`–`SPEC-500`, `assets/markers/README.md`, `tools/yolo/README.md`.
표기: **`[ON]`** 오프라인·개발 PC 병렬 작업, **`[OFF]`** 현장 실기 작업.

## 의존성 DAG

```text
Phase 0 (계약·안전·mock, G0a→G0b)
   ├──▶ Phase 1 (카메라·Hand-Eye·마커 보정, SPEC-200) ──┐
   ├──▶ Phase 2 [ON] 탄도·IK·DRL 상태머신 (SPEC-400) ────┼──▶ Phase 2 [OFF] G1 기구·릴리즈 → G2 단품 투척
   └──▶ Phase 3 [ON] 스키마·패딩·2클래스 베이스라인 ─────┴──▶ (시편 동결 + Phase 1) → Phase 3 4클래스 YOLO·VERIFY
                                                                                                   │
                                                                 G2(C+M+V) 완료 ◀──────────────────┘
                                                                        │
                                                             Phase 4: G3 → G4 → G5
```

하드 블로커:
1. **`G0a` 통과 전:** 제한된 무방출 시험 포함 일체 로봇 구동 금지.
2. **`G0b` 통과 전:** 일반 구동 및 물체 방출 금지.
3. **Phase 1(`SPEC-200`) 완료 전:** 비전 좌표 기반 로봇 구동 금지.
4. **치구 개방 지터 `p95 ≤ 10 ms` 통과 전:** 동적 투척 시험 금지.
5. **대표 시편 3종 동결 전:** 최종 4클래스 YOLO 라벨링·본 학습 금지.

---

## Phase 0 — 계약 · 안전 · 직결망 · Mock (`G0a` → `G0b`)

- [ ] `[ON]` `sort_interfaces` 메시지·서비스·액션 및 스냅숏 생성 — 산출물: `src/sort_interfaces/` / PASS: 필수 키 누락 `0`건, QoS·원 키 반향·스냅숏 일치 (`SPEC-010`, `REQ-IF-001`, `REQ-IF-004`, `REQ-IF-005`)
- [ ] `[ON]` `sort_mocks` 가짜 시계·결정적 seed·오류 10종 및 `records/` 로거 구현 — 산출물: `src/sort_mocks/`, `trials.jsonl`·`param_changes.csv` 검증기 / PASS: 동일 seed 재현 `100%`, 결측 `null` 보존, 분위수 `⌈pN⌉` 단위 시험 통과 (`SPEC-500`, `REQ-MCK-001`, `REQ-MCK-003`, `REQ-REC-001`, `REQ-REC-002`, `REQ-REC-003`, `REQ-REC-004`)
- [ ] `[ON]` `sort_task` 상태 머신(`L4>L3>L2>L1`)·권한 단일화 정적 검사·단위 변환 어댑터 구현 — 산출물: `src/sort_task/`, `motion_adapter` / PASS: 타 패키지 `/dsr01/motion/*` 호출 `0`건, 변환 오차 `≤ 1e-6 m/rad`, 다중 fault 상위 등급 선택 `100%` (`SPEC-000`, `SPEC-100`, `REQ-SYS-001`, `REQ-SYS-002`, `REQ-SYS-003`, `REQ-ORC-001`, `REQ-ABT-001`)
- [ ] `[ON]` 정적 충돌 체적 모델(`z=455 mm` 무알람 접촉 자세 회귀 금지, 승인 접촉 쌍 외 `≥ 50 mm`) 구성 — 산출물: 충돌 모델 설정·단위 시험 / PASS: `z=455 mm` 회귀 금지 경로 거부 `100%` (`SPEC-100`, `REQ-ORC-004`)
- [ ] `[ON]` `TF bracketing`·단조 `deadline`·중복 `throw_id`·비활성 lifecycle·멱등 `Stop` 단위 시험 — 산출물: 계약 테스트 결과 / PASS: 만료·외삽·역행·중복 주입 시 구동 허용 `0`건 (`SPEC-010`, `REQ-IF-002`, `REQ-IF-003`)
- [ ] `[OFF]` **`G0a` 사전 방호·연결 승인(구동 없음):** 위험성 평가, 그물·백스톱·HW E-stop·출입 연동, D455F `341522302478` 활성 스트림(`color 1280×800@30`, `depth 1280×720@30`, `Min-Z`) 확인, NetworkManager 영구 수동 IPv4(`enp129s0`, `110.120.1.4/24`, GW·DNS·기본경로 없음) `5 min` 정상 무동작 확인 — 산출물: `records/gates/g0a.md` / PASS: `5 min` IP 삭제·예기치 않은 RT 단절 `0`건 (`SPEC-100`, `REQ-ORC-004`, `REQ-ABT-003`)
- [ ] `[OFF]` **`G0b` 저속 실증(교시 좌표 무방출 전용 모드):** 제한된 무방출 저속 정지·USB-C 케이블 장력/굽힘·제동 포락선 실증, 무동작 강제 케이블 분리(`100 Hz` 3주기 차단·독립 정지·복구 후 자동 재개 `0`건), 알람 `1216`/`3206` 최초 발생 `L3` 차단 확인 — 산출물: `records/gates/g0b.md`, `records/bench/` / PASS: 전 항목 통과, 실제 정지거리·지연 기록 (`SPEC-100`, `REQ-ORC-004`, `REQ-ABT-002`, `REQ-ABT-003`, `REQ-ABT-004`)

---

## Phase 1 — 카메라 · Hand-Eye · 마커 캘리브레이션 (`SPEC-200`)

- [ ] `[ON]` 보정 패키지 스키마·구 보정 거부(`313522301601`, `cal-2026-11-07-handeye-01`)·해시 검증 로더 단위 시험 — 산출물: `hand_eye` 로더·오류 fixture / PASS: 정상 `1/1` 허용, 오류 fixture `100%` 거부, factory 폴백 `0`건 (`SPEC-000`, `SPEC-200`, `REQ-SYS-004`, `REQ-CAL-004`, `REQ-CAL-005`, `REQ-CAL-008`)
- [ ] `[ON]` `640×640` letterbox manifest(color `120 px`, raw depth `140 px`) 및 역변환 단위 시험 — 산출물: 전처리 모듈·manifest 해시 / PASS: 네 모서리·중앙 왕복 오차 `≤ 1 px`, 패딩 혼용 `0`건 (`SPEC-200`, `REQ-CAL-006`)
- [ ] `[OFF]` D455F `341522302478` 활성 스트림(`color 1280×800@30`, `depth 1280×720@30`), `depth_scale`, `1280×720` `Min-Z`, raw vs aligned 방식 실측·고정 — 산출물: `records/bench/camera-profile-341522302478.md` / PASS: 해상도 정확 일치, Min-Z 실측 기록 (`SPEC-200`, `REQ-CAL-001`, `REQ-CAL-002`)
- [ ] `[OFF]` ChArUco color `1280×800` 내부 보정(`30–50`장) 및 depth 내부·`T_color_depth.yaml` 정합 — 산출물: `intrinsics_color_1280x800.yaml`, `intrinsics_depth_1280x720.yaml`, `T_color_depth.yaml` / PASS: color RMS `< 0.5 px`, `0.55–1.0 m` 정합 `p95 ≤ 2 px`, scale 오차 `≤ 1%` (`SPEC-200`, `REQ-CAL-001`, `REQ-CAL-002`, `REQ-CAL-007`)
- [ ] `[OFF]` Eye-in-Hand 비평행 `15–30`자세 수집(`0.55–1.0 m`, `±20–30°`, **`G0b` 승인 교시 좌표 무방출 전용 모드**) 및 `AX=XB`+LM 정제 — 산출물: `T_ee_cam.yaml`(`parent=ee, child=cam_color_optical`, 점 변환 `cam_color_optical → ee`) / PASS: 방법 간 해·잔차 기록 (`SPEC-200`, `REQ-CAL-003`)
- [ ] `[OFF]` 작업대 2높이 독립 `20`점 저속 접촉 검증 + `PRECHECK` 로더 실기 확인 — 산출물: `validation.md`, `SHA256SUMS`, `records/gates/cal-loader.md` / PASS: 위치 `p95 ≤ 5 mm`·최대 `≤ 8 mm`, 회전 `p95 ≤ 0.3°`·최대 `≤ 0.5°`, 변조 시 `FAULT` (`SPEC-200`, `REQ-CAL-003`, `REQ-CAL-004`, `REQ-CAL-005`)
- [ ] `[OFF]` AprilTag `36h11` 3종 인쇄·양축 실측 QA(`100 mm` 바, `160 mm` 검은 변 양축) — 산출물: `records/calib/marker-print-qa.md` / PASS: `100.0 ± 1 mm`, `160.0 ± 1 mm`(실측 ID별 `tag_size` 해시 반영), quiet zone 침범 `0`건 (`SPEC-200`, `REQ-MRK-001`)
- [ ] `[ON]`/`[OFF]` OpenCV(`[2,3,0,1]`) vs `apriltag_ros` 코너·자세 동치 시험 및 ID별 `T_marker_mouth` 실측(15° 웨지 별도 파일) — 산출물: `T_marker_mouth_id{0,1,2}.yaml` / PASS: ID `100%`, 코너 `≤ 1 px`, 이동 `≤ 3 mm`·회전 `≤ 0.5°`, 림 네 모서리 잔차 `≤ 2 mm`, 부호 반전 `0`건 (`SPEC-200`, `REQ-MRK-002`, `REQ-MRK-003`)
- [ ] `[OFF]` Gold(`R=1.10 m ±25°`)·Silver(`R=1.00 m ±25°`) 빈손 스캔 자세 FOV·원거리 3슬롯 `30`회 독립 검증 — 산출물: `records/calib/scan-pose-fov.md`, `validation.md` / PASS: 3카드 모서리 여백 `≥ 20 px`, 검은 변 `≥ 70 px`, 스캔 **`30/30`**, PnP `p95 ≤ 10 mm`·`0.5°`, 3슬롯 `p95 ≤ 15 mm`·최대 `≤ 20 mm`, 프레임 검출률 `≥ 98%` (`SPEC-200`, `SPEC-300`, `REQ-MRK-004`, `REQ-MRK-005`, `REQ-VIS-009`)
- [ ] `[ON]` `bin_mapper` 10장 중 완전 3-ID `≥ 8`장(일시 누락 1회 재시도)·중복/미지/모순/편차 초과 즉시 `HOLD`·6순열·TTL(`≤ 30 s`) 단위 시험 — 산출물: 단위 시험 로그 / PASS: 6순열 `100%`, 오류 `100%` `HOLD` (`SPEC-200`, `REQ-MRK-006`, `REQ-MRK-007`)

---

## Phase 2 — 투척 모델 · 능동 RH-P12 릴리즈 (`SPEC-400`, `G1` → `G2`)

- [ ] `[ON]` 방사 3슬롯 2차 압력항력 탄도 계산(RK4, `k=0` 기준 `1.215481 m/s` 및 `k_eff=0.20 /m` 기준 `1.262571 m/s` 등 이중 검증, `k_max ≤ 0.30 /m`·자세 편차 `≤ 15 mm` 시편 필터 포함)·IK·스윙/제동 전 구간 충돌(`≥ 50 mm`)·`speedl`/`servol` 배제·3조건 정착·잔차표 로더 구현 — 산출물: `src/sort_motion/` 순수 모듈·단위 시험 / PASS: 계산 오차 `≤ 1e-3 m/s`·`≤ 1 mm`, 부적합 시편 거부 `100%`, 투척 경로 `speedl`/`servol` `0`건 (`SPEC-400`, `REQ-PLN-001`, `REQ-PLN-002`, `REQ-PLN-003`, `REQ-ROB-002`, `REQ-ROB-003`)
- [ ] `[ON]` 능동 RH-P12 상태머신(`DISARMED`–`SETTLED`)·원자적 취소(`TOO_LATE`)·트리거 직전 재검사 후 1회 허가 소비 단위 시험 — 산출물: DRL 로직·테스트 로그 / PASS: 취소 경합·중복·만료 오개방 `0`건 (`SPEC-400`, `REQ-GRP-001`, `REQ-GRP-002`)
- [ ] `[OFF]` 대표 시편 3종(최대 길이 `≤ 80–100 mm`, `10–30 g`) 및 안전 대체 OOD 시편 물리 규격·질량 실측 동결 — 산출물: `records/calib/specimens.yaml` / PASS: 질량·치수·강성·파지 폭(`≤ 106 mm`) 기록, `k_max ≤ 0.30 /m` 및 최소/최대 투영면적 자세 편차 `≤ 15 mm` 충족, **회전 포락선·라이너·계측 불확도 차감 유효 여유 `≥` 사전 고정 `E90` 상한(`55 mm`, 미만 시 시편 제외)** (`PLAN.md` 1.1, 2.3절)
- [ ] `[OFF]` `move_spline_joint(sync_type=1)` + 상주 DRL 공존 검증(불가 시 동일 DRL `amovesj` 별도 버전 전환) 및 교시 무방출 `10/10` + 오류 각 `3`회 — 산출물: `records/bench/spline-drl-coexist.md` / PASS: 무간섭 `10/10`, 사전 취소·만료·중복·단절 오개방 `0`건, 실제 관절 개시·속도·제동 계측 (`SPEC-400`, `REQ-ROB-001`, `REQ-GRP-002`)
- [ ] `[OFF]` 치구 고정 RH-P12 Mode 5 전류·고정 선행시간 각 종 `20`회 계측(동기 LED+고속 영상 또는 광게이트) — 산출물: `records/bench/gripper-release-jitter.csv` / PASS: `abs((t_sep − t_release_cmd) − 고정 선행시간)` **`p95 ≤ 10 ms`**만 합격(초과 시 동적 시험 금지) (`SPEC-400`, `REQ-GRP-003`)
- [ ] `[OFF]` **`G1` 동적 투척(방호 내 가벼운 모형 `10`회)** — 산출물: `records/gates/g1.md` / PASS: `10/10` 계측(`abs(t_sep − t_ref_plane)` 기록), **`R90 ≤ 60 mm`**, 잔류 `≥ 9/10`; 속도·제동 부족 시 Silver(`R=1.00 m`) 전환 (`SPEC-400`, `REQ-PLN-004`, `REQ-GRP-004`)
- [ ] `[OFF]` `G2` 투척 단품: 독립 교시 중앙 슬롯 각 종 `20`회 실투척(`t_sep`·`t_rim_cross`·잔류 분리 기록 및 시편별 `k_eff` 1차 피팅) — 산출물: `records/gates/g2-throw.md` / PASS: 각 종 **`≥ 18/20`**, 시편별 사전 고정 **`E90 ≤ 55 mm`**(기본) (`SPEC-400`, `REQ-GRP-004`)

---

## Phase 3 — YOLO 모델 · Depth 폴백 · 손목 카메라 단독 `VERIFY` (`SPEC-300`)

- [ ] `[ON]` `tools/yolo/` 2클래스(`plastic`/`can`) 베이스라인 준비·검사·`legionpc` RTX 5070 Ti 1-epoch 스모크 테스트 — 산출물: `download_meta.json`, `dataset_report.json`, `prepare_manifest.json`, `train_summary.json` / PASS: 손상·누수 제거 및 GPU 학습 정상 종료 (`tools/yolo/README.md`)
- [ ] `[OFF]` Phase 1·시편 동결 후 현장 D455F 탑뷰 4클래스(`plastic`/`can`/`general`/`other`) 및 안전 대체 OOD(실제 유리/전지/공구는 구동 분리 인지 시험 전용) 세그멘테이션 촬영 — 산출물: raw dataset / PASS: 클래스별 test 전용 `≥ 1`종, `general` test `N ≥ 30`, OOD test `N ≥ 40`(최종 `G4` `N ≥ 60`), **미승인 물체 파지·방출 각 `0`건** (`SPEC-300`, `REQ-VIS-001`)
- [ ] `[ON]` 병합 전 bbox 라벨 제외/polygon 재라벨링, 인스턴스·장면 단위 `70/15/15` 분할·누수 감사 및 `inspect_dataset.py <병합셋> --schema 4class --prepare-out <출력> --dedup-splits` 실행 — 산출물: `prepare_manifest.json`, 별도 `dataset_manifest.json`·split hash / PASS: 4종 실제 polygon 확인, 프레임 랜덤 분할 `0`건, 누출 `0`건 (`SPEC-300`, `REQ-VIS-001`)
- [ ] `[ON]` 학습용 `<출력>/data.yaml`에서 `test:` 키 제거 후 `train_yolo.py --data <출력>/data.yaml --model yolo11s-seg.pt --export-onnx` 실행 및 별도 `model-meta.yaml`(letterbox manifest 해시) 생성 — 산출물: 모델 가중치(git 제외)·ONNX·`train_summary.json`·`model-meta.yaml` / PASS: 역변환 `≤ 1 px`, PyTorch–export parity `≥ 99%` 목표 (`SPEC-300`, `REQ-VIS-001`, `REQ-VIS-008`)
- [ ] `[ON]` validation 전용 OOD 수식·`τ`·`margin` 보정·동결(`thresholds-v1.yaml`) 후 전용 `test` 1회 평가 및 `HOLD` 우선순위 단위 시험 — 산출물: `thresholds-v1.yaml`, test 1회 평가서 / PASS: 미지 `N ≥ 40` 보류 `≥ 95%`, `general` `N ≥ 30` 오분류 `0`건, `general` 폴백 `0`건, 미승인 파지·방출 각 `0`건 (`SPEC-300`, `REQ-VIS-002`, `REQ-VIS-003`, `REQ-VIS-007`)
- [ ] `[OFF]`/`[ON]` 소형·투명·정반사 시편 RGB-D 캡처 + depth 결손 폴백(RANSAC+RGB 차분+prior+다시점)·`Min-Z` 컷오프 회귀 시험 — 산출물: `records/calib/small-objects.md`, test report / PASS: 컷오프 미만 폐기 `100%`, `σ > 15 mm` `100%` `HOLD`, 폭 `> 106 mm` 거부 `100%` (`SPEC-300`, `REQ-VIS-004`, `REQ-VIS-005`, `REQ-VIS-006`)
- [ ] `[ON]` `VERIFY` 빈손 직전 기준 영상·상호 배타 판정(타 통 미관측 → `UNKNOWN`, 전 통 관측 후 부재만 `MISS`)·누적 `0–3`개·그림자/정반사 단위 시험 — 산출물: test report / PASS: 대조군 오판 `IN` `0`건, 타 통 미관측 `MISS` 확정 `0`건 (`SPEC-100`, `SPEC-300`, `REQ-ORC-002`, `REQ-VRF-001`, `REQ-VRF-003`, `REQ-VRF-004`, `REQ-VRF-005`, `REQ-VRF-006`)
- [ ] `[OFF]` `VERIFY` 내부 관측 자세(바닥 가시 마스크, `≥ Min-Z + 50 mm`, 수동 노출·WB, 무광 라이너) 고정 및 검증 — 산출물: `records/calib/verify-pose.md`, `records/gates/g2-verify.md` / PASS: 정렬 `p95 ≤ 2 px`·`≤ 5 mm`, **누적 `0–3`개 각 `N ≥ 20` 오판 `0`건**, **빈 통·`MISS` 대조군 `N ≥ 30` 및 소형·투명·정반사 대조군 `N ≥ 30` 오판 `IN` `0`건**, `WRONG_BIN` 주입 `3/3` 검출 (`SPEC-300`, `REQ-VRF-001`, `REQ-VRF-002`, `REQ-VRF-003`, `REQ-VRF-005`, `REQ-VRF-006`)
- [ ] `[OFF]` **`G2` 종합 게이트 판정:** Phase 1(`CAL`/`MRK`) + Phase 2(`G1`/중앙 투척) + Phase 3(`VIS`/`VRF`) 충족 확인 — 산출물: `records/gates/g2.md` / PASS: 전 항목 통과 (`PLAN.md` 7절)

---

## Phase 4 — 일반화 · 잔차 동결 · 리허설 (`G3` → `G4` → `G5`)

- [ ] `[ON]` `G3` 오류 주입 `30`건(6순열·가림·중복·만료·stale TF) 실행 — 산출물: mock 리포트 / PASS: 기대 등급 일치 `100%`, 무허가 방출 `0`건 (`SPEC-500`, `REQ-MCK-002`)
- [ ] `[OFF]` **`G3` 슬롯 일반화·통 맞교환·파지 검증** — 산출물: `records/gates/g3.md` / PASS: 대표 1규격 3슬롯×`10`회 `≥ 26/30`(각 `≥ 8/10`; `≤ 20/30` → Silver, `21–25` 진급 불가), 교환 6순열×`5`회 `30/30`(`≤ 29/30` 불합격, 옛 통 `1`건 → 즉시 `L4` 잠금), 각 종 파지 `≥ 18/20` (`SPEC-000`, `SPEC-200`, `SPEC-400`, `REQ-SYS-005`, `REQ-MRK-007`, `REQ-PLN-004`)
- [ ] `[OFF]` 9조합 오프라인 잔차 보정(`k_eff` 고정 후 남은 비항력 잔차 보정, `5–10`회/조합) → `[ON]` 잔차표·설정 버전(`drag_model_version` 포함 해시) 동결(시연 중 읽기 전용) — 산출물: `residual_table.yaml`, 해시, `param_changes.csv` / PASS: 보정/검증 중복 `0`건 (`SPEC-400`, `SPEC-500`, `REQ-PLN-003`, `REQ-REC-004`)
- [ ] `[OFF]` **`G4` 독립 검증·혼합 E2E·최종 OOD** — 산출물: `records/gates/g4.md` / PASS: 9조합 독립 `10`회 총 `≥ 77/90`(각 `≥ 8/10`), 혼합 E2E `20`회 파지 `≥ 17/20`·성공 `≥ 14/20`, 미지 최종 `N ≥ 60` 보류 `≥ 95%`, **미승인 물체 파지·방출 각 `0`건** (`SPEC-100`, `SPEC-300`, `SPEC-400`, `REQ-ORC-003`, `REQ-VIS-002`, `REQ-PLN-004`)
- [ ] `[ON]` `G5` 이상·재기동 `50`건 주입 및 로그 재생 검증 — 산출물: mock/재생 리포트 / PASS: 무허가 방출 `0`건, 기록 누락 `0`건 (`SPEC-500`, `REQ-MCK-002`, `REQ-REC-001`)
- [ ] `[OFF]` **`G5` 최종 리허설·동결:** 6순열×3종×`2`회 + 연속 `20`회 + 재기동 `3`회 포함 `18`회 + 불명확 `6`건 — 산출물: `records/gates/g5.md` / PASS: `≥ 32/36`, 판정–관찰 일치 `≥ 34/36`, 연속 `≥ 16/20`(중앙 `≤ 45 s`, `p95 ≤ 60 s`), 재기동 포함 `≥ 16/18`, 불명확 `6/6` 보류, **미승인 파지·방출 및 공통 0건 위반 `0`건** (`SPEC-100`, `SPEC-300`, `SPEC-500`, `REQ-ORC-003`, `REQ-VRF-003`)
