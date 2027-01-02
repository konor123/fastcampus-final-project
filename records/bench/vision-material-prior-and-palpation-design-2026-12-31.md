# 비전 기반 물성 추정·투척 물리 모델 구현 및 능동 촉진(쪼물딱) 설계 기록

- 기록 일시: `2026-12-28` – `2026-12-31` (정리: `2027-01-02`)
- 반영 커밋: `0c2a609`, `d3c6969`, `4cbc9a2`, `3b00cc5`
- 실행 환경 구분:
  - GCE 오프라인 검증: Python 가상환경(`cv2 5.0.0`, `numpy 2.5.4`, `pytest 7.4.4`) — 단위 테스트 5개 스위트, D455F 현장 사진 8장 ONNX 평가
  - `home` PC (`DESKTOP-VQ2KDIU`, WSL2 `Ubuntu-24.04`, `AMD Radeon RX 6700 XT` ROCm `gfx1031`): `waste_4class_seg_taco_aihub/val` (`332`장) GT 폴리곤 및 `best.pt` GPU 추론 대규모 검증
  - `legionpc`: `2026-12-31` 점검 시 오프라인으로 실기 계측 미진행
- 기준 문서: [PLAN.md](../../PLAN.md), [TODOs.md](../../TODOs.md), [SPEC-300](../../specs/SPEC-300-perception.md), [SPEC-400](../../specs/SPEC-400-throwing-control.md), [SPEC-410](../../specs/SPEC-410-sim-rl.md)

---

## 1. 불규칙 PET·일반쓰레기 물성 인지 타당성 및 탄도·결함 감사 (`2026-12-28`)

- **3단계 구조 채택:** 질량(`g`), 탄성률(`MPa`), 항력계수(`C_d`)의 단독 정밀 역산 대신 **① 시각 사전 단서(크기·자세·형상·항력 후보) → ② 정지 접촉·능동 촉진(눌림·복원·미끄럼) → ③ 동작 모드·파라미터 적응** 구조로 설계했다.
- **고항력 품목 원거리 탄도 한계 (`planner.py` / `ballistics.py` 기본 LONG 모델, `R_bin = 1.571 m`, `u = 0.55`, `v_eff = 1.0`):**
  - `k_drag = 0.35 /m`: `vel_scale = 0.7302` 실행 해 존재.
  - `vel_scale = 0.85` 고정 시 `k_drag = 0.30 → 0.60 /m` 변화로 착지 거리 `1.800 → 1.558 m` (`−242 mm`).
  - `k_drag = 0.90 /m`: 최대 설정(`vel_scale = 0.88`)에서도 착지 거리 `1.404 m`로 `167 mm` 부족 → 비닐·펼쳐진 평면 종이 등 초고항력 품목을 기본 투척 시편에서 제외했다.
- **제어·통신·워크플로 결함 감사 항목:**
  - `src/sort_motion/sort_motion/core/drl.py` (`208–221`행, 당시 기준): `Goal_Position = 680` 유지 상태에서 `write_current_checked(open_current_ma)` + `wait(0.22)` 후 `amovej` 실행으로 스윙 전 선가압 상한 노출이 약 `0.64–0.74 s`로 추정됨. 정지 `fw = 15` ACK를 통과한 단일 원자 `FC16(275..283)`(`27 B / 4.69 ms`)를 `d264e90`에서 분리 반영했으며 부하 중 실기 검증 대기.
  - `read_words(284, 8)` 실측 간격이 `918–924 ms`(`wait 80 ms` 제외)로 나타나 독립 지연 벤치 전에는 약 `1 Hz` 정지 종단값 기준으로 설계해야 하며, Realtime Tick 차분(`mod 32768`) 정정이 필요하다.
  - `src/sort_task/sort_task/bench/workflows.py`: 초기 파지 판정 전 `485 mm` 선리프트, 고정 `home_ori` yaw 사용, `GRASP_TARGET_PULSE = 680` 및 `pulse_ok 150..620` 창이 압착 PET·종이공을 잘라내는 제약을 식별했다.

---

## 2. 비전 + 그리퍼 능동 촉진(쪼물딱) 통합 설계 및 시편 범위 확정 (`2026-12-30`–`12-31`, `0c2a609`, `d3c6969`)

- **관측 원리:** RH-P12-RN(A) Mode 5 전류는 힘 센서가 아니라 전류 상한이다. 정지 접촉 시 전류는 지령값으로 수렴하므로, 물성 정보는 **전류 단계 증가에 따른 변위**(`c = w_1 − w_2`)와 **능동 후퇴 후 동일 `I_1`·동일 닫힘 방향 재접촉 폭 차이**(`ρ = (w_3 − w_2)/(w_1 − w_2)`)에서 추출한다.
  - `1181:1` 비역구동 감속기 특성상 `Goal_Current`만 낮추는 무반응은 소성 판정 근거가 될 수 없으므로, 탁상 지지 상태에서 능동 후퇴로 하중을 해소한 뒤 동일 방향으로 재접촉한다.
  - 강체(`c < δ`)에서는 `ρ`가 `0/0` 특이점이 되므로 `RIGID / ρ = NaN`으로 처리한다.
  - 촉진 후에는 원래 `Profile_Velocity` 복구를 확인해 고속 개방 프레임에 저속이 복사되지 않도록 한다.
- **리프트 및 폭 유효성 게이트:**
  - 공중 후퇴 시 낙하 위험을 피하기 위해 탁상 1회 촉진 후 **`10 mm` 저고도 무재명령 리프트**로 `Δp_lift` 미끄럼을 확인한다.
  - `Δw = w_vis − w_1`은 접촉 현·링크 `z(p)`·마스크 정의차가 섞이므로 물성 지표가 아니라 **투명 PET 라벨 전용 마스크 감지 게이트**(`w_1 > w_vis + 10 mm` → `w_vis_valid = False`)로만 사용한다.
- **시편 범위 확정 (`0c2a609`, `d3c6969`):**
  - 포함(빈 용기·건조 투척 시편 `12`종, `≤ 106 mm` 행정 안전): 정상·찌그러진 `250 mL` 캔, 두꺼운/얇은 `500 mL` PET(밀봉·캡 제거·압착), 허리 있는 비대칭 `500–600 mL` PET, 구긴 종이공(`6–10 cm`) `2`종, 건조 스펀지, 빈 종이컵·접힌 `10 cm` 상자.
  - 제외: 비닐봉투, 펼쳐진 평면 종이, `1.5 L`급 대형 병(행정 여유 부족), 액체 잔류·젖은 시편, `VERIFY` 팔 관절 토크 차분 검사.

---

## 3. 비전 마스크 기하·투척 물성 사전 추정·항력 포락선 검사 구현 (`2026-12-31`, `4cbc9a2`)

### 3.1 추가·수정 모듈

| 경로 | 변경 | 핵심 내용 |
|---|---|---|
| `src/sort_perception/sort_perception/core/mask_geometry.py` | 신규 | ROS 무의존 순수 함수. ROI 크롭(`pad = 10`), `solidity`/`compactness`/`rectangularity`/`aspect_ratio`, PCA 장·단축 및 양단 폭 비대칭(`j6_mode_hint`), DT/waist 하이브리드 파지점과 `safe_fg = (raw_u8 > 0) & (bin_mask > 0)` 기반 마스크 내부 100% 보장, 침식 내부 조명 정규화 `wrinkle_density`(`WRINKLE_HIGH_THRESH = 0.50`), 내부 Lab `chroma`/`lab_std`(1회 변환 재사용), `pet` 전용 `cap_blob_hint`(`CAP_SCORE_THRESH = 0.60`), 베이스 좌표 투영, `check_w_vis_validity` |
| `src/sort_perception/sort_perception/core/physical_prior.py` | 신규 | ROS·`sort_motion` 무의존. 문헌·산업 규격 물성표 `MATERIAL_PRIORS`, `classify_other_visual_subtype`, `estimate_3d_geometry`, `estimate_physical_properties`, `refine_physical_prior_with_palpation` |
| `src/sort_motion/sort_motion/core/planner.py` | 수정 | `evaluate_k_drag_envelope` 추가(기존 `plan_whip_throw` 무수정). `plan_nom.feasible = True`일 때 `250 mm` 입구 `spread ≤ 80%`, `max_abs_err ≤ 45%` 검사 및 `OK` / `NEEDS_PALPATION` / `OUT_OF_ENVELOPE` 분기 |
| `tools/dashboard/vision_worker.py` | 수정 | `SPEC-300` `HOLD` 계약 유지 상태에서 `mask_*` 스칼라 필드 병합 및 `table_view_ready` 시 베이스 투영·`physical_prior` 추가 |
| `src/sort_perception/test/test_mask_geometry.py` | 신규 | 단위 테스트 6종(인쇄 캔, 회전 원통 투영, 비대칭 병·비-`pet` 캡 억제, 오목 압착 `dt_waist_hybrid`, 주름 침식·밝기 불변성, `w_vis`·구멍 마스크) |
| `src/sort_perception/test/test_physical_prior.py` | 신규 | 단위 테스트 5종(알루미늄 캔 3종, PET 비전·촉진 분기·라벨 마스크 `w_touch` 복원, `other` 4종 시각·촉진 보정, `evaluate_k_drag_envelope` 연동, JSON 안전성) |
| `tools/dashboard/test_dashboard.py` | 수정 | 신규 스칼라 필드 존재 및 `HOLD` 계약 불변 검증 추가 |

또한 중간발표 제출 샘플 PDF(`docs/중간발표_제출_샘플.pdf`, `390,821 B`)를 `3b00cc5`에 별도 반영했다.

### 3.2 알려진 물성 기준표 (`MATERIAL_PRIORS`, `ρ_air = 1.225 kg/m³`)

볼록 용기는 코시 평균 투영면적(`A_mean = S_convex / 4`)을 사용하며, 속빈 용기(`shell`)는 표면밀도 `σ`, 채움형(`bulk`)은 부피밀도 `ρ_bulk`로 질량을 계산한다.

| 프로파일 | 질량·형상 모델 | 기준 `σ` (`g/m²`) 또는 `ρ_bulk` (`kg/m³`) | `C_d` (`lo / nom / hi`) | 비고 |
|---|---|---|---|---|
| `can_aluminum_std` / `can_dented` | `shell` / `cylinder` | `σ = (350, 405, 465)` | `(0.68, 0.80, 0.95)` / `(0.70, 0.82, 0.98)` | `3004/3104` 합금 `250/355/500 mL`, 압착 시 `S_shell` 보정 |
| `pet_thin_water` | `shell` / `cylinder` | `σ = (180, 215, 255)` | `(0.70, 0.82, 0.95)` | `500 mL` 얇은 생수병(`9–12 g`) |
| `pet_csd_medium` | `shell` / `cylinder` | `σ = (385, 445, 505)` | `(0.70, 0.82, 0.95)` | `500 mL` 탄산병(`20–25 g`) |
| `pet_thick_sports` | `shell` / `cylinder` | `σ = (450, 540, 640)` | `(0.68, 0.80, 0.92)` | `500–600 mL` 스포츠·고온충진병(`25–35 g`) |
| `pet_unknown_wall` / `pet_crushed` | `shell` / `cylinder` | `σ = (185, 400, 620)` / `(190, 320, 480)` | `(0.68, 0.82, 0.95)` / `(0.70, 0.85, 0.98)` | 비전 단독 구간(촉진으로 분기) |
| `other_paper_cup` | `shell` / `frustum` | `σ = (260, 360, 480)` | `(0.78, 0.90, 1.05)` | `180–350 gsm` + PE 코팅 `8 oz` 기준(`6–10 g`) |
| `other_folded_box` | `shell` / `box` | `σ = (350, 650, 1150)` | `(0.80, 0.95, 1.10)` | 날개 겹침 `S_shell = 1.35 × S_convex` |
| `other_crumpled_paper` | `bulk` / `ellipsoid` | `ρ = (40, 95, 200)` | `(0.45, 0.55, 0.65)` | 공극 `75–90%`, 촉진 `c`에 따라 단조 보간 |
| `other_pu_sponge` | `bulk` / `box` | `ρ = (16, 24, 38)` | `(0.82, 0.95, 1.08)` | 연질 가정용 PU 폼 |
| `other_general_unknown` | `bulk` / `ellipsoid` | `ρ = (24, 80, 190)` | `(0.50, 0.75, 1.00)` | 비전 모호 폴백 |

- 비전 단독 `other` 추정 시 `medium` 신뢰도는 `0.85 / 1.15`, `low` 신뢰도는 `0.80 / 1.30`으로 구간을 보수 확장한다.
- 촉진 결합 시 `pet`은 `cap_blob_hint` + 고복원(`ρ ≥ 0.75`)이면 밀봉 공기 스프링(`pet_sealed_air_spring`)으로 분기해 얇은 밀봉병을 두꺼운 병으로 오인하지 않도록 했다.
- `evaluate_k_drag_envelope`에서 `R = 1.35 m`의 비전 단독 PET(`k = 0.31 [0.14–0.90]`)는 `k_hi` 미도달(`R = 1.20 m`까지 도달) 때문에 초기 `worst_case_reachable` 게이트에서 `OUT_OF_ENVELOPE`로 빠졌다. `plan_nom.feasible = True`일 때 `needs_palpation_narrowing = not within_bin_envelope`로 수정하고 `worst_case_reachable` 진단 필드는 유지했다.

---

## 4. 오프라인·대규모 검증 및 보정 결과 (`2026-12-31`)

### 4.1 GCE 오프라인 검증

- **단위 테스트 5개 스위트 (`sort_motion`, `sort_perception`, `sort_task`, `throw_bench`, `dashboard`):** `55 passed in 11.43s`. (1차 전체 실행 시 부하 중 `test_sort_job_gating_exclusion_stop_and_cache` 타이밍 레이스 1회 실패 → 단독 `12 passed in 6.17s` 및 2차 전체 `55 passed`.)
- **`mask_geometry` 지연 (`1280×800`, 20회 평균):** 전체 프레임 `83.2 ms` → ROI 크롭 `23.49 ms` → `minAreaRect`·Lab 통계 추가 `24.46 ms` (`+4.1%`).
- **D455F 현장 사진 8장 ONNX 평가 (`17`건 검출, 근사 `0.53 mm/px`, 목표 `(0.0, 1.35, 0.38)`):**
  - `can` `5/5`: `cap = 0`, `RIGID_CAN_CANDIDATE`, `can_aluminum_std`, `k_drag = 0.30 [0.19–0.42]`, `OK`.
  - 유캡 `pet` `10/10`: `cap = 1` (`cap_score 0.63–0.96`).
  - 무캡·마스크 캡 미포함 `pet` `2/2`: `cap = 0` (`cap_score 0.52, 0.54`).
  - 찌그러진 `pet` 1건(`pet_t6_post_table.jpg`): `solidity = 0.85`(반올림 전 `< 0.85`), `dt_waist_hybrid`, `CRUSHED_PET_CANDIDATE`, `k_drag = 0.34 [0.16–0.77]`.
  - `pet` `12/12`: `NEEDS_PALPATION`.

### 4.2 `home` PC 대규모 검증 (`AMD Radeon RX 6700 XT` ROCm)

데이터셋: `waste_4class_seg_taco_aihub/val` (`332`장, class `3` 폴리곤 `96`건 제외; Part A GT `439`건 중 `valid = 433`, Part B `best.pt` `conf = 0.45` 층화 `120`장 예측 `324`건 전량 `valid`, 전 회차 예외 `0`).

| 차수 (소요 시간) | 구분 | `in_mask` | `cap_blob_hint` (`can` / `other` / `pet`) | `other` 분포 | 지연 `mean / p50 / p95` |
|---|---|---|---|---|---|
| 1차 보정 전 (`23.47 s`) | GT (`433`) | `433/433` (`100.0%`) | `42 (33.6%)` / `53 (42.4%)` / `125 (68.3%)` | `wr ≥ 0.22` `97/125 (77.6%)`, 혼합 `81.6%` | `11.95 / 10.16 / 29.64 ms` |
| 1차 보정 전 | 예측 (`324`) | `323/324` (`99.69%`) | `36 (50.7%)` / `86 (42.4%)` / `31 (62.0%)` | `wr ≥ 0.22` `170/203 (83.7%)`, 혼합 `87.2%` | `15.69 / 10.62 / 48.38 ms` |
| 2차 보정 후 (`21.58 s`) | GT (`433`) | `433/433` (`100.0%`) | `0` / `0` / `109 (59.6%)` | `COMPACT 66 (52.8%)` / `CRUMPLED 59 (47.2%)` | `11.95 / 9.90 / 29.33 ms` |
| 2차 보정 후 | 예측 (`324`) | `324/324` (`100.0%`) | `0` / `0` / `26 (52.0%)` | `COMPACT 88 (43.3%)` / `CRUMPLED 115 (56.7%)` | `16.94 / 11.53 / 51.24 ms` |
| 3차 `physical_prior` 포함 (`24.79 s`) | GT (`433`) | `433/433` (`100.0%`) | `0` / `0` / `109 (59.6%)` | 종이공 `39 (31.2%)`, 종이컵 `34 (27.2%)`, 상자 `26 (20.8%)`, 미상 `24 (19.2%)`, 스펀지 `2 (1.6%)` (`medium 78`, `low 47`) | `16.24 / 12.48 / 42.73 ms` |
| 3차 `physical_prior` 포함 | 예측 (`324`) | `324/324` (`100.0%`) | `0` / `0` / `26 (52.0%)` | 종이공 `84 (41.4%)`, 종이컵 `60 (29.6%)`, 상자 `33 (16.3%)`, 미상 `23 (11.3%)`, 스펀지 `3 (1.5%)` (`medium 125`, `low 78`) | `20.69 / 13.04 / 73.40 ms` |

- GT 매칭(`IoU ≥ 0.30`, `99`건, `same_cls = 84`): `IoU p50 = 0.9273`, `w_vis_px` 오차 `p50 = 6.0 px` (`3.40%`, `p25 = 1.38%`, `p75 = 7.05%`).
- 1차 관찰: 소면적(`area < 5,000 px`) 객체는 침식 하한(`k = 3`)으로 `other wrinkle_density p50 = 0.554`(중·대면적 `0.312–0.330` 대비 약 `1.7`배)로 편향됨.

---

## 5. 잔여 실측 항목 (`TBD(실측)`)

- RH-P12 `w(p)`·`z(p)` 10구간 양방향 보정표, 빈손 기동전류 `I_empty(p, v, dir, T)` P99, 그리퍼 턱 축 부호.
- `flange_serial_read` `timeout × 선대기 × 100`회 지연 벤치 및 `Tick mod 32768` 정정.
- 촉진 분기 문턱(`PALPATION_RIGID_COMPLIANCE_MM_PER_MA = 0.025`, `SOFT = 0.12`, `HIGH_RECOVERY = 0.75`, `LOW_RECOVERY = 0.45`) 및 건조 `12`종 실물 키트·동기 `τ_g` 실측.
- D455F 고정 촬영 거리 `other` 실물(종이공·스펀지·종이컵·접힌 상자) 기반 `WRINKLE_HIGH_THRESH` 및 세부 유형 임계값 재보정.
- `workflows.py` 단축 yaw / `J6` 비대칭 정렬, 스테레오 `height_mm`, `evaluate_k_drag_envelope` 연동.
