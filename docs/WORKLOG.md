# AI 기반 쓰레기 분리배출 투척 로봇 — 프로젝트 기술 문서 및 작업 기록

> **한 줄 요약:** Doosan E0509 손목 장착 Intel RealSense D455F(Eye-in-Hand)와 ROBOTIS RH-P12-RN(A) 능동 릴리즈로 임의 연속 위치에 배치·교환된 AprilTag 쓰레기통(`250 × 250 × 380 mm`)에 3종 폐기물(`PET` · `CAN` · `OTHER`)을 분류·투척하는 자율 분리배출 시스템
>
> - **저장소:** [konor123/fastcampus-final-project](https://github.com/konor123/fastcampus-final-project) · [README.md](../README.md) · [PLAN.md](../PLAN.md) · [TODOs.md](../TODOs.md) · [specs/README.md](../specs/README.md)
> - **대상 기간:** `2026-12-14` – `2027-01-02` (기준 커밋 `3b00cc5`)
> - **산출 완료:** `e0509_bringup` + 기능 단위 ROS 2 패키지 3종(`sort_motion`, `sort_perception`, `sort_task` = `4/6`), D455F `1280×800` `T_ee_cam` 19자세 `PARK`, 3클래스 `YOLO11s-seg` `field_v4` 모델·ONNX(`SHA256SUMS`), 팀 웹 대시보드(분리배출 실행·카메라 클릭 투척·고정 PIN)·교차 PC FastDDS 유니캐스트 게이트웨이, `FC16(275..283)` 단일 원자 개방 분리·심도/저전류 파지 반영(`d264e90`), `SPEC-000`–`500` 명세 및 Phase 3.5 능동 촉진 계획(`0c2a609`, `d3c6969`), 비전 마스크 기하·투척 물성 사전 추정·항력 포락선 검사 오프라인 구현·검증(`4cbc9a2`, [vision-material-prior-and-palpation-design-2026-12-31.md](../records/bench/vision-material-prior-and-palpation-design-2026-12-31.md)), 중간발표 제출 샘플 PDF(`3b00cc5`)
> - **현장 벤치 결과:** `WHIP-C45-E5-76pct` 오버핸드 실물 투척 `1`회 성공(`12/24`, 저장소 추적 기록), AprilTag `CAN` 계측 + `WHIP-LONG-Y` 통 입수 `2`회 성공(`12/26 R=1.355 m`, `12/28` 패키지 CLI `R=1.4501 m` — `15144c9` 검증 요약; 원본 AVI/JSON/CSV는 현장 PC `records/bench/throw_bench/` 보관, git 미추적), `PET` `1–9`차 시행(`T6`에서 `J6=+90°`로 걸림 해소 관측, 정지 `FC16(275..283)` `fw=15` ACK 통과, `pet_t10` 미실행; 원본 로그 현장 PC 보관)
> - **구동 차단 조건(미충족) 및 통합 대기:** `PLAN.md`·`SPEC-200` 기준 작업대 2높이 `20`점 TCP 접촉·원거리 표적 검증(`validation.md`) 및 depth 보정(`depth_camera.json`, `T_color_depth.json`, 활성 `Min-Z`) 미완료; `d264e90` 현장 PC 동기화·재빌드·재시험 및 부하 중 `FC16` 실기 검증 미완료; `SPEC-300` v0.4 3클래스 정식 통일·`thresholds-v1.yaml` 동결, Phase 3.5 `workflows.py` 단축 yaw·포락선 연동 및 Step 0 계측·실기 촉진(Step 1 오프라인 비전·물성 추정 모듈은 `4cbc9a2` 완료), `sort_interfaces` · `sort_mocks` · `sim/mujoco_throw/` · 동적 `VERIFY` · 3통 통합 E2E 대기

---

## STAGE 01. 기획 (PRD · UR → SR 요구사항 명세)

### 1.1 문제 정의 · 프로젝트 목표 · 범위 통제

| 구분 | 내용 |
|---|---|
| **문제 정의 (Problem)** | 고정 좌표·정적 픽앤플레이스 중심의 기존 분리배출 로봇은 쓰레기통 위치가 바뀌면 수동 재교시가 필요하며, 작업 반경이 매니퓰레이터의 직접 도달 범위로 제한된다. 또한 투명·반사·찌그러진 재활용품은 깊이 결손과 오분류 위험이 커 불명확한 입력에 대한 안전 보류(`HOLD`) 체계가 필요하다. |
| **프로젝트 목표 (Goal)** | E0509 손목 카메라(D455F) 단독 인지와 RH-P12-RN(A) 능동 릴리즈를 결합해 작업공간 내 **임의 연속 위치 `(x, y, z)`에 배치·이동·교환되는** AprilTag `36h11` 쓰레기통을 매 라운드 빈손 다중 시점 스캔으로 재인식하고, 2차 압력항력 ODE + MuJoCo(MJX) 잔차 RL 기반으로 `PET` · `CAN` · `OTHER` 3종을 안전하게 투척 분류한다. |
| **포함 범위 (In Scope)** | 임의 연속 좌표 자유 배치·이동·6순열 맞교환 대응 빈손 `1–3`시점 `SCAN_BINS`; Eye-in-Hand D455F(`30 fps`) 단독 인지 및 사후 동적 `VERIFY` (`IN` / `WRONG_BIN` / `MISS` / `UNKNOWN`); 2차 압력항력 RK4 ODE 기준해 + MuJoCo(MJX) 6-DOF DR 1-step 잔차 RL + `10–30`회 이진 보상 편향 적응; 제어기 상주 DRL 위상·방향 동기 1회 능동 릴리즈; 불명확·OOD·파지 폭 초과 입력 시 `HOLD` 처리(미인식 물체 강제 기본 분류 금지); `YOLO11s-seg` `mask_full` 기반 단축 파지 정렬과 **RH-P12 탁상 능동 촉진(쪼물딱: `c`, `ρ`) + `10 mm` 저고도 무재명령 리프트**; 팀 관측·현장 데이터 수집·안전 제어·클릭 투척 웹 대시보드 및 교차 PC ROS 2 원격 게이트웨이 |
| **제외 범위 (Out of Scope)** | 외부 런타임 카메라·IR 브레이크빔·림 교차 외부 계측 장치(오프라인 벤치 착탄 계측용 USB 낙하 카메라는 개발 검증 전용); 실기 로그로부터 연속 물리량(항력, 슬립, 분리 시각)을 역추정하는 Real-to-Sim SysID; 시연 중 온라인 신경망 가중치 업데이트; `speedl` / `servol` PC 실시간 스트리밍 기반 투척; 일반쓰레기(`OTHER`/`general`)의 미인식 기본 분류 폴백; 입구 림 걸림·튕김 위험이 높은 장신 500 mL PET 병의 기본 시편 사용; 초고항력·비정형 품목(비닐봉투, 펼쳐진 평면 종이); `1.5 L`급 대형 병(RH-P12 행정 `106 mm` 여유 부족); **액체 잔류·젖은 시편(빈 용기·건조 시편만 사용) 및 팔 관절 토크 차분 검사**(`d3c6969` 반영) |

### 1.2 대상 장비 · 시편 · 마커 규격

| 항목 | 사양 및 실측 사실 | 구분 |
|---|---|---|
| **로봇** | Doosan E0509 (`dsr01`), 6축, 반경 `900 mm`, 가반하중 `5 kg`, J1–J6 최대속도 `120/120/150/225/225/225 °/s`, J3·J5 `±155°`, 나머지 `±360°`. `doosan-robot2` Jazzy `dade65d` (`DRCF_VER=2` 빌드 필수), `DRCF GF02100300`, `DRFL GL013304`, 제어기 TCP 미설정(`posx` = `link_6`), `global-normal` 플랜지 속도 한도 `2500.000 mm/s` | 실측 · 사양 |
| **그리퍼** | ROBOTIS RH-P12-RN(A), 자중 `500 g`, 행정 `0–106 mm`, 최대 닫힘 속도 `75 mm/s`, 최대 파지력 `170 N`, Mode 5 Goal Current 제한, 플랜지 RS-485 Modbus-RTU(`ID 1`, `57600 8N1`, `model 35074`, `fw 15`, `current_limit_ma 661`). 개방 실측: `650 mA` `591–600 pulse/s` vs `300 mA` `218–219 pulse/s` | 실측 · 사양 |
| **카메라** | Intel RealSense D455F, 시리얼 `341522302478`, FW `5.17.3.10`, USB 3.2. Color `1280×800@30`(`fx=645.64`, `fy=645.08`, `cx=646.60`, `cy=420.18`), Depth `1280×720@30`(데이터시트 `Min-Z 520 mm`, 활성 `Min-Z` 실측 대기). 구 보정 `cal-2026-11-07-handeye-01`(`313522301601`) 사용 금지 | 실측 · 사양 |
| **개발 · 학습 PC** | `legionpc`(Ubuntu 24.04, RTX 5070 Ti 12 GB, PyTorch `2.11.0+cu128`, CUDA `12.8`, `ultralytics 8.4.251`, 실기 제어·추론·학습) / `home` PC(WSL2 Ubuntu 24.04, RX 6700 XT 12 GB `gfx1031`, TheRock ROCm 사전학습·AI-Hub 보강) | 실측 · 사양 |
| **쓰레기통** | 오픈형 정사각형 얇은 플라스틱 통 3개, **내경 `250 × 250 mm`, 높이 `380 mm`**(내측 반폭 `125 mm`) | 확정 치수 |
| **AprilTag 마커** | `36h11`, 흑색 `8×8` 영역 **`160 × 160 mm`** + 사방 `20 mm` 흰 여백 + 하단 대형 제목(`PET` / `CAN` / `OTHER`), 재단 카드 **`200.0 × 240.0 mm`**. `ID 0 = PET`, `ID 1 = CAN`, `ID 2 = OTHER`. 마커 중심은 림 아래 `120 mm`, 입구 중심까지 수평 오프셋 `125 mm` | 인쇄 자산 확정 |
| **시편 · 키트 기준** | 대표 3종: 최대 길이 `≤ 80–100 mm`, 폭 `50–70 mm`, 질량 `10–30 g`, `k_max ≤ 0.30 /m` 경량 소형품 권장. 확장 물성 인지 검증 키트(빈 용기·건조 투척 시편 **`12`종**, `≤ 106 mm` 행정 안전): 정상·찌그러진 `250 mL` 캔, 두꺼운/얇은 `500 mL` PET(밀봉·캡 제거·압착), 허리 있는 `500–600 mL` PET, 구긴 종이공(`6–10 cm`) `2`종, 건조 스펀지, 빈 종이컵/접힌 `10 cm` 상자 | 권장 · 확정 |

### 1.3 핵심 기능 UR → SR → 검증 추적표 (Traceability Matrix)

| ID | 핵심 기능 | UR (사용자 관점 필요 기능) | SR (시스템 정량적 · 기술적 충족 조건) | 연계 REQ / 검증 ID |
|---|---|---|---|---|
| `UR-01` | 통 위치 이동·교환 자동 대응 | 심사위원이 쓰레기통을 옮기거나 맞바꿔도 별도 교시 없이 새 위치를 인식한다. | 빈손 `1–3`시점 스캔, 최외곽 검은 변 `≥ 70 px`, ID별 어느 한 유효 시점 `≥ 8/10`장 검출 시 MAD + SO(3) 융합, 정적 지도 오차 `p95 ≤ 15 mm`(최대 `≤ 20 mm`). 누락·상충·이동 감지 시 구 지도 전체 폐기 후 `HOLD` 처리한다. | `SPEC-200` / `REQ-MRK-004, 008–010` / → `PoC-MRK-01` |
| `UR-02` | 3종 분류 및 불명확 입력 보류 | 투입된 쓰레기를 3종으로 구분하고 모르는 물체는 잘못 던지지 않고 보류한다. | `YOLO11s-seg`(`640×640`) 추론 후 신뢰도·마진·`5`프레임 다수결·파지 폭(`≤ 106 mm`) 게이트 적용, OOD 보류 `≥ 95%`(`N ≥ 40`), 결측 묵시 대체 `0`건, 미인식 기본 클래스 폴백 `0`건. | `SPEC-300` / `REQ-VIS-001–008, 010` / → `PoC-VIS-01/02` |
| `UR-03` | 비전-로봇 좌표 정합 | 카메라로 본 위치와 실제 로봇 파지·투척 좌표가 일관되게 맞는다. | 시리얼 `341522302478`·`SHA256SUMS` 검증 통과 및 color 재투영 `< 0.5 px`(구 시리얼 `313522301601` 거부 `100%`). 작업대 `2`높이 독립 `20`점 TCP 접촉 `p95 ≤ 5 mm`(최대 `≤ 8 mm`), 회전 `p95 ≤ 0.3°`(최대 `≤ 0.5°`) 완료 전 통합 비전 좌표 구동 금지. | `SPEC-200` / `REQ-CAL-001, 002, 004, 005, 009` / → `PoC-CAL-01/02` |
| `UR-04` | 임의 연속 위치 정확 투척 | 통이 작업공간 내 어디에 놓여도 안전 한도 내에서 정확히 던져 넣는다. | 2차 압력항력 RK4 ODE(`dt ≤ 0.5–1 ms`, 기준 6속도 오차 `≤ 1e-3 m/s`·`≤ 1 mm`), `W_throw ∩ W_verify` 온라인 재검사, 플랜지 선속도 `≤ 2.45 m/s`(`2500 mm/s` 안전 마진), 위상당 `1`회 능동 개방(중복 발행 `0`건). | `SPEC-400` / `REQ-PLN-005–007`, `REQ-ROB-001`, `REQ-GRP-005/006` / → `PoC-GRP-01`, `PoC-THR-01/02`, `PoC-SIM-01` |
| `UR-05` | 외부 센서 없는 성패 판정 | 별도 외부 센서 없이 로봇 손목 카메라만으로 입수·빗나감·오투입을 구분한다. | 동적 관측 IK(`\|c_i\| ≤ a − m(1 + h_c/D)`, 예 `h_c = 0.30 m, m = 10 mm` 시 `107.11 mm`) 기반 **예상 도착 `+1.0 s` 뒤 `0.5 s` 간격 `2`회** 정지 촬영 차분, `IN`/`WRONG_BIN`/`MISS`/`UNKNOWN` 상호 배타 판정, `UNKNOWN` 자동 재투척 `0`건. | `SPEC-300` / `REQ-VRF-004, 005, 007–010` / → `PoC-E2E-01` |
| `UR-06` | 팀원 안전 원격 관측·수집·조작 | 여러 팀원이 브라우저나 원격 PC에서 안전하게 관측·데이터 수집·클릭 투척·제어를 수행한다. | 단일 지령자(`robot_bridge`/`sort_motion`), 고정 PIN(`0600`)·`90 s` 임대·`30 s` ARM 감시·세대 펜싱·서버측 안전 한도·단일 작업 잠금(`_active_job_id`)·**우선 웹 STOP 요청(물리 비상정지와 별도)**, 직결망(`110.120.1.4`) FastDDS 화이트리스트 격리(UDP 노출 `0`건). | `SPEC-000`, `SPEC-100` / `REQ-SYS-006`, `REQ-ORC-008` / → `PoC-NET-01` |
| `UR-07` | 불규칙 시편 물성 인지 및 안전 릴리즈 분리 | 두께·형상이 다른 빈 용기·건조 시편을 압착·이탈 없이 파지하고 고속 개방으로 분리한다. | 원해상도 `mask_full` 단축 파지 정렬(`solidity` 기반 DT/PCA) + 탁상 능동 촉진(눌림 `c`, 능동 후퇴 재접촉 복원 `ρ`) + `10 mm` 저고도 무재명령 리프트 + 스윙 전 선가압 없는 **`FC16(275..283)` 단일 원자 개방**(부하 중 실기·`w(p)` 보정 완료 후 활성화). | `PLAN.md` 4.5, `SPEC-400` / → `PoC-GRP-01`, `PoC-PKG-01` |

> **문서-구현 클래스 스키마 정합성:** 저장소 `PLAN.md`와 `SPEC-300` v0.3은 초기 4클래스(`0: plastic`, `1: can`, `2: general`, `3: other` → 무조건 `HOLD`) 기준으로 작성되어 있다. 반면 `2026-12-24`–`2026-12-31` 실기 구현(인쇄 AprilTag 마커, 기본 모델 `yolo11s_seg_3class_pet_can_other`, 대시보드 `vision_worker.py`, `sort_perception`)은 **3클래스**(`0: pet`, `1: can`, `2: other` → 통 `ID 2` 유효 목적지)로 전환 완료되었다. 통합 E2E 착수 전 `SPEC-300` v0.4 정식 개정이 필요하다.

---

## STAGE 02. 설계 (System Architecture · 인터페이스 · TF Tree)

### 2.1 시스템 아키텍처 및 네트워크 · 배선 구성

```text
[목표 ROS 2 통합 아키텍처 — SPEC-000 / SPEC-010 schema v0.2]
  운영 UI / CLI ──▶ round_manager (sort_task)              [RunRound 액션 · 상태 머신 · trials.jsonl]
                      │
    ┌─────────────────┼──────────────────┬──────────────────┐
    ▼                 ▼                  ▼                  ▼
sort_perception   sort_motion      sim/mujoco_throw    sort_mocks
 (hand_eye,        (ode_solver,     (MJX 6-DOF DR,      (결정적 seed,
  bin_mapper,       policy_runner,   CEM→1-step PPO,     연속 배치,
  object_detector,  bias_adapter,    동결 모델 내보내기, 오류 주입)
  dynamic_verifier) single exec,     10–30회 편향 적응)
                    DRL gripper)
    │ /bins, /detections, /throw_result  │ /dsr01/* (유일 지령 경로)
    ▼                                    ▼
D455F (341522302478)              E0509 + RH-P12-RN(A) 상주 DRL

[현행 실기 운영 스택 — legionpc]
  팀원 브라우저 (LAN / Tailscale / HTTPS) ──▶ server.py (:8090, auth_lock) ──▶ VisionWorker (D455F 341522302478, 3class field_v4)
                                                │ (Unix sock 0600)
                                                ▼
  원격 PC (/e0509_remote/* 유니캐스트)   ──▶ robot_bridge.py (SingleThreadedExecutor)
                                                ├─▶ 대시보드 작업별 인증·잠금 ──▶ sort_task CLI ──▶ /dsr01/*
                                                └─▶ e0509_bringup (dsr01, DRCF_VER=2, 110.120.1.63:12345)
  벤치 착탄 검증 카메라 (오프라인 전용)   ──▶ USB 낙하 카메라 (MJPG 1280×720@30, /dev/video6 또는 /dev/video8)
```

| 연결 구간 | 프로토콜 / 물리 인터페이스 | 주소 · 파라미터 · 비고 |
|---|---|---|
| **E0509 제어기 ↔ `legionpc`** | 유선 이더넷 직결 (`enp129s0`) | PC `110.120.1.4/24` ↔ 제어기 `110.120.1.63:12345` (GW·DNS·기본경로 없음, FastDDS `interfaceWhiteList`로 외부 노출 차단) |
| **RH-P12-RN(A) ↔ E0509 플랜지** | RS-485 Modbus-RTU | `ID 1`, `57600 8N1`, 상주 DRL 단일 소유(287번 5워드 일괄 조회 선로 시간 `3.993 ms`; 단일 `FC16(275..283)` 9워드 `27 B / 4.69 ms`) |
| **D455F ↔ `legionpc`** | USB 3.2 | 시리얼 `341522302478`, `realsense-ros 4.58.4` / `pyrealsense2` (`1280×800@30` color, `1280×720@30` depth) |
| **낙하 카메라 ↔ `legionpc`** | USB (오프라인 검증 전용) | `Jieli 4c4a:4a55`, `MJPG 1280×720@30` (실측 `29.76–29.86 fps`), D455F 비충돌 |
| **팀원 PC ↔ `legionpc`** | LAN / Tailscale / HTTPS | LAN `192.168.204.91`, Tailscale `100.85.179.22`, FastDDS 유니캐스트 participant `0–11` (`fastdds_legionpc.xml`) |

**설계 불변 원칙:**
- **단일 지휘 · 단일 지령:** 라운드 결정은 `round_manager` 1곳, 로봇·그리퍼 지령 발행은 `sort_motion`(현행 대시보드 실행 경로에서는 `robot_bridge.py`의 작업별 인증·잠금 `_active_job_id` 하에 실행; 독립 CLI는 웹 ARM 해제·정지 잠금 없음·실행 중 작업 없음 조건에서 별도 구동)으로 제한한다.
- **단위 · 시각 규약:** 프로젝트 내부는 SI(`m`, `s`, `rad`, `quaternion (x, y, z, w)`)만 사용하며 Doosan `mm`/`deg`/Euler(ZYZ) 변환은 `sort_motion/motion_adapter.py` 1곳에서 수행한다. 모든 관측 `header.stamp`는 **영상 노출 시각**(`t_capture`)을 유지한다.
- **실기 · 시뮬레이션 데이터 분리:** 실기 `records/trials.jsonl`에는 관측값·명령값만 저장하며, 실측 불가능한 참값(`t_sep`, `t_rim_cross`, 참 `k`)은 `records/sim_trials.jsonl`에만 격리한다.

### 2.2 패키지 · 도구 구성 및 인터페이스 명세

| 모듈 / 패키지 | 구분 | 역할 | 현재 상태 |
|---|---|---|---|
| `src/e0509_bringup/` | ROS 2 패키지 (1/6) | Doosan E0509 ROS 2 Jazzy 드라이버 브링업(`dsr01`, `virtual`/`real`) | 구현 · 실기 검증 완료 |
| `src/sort_motion/` | ROS 2 패키지 (2/6) | 기구학·탄도·프로파일·계획(`evaluate_k_drag_envelope` 포함, `4cbc9a2`)·Stage A 보정·DRL/Modbus 코어(`FC16` 포함) 및 Doosan 어댑터 | 구현 · 테스트 완료 (`d264e90`·`4cbc9a2` 현장 PC 동기화·재빌드·재시험 대기) |
| `src/sort_perception/` | ROS 2 패키지 (3/6) | 보정 검증 로더·SI 기하·AprilTag `36h11`·표적 위치 추정·대시보드 비전 소스·`mask_geometry.py`·`physical_prior.py`(`4cbc9a2`) | 구현 · 테스트 완료 |
| `src/sort_task/` | ROS 2 패키지 (4/6) | 가드·기록·벤치 포즈·낙하 카메라·워크플로 및 `marker_can_throw` CLI (`can`/`pet`/`other`/`auto`) | 구현 · 테스트 완료 (`d264e90` 현장 PC 동기화·재빌드·재시험 대기) |
| `src/sort_interfaces/`, `src/sort_mocks/` | ROS 2 신규 2패키지 (5–6/6) | 계약 `v0.2` 인터페이스(`BinPose`, `BinMap`, `PolicyInput` 등), 오류 주입 mock | 명세 완료 (`SPEC-010`, `500`), 구현 대기 |
| `sim/mujoco_throw/` | 시뮬레이션 · RL 디렉터리 | MuJoCo(MJX) 6-DOF DR 환경, `CEM→1-step PPO` 잔차 RL, `10–30`회 이진 편향 적응기 | 명세 완료 (`SPEC-410`), 구현 대기 |
| `tools/handeye/` | 보정 도구 | D455F Eye-in-Hand 수집·보정(`collect.py`, `calibrate.py`, `camera_view.py`) | 구현 · `T_ee_cam` 산출 완료 |
| `tools/generate_markers.py`, `assets/markers/` | 마커 도구 | AprilTag `36h11` 인쇄용 SVG/PDF 생성(하단 `PET/CAN/OTHER` 확장) | 구현 완료 |
| `tools/yolo/` | 비전 학습 파이프라인 | TACO·AI-Hub·PBC SAM2.1-b·공통 배경 Copy-Paste·양방향 노출 증강·조명 급변 가드·평가 | 구현 · 3클래스 `field_v4` 반영 완료 |
| `tools/throw_bench/` | 투척 벤치 도구 | 그리퍼 속도(`01`), 스윙(`02`), 이동 릴리즈(`03`), `marker_can_throw.py` | 원본 보존 (`d264e90` 원자 개방 동기화 반영) |
| `tools/dashboard/` | 팀 웹 대시보드 | `robot_bridge.py`, `vision_worker.py`(`mask_*`·`physical_prior` 노출, `4cbc9a2`), `auth_lock.py`, `server.py`, `static/` | 구현 · 무구동/읽기 전용 검증 완료 (`63ba144`, `4cbc9a2`) |
| `tools/ros_remote/` | 원격 ROS 2 도구 | FastDDS 유니캐스트 XML 생성기, 원격 클라이언트 환경, `/e0509_remote/*` 표준 토픽 | 구현 · 실통신 검증 완료 |

| 구분 | 인터페이스명 (`SPEC-010` schema `v0.2` 및 현행 스택) | 용도 · 핵심 제약 |
|---|---|---|
| **Action (목표)** | `RunRound`, `ScanBins`, `Pick`, `Throw`, `Verify` | 라운드 전체 제어 및 단계 실행 (중복 `throw_id` 거부, 만료 `deadline` 실행 전 폐기) |
| **Service (목표)** | `PlanThrow`, `Stop` | 연속 좌표 탄도·사영 계획 산출, 소프트웨어 정지 요청 |
| **Topic (목표)** | `/bins`, `/detections`, `/throw_result`, `/heartbeat`, `/status` | `BinMap`(`first_capture` 기준 만료), 분류·OOD 결과, 판정, 생존 감시, `StepRecord` |
| **Topic (현행 원격)** | `/e0509_remote/{status,result,cmd_json,move_joint,stop}` | `dsr_msgs2` 빌드 없이 교차 PC 연동, 서버측 안전 한도·웹 `ARM` 상호배타 적용 |
| **HTTP (대시보드 분리배출)** | `POST /api/sort/{select,start}`, `GET /api/sort/select_preview/{sel_id}`, `GET /api/sort/artifact/{key}`, 루프백 `POST /api/internal/verify_sort_job` | 카메라 클릭 표적 투영(정지·하향 시점·FK–`posx ≤ 10 mm` 검증), 작업별 `SORT_DASHBOARD_JOB_TOKEN` 인증, `_active_job_id` 단독 잠금, 데드맨/10 s 워치독/하드 STOP, 고정 PIN `~/.config/final-project-dashboard/pin.txt`(`0600`) |
| **상태 머신 (`PLAN.md` 목표안, `PALPATE`는 `SPEC-100` 반영 대기)** | `IDLE → PRECHECK → SCAN_BINS → MAP_LOCKED → DETECT → PICK → PALPATE → GRASP_VERIFY → PLAN_THROW → THROW → VERIFY → PARK → IDLE` | 예외 종결 `HOLD` / `ERROR` 분리, `WRONG_BIN`·`UNKNOWN` 자동 재투척 금지 |

### 2.3 좌표계(TF Tree) 계층 구조 및 설계 원칙

```text
[base] (로봇 베이스 원점 · REP-103: +X 전방, +Y 좌측, +Z 상단)
 └─ [link_6] (E0509 플랜지 · Dynamic TF: T_base_ee(t_capture), 제어기 TCP 미설정 posx 기준)
     ├─ [tcp_grasp] (Static 오프셋: DEFAULT_TCP_Z_OFFSET_M = 0.1656 m, 캔 COM 참고 0.188 m)
     └─ [camera_color_optical_frame] (Static TF: T_ee_cam, cal/2026-12-21-handeye-341522302478)
         ├─ [camera_depth_optical_frame] (Static TF: T_color_depth — 실측 대기)
         └─ [marker_<id>] (Dynamic 관측: T_cam_marker, AprilTag 36h11 0.160 m, 코너 [2,3,0,1])
             └─ [bin_<id>_mouth] (Static 기하: T_marker_mouth, t=(0, +0.120, -0.125) m)
```

- **Static vs Dynamic 분리:** 고정 센서 오프셋(`T_ee_cam`, `T_color_depth`, `T_marker_mouth`)과 실시간 관절·마커 관측(`T_base_ee(t_capture)`, `T_cam_marker`)을 분리한다.
- **변환 표기 규약:** 모든 동차변환 `T_A_B`는 `B → A` 방향이다. `T_base_mouth = T_base_ee(t_capture) @ T_ee_cam @ T_cam_marker @ T_marker_mouth`.
- **확정 `T_ee_cam` (`PARK`, 19자세, 단위 `m`):** `t = [-0.021485, +0.043252, +0.036853]`, `q = [0.012451, 0.001276, 0.999903, -0.006057]` (OpenCV `calibrateHandEye` 5종 비교 중 보드 흩어짐 최소).
- **코너 및 전처리 정합:** OpenCV `DICT_APRILTAG_36h11` 코너는 `SOLVEPNP_IPPE_SQUARE` 호출 전 `[2, 3, 0, 1]`로 재배열한다. `640×640` letterbox 역변환은 color(`1280×800`) 상하 `120 px`, raw depth(`1280×720`) 상하 `140 px` 차이를 반영하며 AprilTag PnP와 마스크→depth 투영은 **원해상도** `1280×800`에서만 수행한다.

---

## STAGE 03. 의사결정 로그 (Decision Log / ADR)

| ADR | 날짜 | 관련 모듈 | 안건 | 최종 결정 (채택) | 폐기 · 보류 대안 및 사유 | 핵심 근거 | 상태 |
|---|---|---|---|---|---|---|---|
| `ADR-01` | `2026-12-19` | `sort_motion`, `tools/throw_bench` | 투척 제어 인터페이스 | **목표 주 경로:** `move_spline_joint(sync_type=1)` + 상주 DRL / **목표 폴백:** 동일 DRL 내 `amovesj` / **현행 벤치 구현:** `amovej` + 무지연 2루프 DRL | `speedl` · `servol` PC 실시간 스트리밍 폐기: 저속 벤치값만 검증되었고 지연·알람 위험 높음 | `speedl` `29 ms` · `servol` `100 ms`는 `0.031 m/s` 저속값; `servol_stream` 50 Hz `507.7 ms` 지연, 알람 `1216`/`3206`, 블로킹 `move_line` `0.405 s` 지연 | 채택 (벤치 `amovej` 검증) |
| `ADR-02` | `2026-12-19` | `sort_perception`, `sort_motion` | 릴리즈 기구 및 판정 센서 | RH-P12-RN(A) 능동 릴리즈 + 손목 D455F 단독 동적 `VERIFY` | 패시브 분할 컵(기본안 제외), IR 브레이크빔·외부 런타임 카메라 제외(USB 낙하 카메라는 개발 검증 한정) | 기구 단순화 및 임의 위치 배치 시 외부 센서 재배치 제약 제거 | 채택 |
| `ADR-03` | `2026-12-21` | `sort_motion`, `sim/mujoco_throw` | 목표 배치 · 탄도 · 학습 전략 | 임의 연속 좌표 `(x, y, z)` + 2차 압력항력 RK4 ODE + MuJoCo(MJX) 6-DOF DR 1-step 잔차 RL(`CEM→PPO`) + `10–30`회 전역 이진 편향 적응 | 고정 3슬롯 원호(`R=1.20 m`) + 오프라인 슬롯별 테이블, 시연 중 온라인 신경망 가중치 업데이트 폐기 | 심사위원 임의 이동·맞교환 시연 대응; 온라인 가중치 갱신은 소표본 편향 누적 위험으로 동결 정책+전역 편향으로 제한 | 채택 (구현 대기) |
| `ADR-04` | `2026-12-23`–`12-28` | `tools/yolo`, `models`, `tools/dashboard` | 분류 스키마 및 학습 데이터 전략 | **3클래스(`pet`/`can`/`other`) `YOLO11s-seg`** + TACO 유리병 95장 OOD 격리 + PBC SAM2.1-b + 공통 배경 Copy-Paste + 조명 급변 가드·양방향 노출 증강 기반 **`field_v4`**(`f756fc2`) | `ians-research/trashscan` v5 폐기(`waste 4,622 / botella 5` 단일화), `TrashNet` 폐기(QC `263/1,134`·육안 `13/20`), `field_v3` 보류(리플레이 과다로 과자봉지 `f103164` 미전환) | `field_v4`: `field_val 8/8 (100%)`, 밝기 반사실 `8/8 (100%)`, `combined_test Mask mAP50 0.7768`, `taco_test 0.4813`, `glass_only 6/47 (12.8%)` (구 `v2` `9/47 = 19.1%` 대비 감소, `v1`/`v2` 이력 보존) | 채택 (`SPEC-300` 개정 대기) |
| `ADR-05` | `2026-12-24`–`12-31` | `sort_motion`, `sort_task`, `tools/throw_bench` | 투척 궤적 · 손목 방향 · 그리퍼 릴리즈 분리 | 근중거리 `WHIP-C45-E5-76pct` · 원거리 `WHIP-LONG-Y`; PET `T6`에서 `J6=+90°`로 걸림 해소 관측(현행 `long` 프로필 기본값은 `−90°`, `c45`는 `+90°`); 스윙 전 선가압을 제거한 **단일 원자 `FC16(275..283)`** 개방(`d264e90`); 파지 깊이·대기 보강(CLI 수동 `135–260 mm`, 자동 `z_top + 110 mm` → `140–260 mm` 클램프, 대시보드 수동 `145–260 mm`, `220 mA` 이하 대기 `3.8 s`) | 언더핸드, `OH-PRO-3`, `WHIP-C45-E5` `100%`(알람 `9014`), `hold_lock`(`hold_pos + 2`), `P_START` `650 mA` 선가압(`write_current_checked` + `wait(0.22)` → `pet_t9` 이탈) 폐기 | `CAN` `300/300 mA` 지정 `2`회 입수 성공(1차 `12/26`, 2차 `12/28` 패키지 CLI); `PET` `T6` `J6=+90° + 280/550 mA` 걸림 해소 관측(입수 미확인); 정지 `FC16` `fw=15` ACK 통과; CLI 기본값은 `280/650 mA` 유지(부하 중 `FC16`·`pet_t10` 검증 대기) | 채택 (현장 동기화·재빌드·재시험 대기) |
| `ADR-06` | `2026-12-26`–`12-28` | `tools/dashboard`, `tools/ros_remote` | 팀 대시보드 · 클릭 투척 · 원격 통신 | FastDDS 유니캐스트(`0–11`) + `interfaceWhiteList` 격리; **단발 실행 + 1클릭 재실행**(무인 자동 루프 보류); 카메라 클릭 표적 투영; `--require-vision-verify` 대시보드 기본 켬; 고정 팀 PIN 영구 저장(`~/.config/final-project-dashboard/pin.txt`, `0600`) | Wi-Fi 멀티캐스트 의존 폐기, 대시보드 내 붉은 깊이 경고 바 제거(`depth` 수집 유지), 무인 연속 자동 루프 보류 | LAN `3.9 ms` / Tailscale `13.5 ms`, `110.120.1.4` UDP 소켓 `0`건, 클릭 투영 오차 `(0.00, 0.06) mm`, `11/11` 테스트 통과 | 채택 (실물 클릭 투척·웹 STOP 실구동 대기) |
| `ADR-07` | `2026-12-27` | `tools/throw_bench`, `sort_motion` | Reactive Grasp 도입 범위 | 현행 결함 선행 수정 + 그리퍼 상태 폐루프·마이크로 리프트(`A1`) + 정지 RGB 재관측(`B`) 우선 | 연속 비주얼 서보잉(`C`)·외부 프레임워크(GG-CNN / MIT ReactiveGrasp / MoveIt Servo) 보류·제외 | D455F `Min-Z 520 mm` 하강 맹목 구간(`d=250 mm`→`Z_cam=213.5 mm`), `servol` `100 ms` 지연, non-FTS 제약 | 검토 완료 (`ADR-09`로 구체화) |
| `ADR-08` | `2026-12-28` | `src/sort_{motion,perception,task}` | ROS 2 패키지 분리 전략 | **단계적 비순환 분리(C안):** `sort_motion` → `sort_perception` → `sort_task` (`15144c9`), Doosan 단위 변환을 `sort_motion/motion_adapter.py` 단일 지점으로 고정, `tools/throw_bench/` 원본 보존 | 5개 패키지·IDL 일괄 생성(A안) 및 단일 모듈형(B안) 폐기 | `SPEC-000` 권한 단일화 경계를 유지하면서 동작 보존 추출과 결함 수정을 분리 검증 가능(`colcon test 17/17`) | 채택 (구현 완료) |
| `ADR-09` | `2026-12-30`–`12-31` | `PLAN.md`, `TODOs.md` | 불규칙 시편 물성 인지 및 시편 범위 | 비전 `mask_full` 단축 파지 정렬 + **RH-P12 탁상 능동 촉진(쪼물딱: 2단 눌림 `c` + 능동 후퇴·동일 방향 재접촉 복원 `ρ`)** + `10 mm` 저고도 무재명령 리프트 + 6종 원형 규칙표; **빈 용기·건조 시편 `12`종 한정** | `1181:1` 비역구동 감속기에서 `Goal_Current` 단순 하향, 소표본 연속 회귀(Ridge/GBDT), `1.5 L` 대형 병, 비닐/평면 종이, **액체 잔류·젖은 시편 및 팔 관절 토크 차분 검사**(`d3c6969`) 제외 | Mode 5 전류는 힘 센서가 아닌 상한값이므로 변위·복원 히스테리시스(`c`, `ρ`)가 핵심 관측치이며, 소표본 과적합 방지 및 건조·투척 가능 대상 집중 | 채택 (Step 1 오프라인 비전 모듈 완료 `4cbc9a2` / Step 0·실기 대기) |
| `ADR-10` | `2026-12-31` | `sort_perception`, `sort_motion`, `tools/dashboard` | 투척용 물리 속성(`k_drag`) 사전 추정 구조 | 문헌·규격 물성표(`MATERIAL_PRIORS`, 코시 `A_mean = S_convex/4`) + 비전 `other` 세부 유형 분류 + 촉진 보완(`c, ρ`, 밀봉 공기 스프링·`w_touch` 복원)으로 `k_drag [lo, nom, hi]` 및 `250 mm` 착지 포락선(`NEEDS_PALPATION`) 산출(`4cbc9a2`) | RGB 단독 질량 정밀 역산, `k_hi` 미도달 시 촉진 없이 즉시 탈락 처리 폐기 | 알루미늄 캔은 크기만으로 `k ≈ 0.30 /m` 좁힘 가능하나 PET·`other`는 벽두께·밀도 편차가 커 촉진 전 포락선 판정(`NEEDS_PALPATION`)으로 분리 필요 | 채택 (오프라인 검증 완료, `workflows.py` 연동 대기) |

---

## STAGE 04. 기술 검증 (PoC 일지 · 모델 변천 · V&V · 트러블슈팅)

### 4.1 작업 타임라인 (PoC 일지: 2026-12-14 – 2026-12-31)

| 날짜 | 실행 환경 | 주요 작업 및 PoC 내용 | 핵심 정량 결과 / 산출물 |
|---|---|---|---|
| `2026-12-14` | `legionpc` · 개발 환경 | `e0509_bringup` 구성, 직결망(`110.120.1.63:12345`), D455F `341522302478` 활성 스트림·지연 실측 | Color `1280×800@30`, Depth `1280×720@30`; `MoveLine` async ack `46.1 ms`·정착 `2.78 s`, `servol_stream` 50 Hz `507.7 ms` |
| `2026-12-19` | 개발 환경 | 주제 확정, 쓰레기통(`250×250×380 mm`) 실측 반영 `PLAN.md`, AprilTag `36h11` 인쇄 마커 생성 | `PLAN.md`, `tools/generate_markers.py`, `assets/markers/apriltag_36h11_id0_1_2_a4.pdf` |
| `2026-12-21` | `legionpc` · 개발 환경 | D455F Eye-in-Hand `T_ee_cam` 산출(19자세 `PARK`), `SPEC-000`–`500` 연속 위치·MJX 잔차 RL 개편, 2클래스 YOLO 베이스라인 | 재투영 `0.36 px`(최대 `0.42 px`), 보드 흩어짐 `0.72 mm`/`0.19°`; 2클래스 `test Box mAP50 0.9632` |
| `2026-12-23` | `home` PC WSL2 | RX 6700 XT ROCm 환경 구축, TACO 4클래스 사전학습 및 AI-Hub `71362` `VS_1`(`2,085`장 병합) 파인튜닝, 투척 벤치 3단계 스크립트 작성 | TACO `test Mask mAP50 0.3315` (`96/100` ep); TACO+AI-Hub `test 0.5188`, 동일 TACO `test 140`장 `0.3315 → 0.4112` (`60/60` ep) |
| `2026-12-24` | `legionpc` | RH-P12 개방 속도 벤치, 오버핸드 투척 1–6차 실기 시험, AprilTag 하단 제목(`PET/CAN/OTHER`) 확장 | `650 mA 600 pulse/s` vs `300 mA 218 pulse/s`; 6차 `WHIP-C45-E5-76pct` `v_flange 2.434 m/s`, `v_tcp 3.382 m/s`, 검은 육각기둥 투척 성공 확정 |
| `2026-12-26` | `legionpc` · `academypc` | 팀 웹 대시보드·교차 PC ROS 2 유니캐스트 게이트웨이 구축; 3클래스 `v1`/`field_v2` 파인튜닝; `marker_can_throw.py` `CAN` 1–4차 실기 투척 | `110.120.1.4` UDP 바인딩 `0`건, LAN `3.9 ms` / Tailscale `13.5 ms`; `field_v2` `field_val 7/7`, 라이브 `5.7 ms`; **4차 `300/300 mA` 지정(`299 mA`), `R = 1.355 m`, `#132` 통 정중앙 입수 성공** (`4ca2913`) |
| `2026-12-27` | 개발 환경 | Reactive Grasp 타당성 검토 및 `marker_can_throw.py` 결함 정밀 감사 | 벤치 코드 결함 4건 + 스키마 불일치 1건 식별 |
| `2026-12-28 (오전)` | `legionpc` · 개발 환경 | 기능 단위 ROS 2 패키지 3종 분리(`15144c9`) 및 패키지 CLI `ros2 run sort_task marker_can_throw` `CAN` 실물 투척 | `colcon build 2.41 s`, `colcon test 17/17`; `CAN ID 1` `R = 1.4501 m`, `reproj 0.042 px`, `300/300 mA`, `drl_lag 29.8 ms`, `#131–#134` 입구 진입 **현장 성공 확정** |
| `2026-12-28 (오후 1)` | `legionpc` · 개발 환경 | 구겨진 투명 PET(`#23–#25`) 반영 `field_v4` 파인튜닝(`f756fc2`) 및 대시보드 분리배출 실행·카메라 클릭 투척·고정 PIN 영구 저장(`63ba144`) | `field_v4` `field_val 8/8`, 밝기 반사실 `8/8`, `glass_only 6/47`; 대시보드 `11/11`·`colcon test 18/18`, 클릭 투영 오차 `0.06 mm`, PIN `0600` 영구 유지 |
| `2026-12-28 (오후 2)` | `legionpc` | `PET (ID 0, R=1.571 m)` `1–9`차 시행 및 정지 `FC16(275..283)` 단일 원자 패킷 ACK 검증 | `T6`(`J6=+90° + 280/550 mA`) 걸림 해소 확정; `T7` 약 `10 cm` 부족; `T8` `drl_lag 70.1 ms` 수직 낙하; 정지 `FC16` `fw=15` `fc16_ok=1`(`250→650 mA`); `T9` `P_START` `650 mA` 선가압 이탈 확정 |
| `2026-12-28 (오후 3)` | 개발 환경 | 불규칙 PET·일반쓰레기 물성 인지 타당성·선가압·탄도 감사 | `drl.py` 선가압 상한 노출 약 `0.64–0.74 s` 추정, `read_words(284,8)` 약 `0.92 s` 간격; `R=1.571 m` 기준 `k=0.35 /m` 해 존재(`vs=0.7302`) vs `k=0.90 /m` 최대 설정 `167 mm` 부족 → 초고항력 품목 제외 근거 확정 |
| `2026-12-30` | 개발 환경 | 비전 `mask_full` + 그리퍼 능동 촉진(쪼물딱) 물성 인지 계획 반영(`0c2a609`) | `PLAN.md` 4.5절 및 `TODOs.md` Phase 3.5(Step 0–2) 추가 |
| `2026-12-31` | 개발 환경 | `FC16(275..283)` 단일 패킷 원자 릴리즈 분리·심도/저전류 파지 반영(`d264e90`); 액체 잔류·젖은 시편·팔 토크 차분 검사 제외(`d3c6969`) | CLI 수동 `grasp_z_override` `135–260 mm`, 자동 `z_top + 110 mm` → `140–260 mm` 클램프, 대시보드 수동 `145–260 mm`, `220 mA` 이하 대기 `3.8 s`; 단위 테스트 `43/43` 통과(현장 PC 동기화·재빌드·재시험 대기); 건조 시편 `12`종 키트 확정 |
| `2026-12-31 (후속)` | GCE · `home` PC WSL2 | `mask_geometry.py`·`physical_prior.py`·`evaluate_k_drag_envelope`·대시보드 스칼라 연동 구현 및 보정(`4cbc9a2`), 중간발표 샘플 PDF 추가(`3b00cc5`) | GCE 5개 스위트 `55 passed`, D455F 8장 ONNX(`can 5/5 OK`, 유캡 `pet 10/10`, `pet 12/12 NEEDS_PALPATION`); `home` PC ROCm `val 332`장 1–3차 `in_mask 100%`·비-`pet` 캡 `0%`·`other` 5유형 분포 확인 ([상세 기록](../records/bench/vision-material-prior-and-palpation-design-2026-12-31.md)) |

### 4.2 모델 성능 변천 요약 (`YOLO11s-seg` / 베이스라인)

| 모델 (`models/` · `runs/`) | 스키마 | 평가 집합 (규모) | Box `mAP50` / `50-95` | Mask `mAP50` / `50-95` | 비고 |
|---|---|---|---:|---:|---|
| `plastic_can_baseline` | 2class detect | PBC `test` | `0.9632` / `0.8317` | — (detect) | 초기 파이프라인 검증용 (`legionpc`, `100` ep) |
| `yolo11s_seg_4class_taco` | 4class seg (구) | TACO `taco4` `test` (`140`장) | `0.3290` / `0.2574` | `0.3315` / `0.2383` | `home` PC ROCm `96/100` ep 조기 종료(최고 Ep76) |
| `yolo11s_seg_4class_taco_aihub` | 4class seg (구) | TACO+AI-Hub `test` (`331`장) | `0.5133` / `0.4488` | `0.5188` / `0.4287` | 동일 TACO `test 140`장 `Mask 0.3315 → 0.4112` (라이브 `8.8 ms`) |
| `waste_3class_seg_v1` (`5746ce1`) | 3class seg | 통합 `test` (`750`장: PBC `540` + TACO `210`) | `0.7973` / `0.7228` | `0.7957` / `0.7037` | `legionpc` `80` ep; TACO 단독 `Mask 0.5329`, 단독 `5.2 ms` / 라이브 `5.9 ms` |
| `field_v2` (`8382492`, 이전 2단계) | 3class seg (구 기본) | 통합 `test` (`750`장) / `12/26` `field_val` (`7`장) | `0.7908` / `0.7115` (`field_val` `1.0000` / `1.0000`) | `0.7837` / `0.6923` (`field_val` `1.0000` / `0.9814`) | `12/26` `7`장 기준 `7/7`(신규 `12/28` `8`장 재평가 시 `7/8`), 라이브 `5.7 ms`, `glass_only 9/47 (19.1%)` |
| **`yolo11s_seg_3class_pet_can_other` (`field_v4`, `f756fc2`)** | **3class seg (현재 기본)** | 통합 `test` (`750`장) / `field_val` (`8`장) | `0.7785` / `0.7031` (`field_val` `1.0000` / `1.0000`) | `0.7768` / `0.6874` (`field_val` `1.0000` / `0.9590`) | `field_val` **`8/8 (100%)`**, 밝기 반사실 **`8/8 (100%)`**, `pbc_test Mask 0.9621 / 0.9042`, `taco_test Mask 0.4813 / 0.3615`, `glass_only` **`6/47 (12.8%)`**, ONNX 통과 (단일 라이브 점검 `infer_ms = 12.4`, `cuda:0`) |

### 4.3 요구사항 검증(V&V) 시험 매트릭스

공식 명세(`specs/README.md`)의 시험 케이스 ID 체계는 `TC-<영역>-<REQ번호>-<순번>`이다. 공식 `TC-*` ID는 관련 요구사항 추적용이며, 판정은 해당 `PoC-*` 범위에 한정한다(**PASS · PARTIAL · PENDING**).

| 검증 ID (연계 REQ / 공식 TC) | 검증 항목 및 시험 조건 | 통과 기준 (Pass) | 실측 결과 | 판정 / 증빙 |
|---|---|---|---|---|
| `PoC-CAL-01` (`REQ-CAL-001, 004, 005` / `TC-CAL-001-01`) | D455F `341522302478` Eye-in-Hand 19자세 `PARK` 산출 | color 재투영 `< 0.5 px`, 전체 보정 자산 + `SHA256SUMS` 완성 | color 재투영 `0.36 px`(최대 `0.42 px`), 보드 흩어짐 `0.72 mm`/`0.19°`. depth·`20`점 접촉 자산 미완료 | **PARTIAL (`T_ee_cam` PASS / 전체 미완료)** / `cal/2026-12-21-handeye-341522302478/` |
| `PoC-CAL-02` (`REQ-CAL-002, 009` / `TC-CAL-009-01`) | `20`점 TCP 접촉·연속 다지점 정적 표적·depth 보정(`depth_camera.json`, `T_color_depth.json`, 활성 `Min-Z`) | 접촉 `p95 ≤ 5 mm`, 회전 `p95 ≤ 0.3°`, 정적 지도 `p95 ≤ 15 mm` | 미실행(`validation.md` 미작성). 비전 좌표 로봇 구동 전 필수 게이트 | **PENDING** |
| `PoC-MRK-01` (`REQ-MRK-001–004, 008–010` / `TC-MRK-004-01`) | AprilTag `36h11` 10프레임 융합 및 입구 재투영(코너 `[2,3,0,1]`) | `≥ 8/10`장, 검은 변 `≥ 70 px`, `apriltag_ros` 동치, `T_marker_mouth_id{0,1,2}.json` 동결 | `12/26` `ID 1` `reproj 0.070–0.146 px`; `12/28` `ID 1` `reproj 0.042 px, min_edge_px 42.3 px, pos_spread_mean 0.59 mm`; `12/28` `ID 0` `reproj 0.12 px, pos_spread_max 2.6 mm`. `min_edge_px < 70 px`, `apriltag_ros` 동치·ID별 JSON 미완료 | **PARTIAL** / `4ca2913`, `15144c9` (현장 PC 로그) |
| `PoC-VIS-01` (`REQ-VIS-001, 008` / `TC-VIS-001-01`) | 3클래스 `YOLO11s-seg` `field_v4` 무결성·성능·밝기 반사실·ONNX 검증 | 분할 검사 통과, 현장·반사실 정분류, ONNX 유한값 통과 | `field_val 8/8 (100%)`, 밝기 반사실 `8/8 (100%)`, `combined_test Mask mAP50 0.7768`, `taco_test 0.4813`, ONNX `[1,39,8400]`/`[1,32,160,160]` 통과 | **3클래스 모델·ONNX PoC PASS / 4클래스 `TC-VIS-001-01` 및 역변환 검증 PENDING** / `models/yolo11s_seg_3class_pet_can_other/{eval_field_v4_compare.json,eval_breakdown.json}` |
| `PoC-VIS-02` (`REQ-VIS-002, 003` / `TC-VIS-002-01`) | 격리 유리병 OOD 음성 대조(`95`장) 및 시스템 OOD 보류율(`thresholds-v1.yaml`) | OOD 보류 `≥ 95%`(`N ≥ 40`), 임계값·5프레임 다수결 동결 | `field_v4` `glass_only test` `6/47 (12.8%)` `pet ≥ 0.75` 오검출(`val 0/12`, `glass_other` `glass_only 0/19`). `thresholds-v1.yaml` 미동결로 시스템 보류율 미측정 | **음성 대조 미충족 / 시스템 보류율 PENDING** / `eval_breakdown.json` |
| `PoC-GRP-01` (`REQ-GRP-005, 006` / `TC-GRP-005-01`) | RH-P12 개방 속도·정지 `FC16(275..283)` ACK·원자 개방 분리(`d264e90`)·파지 게이트 | 부하 중 정상 개방·압착 이탈 `0`건, `w(p)`/`z(p)` 보정, `vision_ok` 차단 | `650 mA 600 pulse/s` 계측 PASS; 정지 `FC16(275..283)` `fw=15` `fc16_ok=1` (`250→650 mA`) PASS(현장 PC 프로브); 대시보드 `--require-vision-verify` 기본 켬; `d264e90` 단위 테스트 PASS(CLI 기본값 `280/650 mA`, `require_vision=False`). `legionpc` 동기화·재빌드·부하 중 `FC16`·`w(p)`/`z(p)` 실측 미완료 | **PARTIAL (정지 ACK·단위 테스트 PASS / 부하 중 실기·보정 PENDING)** / `d264e90` |
| `PoC-THR-01` (`REQ-ROB-001, 004` / `TC-ROB-001-01`) | 오버핸드 `WHIP-C45-E5-76pct` 실기 고속 투척(`12/24` 6차) | `v_flange < 2.50 m/s`, 무알람 `(1,1,2007)`, 실물 성공 | `v_flange 2.434 m/s`, `v_tcp 3.382 m/s`, `alarm (1,1,2007)`, 검은 육각기둥 투척 성공 | **벤치 `amovej` 단발 PASS / `TC-ROB-001-01` 미검증** / `records/bench/e0509-overhand-throw-and-marker-ballistics-2026-12-24.md` |
| `PoC-THR-02` (`REQ-PLN-005–007` / 탄도 회귀는 `PoC-SIM-01` 참조) | 마커 계측 → `WHIP-LONG-Y` `CAN` / `PET` 실물 투척·반복률·자동 `VERIFY` | 통 입수 증빙 및 `5–10`회 반복률·자동 판정 | **`CAN` `2`회 입수 PASS**(`12/26 R=1.355 m #132`, `12/28` 패키지 CLI `R=1.4501 m #131–#134`, `300/300 mA`; `15144c9` 검증 요약, 원본 로그 현장 PC 보관). **`PET` `1–9`차:** `T6`에서 `J6=+90°` 걸림 해소 관측, 미입수(`T9` 선가압 이탈). `pet_t10`·반복률·자동 `VERIFY` 미완료 | **CAN 패키지 CLI 실기 검증 완료(`15144c9`) / PET·반복·자동 VERIFY PENDING** |
| `PoC-NET-01` (`REQ-SYS-006`, `REQ-ORC-008` / `TC-ORC-008-01` 별도 검증) | 팀 웹 대시보드(클릭 투척·고정 PIN)·교차 PC ROS 2 유니캐스트 통신 | 단위 테스트, 직결망 UDP 노출 `0`건, 투영 정합, 원격 응답 | `test_dashboard.py` `11/11`, `colcon test` `18/18`, `110.120.1.4` UDP `0`건, LAN `3.9 ms`/Tailscale `13.5 ms`, 클릭 투영 오차 `0.06 mm`, PIN `0600` 영구 유지 (실물 클릭 투척·웹 STOP 지연 미측정) | **PARTIAL (무구동·읽기 전용 PASS / 실구동 PENDING)** / `63ba144` |
| `PoC-PKG-01` (`REQ-SYS-002, 003` / `TC-SYS-002-01` 별도 검증) | 기능 단위 ROS 2 패키지 분리(`e0509_bringup` + `sort_*`) 및 `colcon build`/`test` | `6`개 패키지 구현, 비순환 의존, 단일 변환 경계 | `4/6` 패키지 완료(`15144c9`: `colcon build 2.41 s`, `17/17`; `63ba144`: `18/18`). `d264e90` 현장 PC 동기화·재빌드·재시험 및 `sort_interfaces`·`sort_mocks` 대기 | **PARTIAL (`4/6` 완료 / `d264e90` 동기화·재빌드·재시험·`2/6` PENDING)** |
| `PoC-SIM-01` (`REQ-PLN-005`, `REQ-SIM-001–004`, `REQ-POL-001–003` / `TC-SIM-001-01`) | 2차 항력 RK4 ODE 6속도 회귀 · MuJoCo MJX 6-DOF DR · `CEM→PPO` 잔차 정책 | 속도 오차 `≤ 1e-3 m/s`, 위치 오차 `≤ 1 mm`, 학습–배포 차 `≤ 1e-4` | `sort_motion.core.ballistics` RK4 ODE `6`개 기준 속도 회귀 통과(`test_sort_motion.py`, 최대 오차 `< 4.21×10⁻⁶ m/s`). 위치 오차·전체 도달성 판정·MJX·잔차 정책·배포 동치 미구현·미검증 | **PARTIAL (RK4 ODE 6속도 회귀 PASS / MJX·잔차 정책·배포 동치 PENDING)** (`SPEC-400`, `410`) |
| `PoC-E2E-01` (`REQ-VRF-004, 005, 007–010`, `REQ-ADP-001–003`, `REQ-REC-003–007` / `TC-VRF-007-01`) | 3통 임의 이동·6순열 맞교환 · 동적 `VERIFY` · `10–30`회 편향 적응 통합 E2E | 판정률·성공률·`WRONG_BIN`·결측 구간 집계 | 미구현 · 미검증 | **PENDING** (`SPEC-300`, `410`, `500`) |
| `PoC-MAT-01` (`UR-07`, `PLAN.md` 4.5) | 비전 `mask_geometry` · `physical_prior` · `evaluate_k_drag_envelope` 오프라인 및 대규모 검증 | `in_mask 100%`, 비-`pet` 캡 오탐 제거, 단위·현장·`val` 회귀 없음 | GCE `55/55`·D455F 8장 ONNX(`can 5/5 OK`, 유캡 `pet 10/10`, `pet 12/12 NEEDS_PALPATION`); `home` PC ROCm `val 332`장(`433` GT/`324` 예측) `in_mask 100%`, `can`/`other` `cap 0%`, `other` 5유형 분포, 예외 `0`건 (`24.79 s`). `workflows.py` 연동·실기 촉진 미진행 | **PARTIAL (오프라인 모듈 PASS / `workflows.py`·실기 PENDING)** / `4cbc9a2`, [상세 기록](../records/bench/vision-material-prior-and-palpation-design-2026-12-31.md) |

### 4.4 트러블슈팅 4단계 루프 (현상 → 원인 분석 → 해결 → 수치 개선)

| ID | 현상 | 로그 · 원인 분석 | 해결 조치 | 수치 개선 · 결과 |
|---|---|---|---|---|
| `TS-01` | `WHIP-C45-E5` `100%` 안전 정지 `alarm (2, 2, 9014)` 및 3차 `76%` 속도 가드 차단 | 제어기 TCP 미설정 상태에서 `global-normal` 플랜지 한도 `2500.000 mm/s`를 `100%`에서 `2504.453 mm/s`로 초과; `12/26` 3차 `76%`도 `2.488 m/s`로 `2.45 m/s` 가드 도달 | `WHIP-C45-E5` `vel_scale ≤ 0.76` 상한·`2.45 m/s` 가드 유지 + `CONTROL_RESET_SAFET_STOP(2)` 복구, 원거리는 `WHIP-LONG-Y` 전환 | `WHIP-C45-E5-76pct` `2.421–2.434 m/s`, `WHIP-LONG-Y` `1.636–2.356 m/s`, 알람 `0`건 `(1, 1, 2007)` |
| `TS-02` | 고속 개방 전류 설정 누락(`250 mA` 잔류) 및 `100 ms` 트리거 지연 | RS-485 반이중 연속 송신 충돌로 `cur_frame` 누락 및 DRL Loop 1 내 `check_motion()` 지연 | `12/24` 당시 조치: `amovej` 전 전류 확정, 무지연 2루프, 트리거 시 단일 프레임 송신, RX 드레인 (`d264e90`에서 스윙 전 개방 전류 설정을 제거하고 트리거 시 `FC16`으로 통합) | 전류 누락 해소, 최종 위치 `0–1 pulse` 정상 개방 |
| `TS-03` | 캔 파지 충돌(`SAFE_STOP 9011`), 스윙 중 낙하, `pet_t9` 이탈 | 높이 가정(`122 mm`) 과대·빈 파지 후 재하강, `hold_lock`(`hold_pos + 2`) 유지력 저하, **`P_START` `650 mA` 선가압(`Goal_Position=680` 유지)** 압착 이탈 | `NOMINAL 105 mm`, 재하강 차단, `hold_lock` 제거, `CAN` `300/300 mA` 지정 및 `d264e90` 원자 `FC16` 분리 | `CAN` `2`회 입수 성공(`R=1.355 m`, `1.4501 m`); `d264e90` 실기 검증 대기 |
| `TS-04` | `home` PC ROCm 학습 크래시 및 AI-Hub `71362` 라벨 붕괴 | TheRock nightly Triton `ConvertWarpPipeline` 실패; `IMAGE_INFO["HEIGHT"]` 문자열 오판 및 `Nx2` 폴리곤 | `TORCH_DISABLE_NATIVE_JIT=1`, `TORCH_DISABLE_NATIVE_AOT=1`; `IMAGE_HEIGHT` 우선 파싱, `BOX` 혼재 제외, 버스트 중복 제거 | TACO `96/100` ep·TACO+AI-Hub `60/60` ep 완주; 드라이런 `113/113`, 누수 `0/0` |
| `TS-05` | 4클래스 모델 현장 오분류·겹침(`plastic`/`other` gap `0.073`, 과자봉지 미검출) | 4클래스 도메인 괴리, 배경 편향, 실물 캔 탑뷰 부족 | 3클래스 전환 + PBC SAM2.1-b + 공통 배경 Copy-Paste(`897`장) + 현장 파인튜닝 | `v1` `combined_test Mask 0.7957` (`5.2/5.9 ms`); `field_v2` `field_val 7/7`, 라이브 `5.7 ms` |
| `TS-06` | 교차 PC ROS 2 토픽 미수신 및 로봇 직결망 노출 | 사내 Wi-Fi UDP 멀티캐스트 차단, 기본 `ROS_STATIC_PEERS` participant `0–3` 한계, `110.120.1.4` 바인딩 | `fastdds_legionpc.xml` 유니캐스트(`0–11`) + `UDPv4 interfaceWhiteList` 격리 | LAN `3.9 ms` / Tailscale `13.5 ms` 복구, `110.120.1.4` UDP `0`건 |
| `TS-07` | OpenCV `4.6.0` 크래시(`exit 139`) 및 마커 입구 변환 전치 오류 | `DetectorParameters()` 직접 호출 세그폴트, `marker_to_mouth_T` 회전 전치 | `ArucoDetector` 분기(`DetectorParameters_create()`), 전치 수정 및 단위 테스트 | `10/10` 프레임 무오류 융합, `reproj 0.042–0.146 px` |
| `TS-08` | `12/28` 구겨진 투명 PET(`#25 f25747`)를 `field_v2`가 `other 0.8633`으로 오분류 | `12/26` 어두운 비닐 과적합 및 `12/28` 조명 `1.54×` 상승(밝기-클래스 공변량) | 조명 급변 가드(`median diff > 18.0` 폴백) + 양방향 노출 증강 + `wb_paste` 50/50 밝기 정합(`field_v4`, `f756fc2`) | `field_val 8/8 (100%)`(`f103164 other 0.9233`, `f25747 pet 0.8754`), 밝기 반사실 `8/8`, `taco_test 0.4813`, `glass_only 6/47 (12.8%)` |
| `TS-09` | `12/28` `PET` `1–9`차 릴리즈 걸림·수직 낙하(`drl_lag 70.1–90.2 ms`)·`P_START` 이탈 | `J6=-90°`에서 굵은 어깨부 턱 걸림, `vel_scale` 상승 시 지연으로 하향 방출(`elev -20.8°`부터 `-43.1°`), `drl.py`의 `amovej` 전 `650 mA` 선가압(`T9` 현장 확정) | `T6`에서 `J6=+90°`로 걸림 해소 관측(현행 `long` 기본값 `−90°`, `c45` `+90°`), 정지 `FC16(275..283)` ACK 검증, `d264e90` 원자 `FC16` 분리 + CLI 수동 `135–260 mm`·자동 `z_top + 110 mm`(`140–260 mm` 클램프)·대시보드 수동 `145–260 mm` + `220 mA` 이하 대기 `3.8 s` | `T6` 걸림 해소 관측(PET 입수 미확인); 정지 `FC16` `250→650 mA` `fc16_ok=1`; `d264e90` 단위 테스트 `43/43` 통과(실기 `pet_t10` 대기) |
| `TS-10` | `mask_geometry`·`physical_prior` 검증 중 인쇄 캔 오분류, CPU 경합(`83.2 ms`), `home` PC 1차 `in_mask` 이탈·비-`pet` 캡 오탐·`wrinkle` 과민, PET `R=1.35 m` `OUT_OF_ENVELOPE` 조기 탈락 | 캔 인쇄 로고의 높은 Sobel 기울기, 전체 프레임 `1280×800` 연산, `RETR_EXTERNAL` 구멍·반올림 경계, 비-`pet` 캡 미억제, `WRINKLE_HIGH_THRESH=0.22` 과민, `worst_case_reachable`(`k_hi`)로 `needs_palpation_narrowing` 제한 | 캔 `solidity` 단독 판정, ROI 크롭(`pad=10`), `safe_fg` 내부 재검증, `cap_blob_hint` `pet` 전용+`0.60`, `WRINKLE_HIGH_THRESH=0.50`, `plan_nom.feasible` 시 `NEEDS_PALPATION` 분기(`4cbc9a2`) | 지연 `83.2→24.46 ms`, `in_mask 323/324→324/324 (100%)`, `can`/`other` 캡 오탐 `33.6–50.7%→0%`, `other` `COMPACT/CRUMPLED` 균형화(`52.8%/47.2%`), PET `12/12 NEEDS_PALPATION`, `55/55` 통과 |

### 4.5 잔여 과제 및 리스크 관리 (Next Steps)

- [ ] **`d264e90` 현장 PC 동기화 및 `PET` 실기 검증:** `legionpc` 동기화·재빌드·`colcon test`, 부하 중 `FC16(275..283)` 개방 검증 및 `pet_t10` 실물 투척, `WHIP-LONG-Y` / `WHIP-C45-E5` 반복 `5–10`회 성공률·`drl_lag` 지터 저감 확인
- [ ] **문서 · 스키마 정합화:** `SPEC-300` v0.4 3클래스(`pet/can/other`) 정식 통일 및 실측 `thresholds-v1.yaml` · 5프레임 다수결 동결(유리병 `glass_only 6/47 = 12.8%` 오검출 대응 및 전체 OOD 보류율 측정 포함)
- [ ] **Hand-Eye 잔여 보정 완료:** `cal/2026-12-21-handeye-341522302478/` 내 `depth_camera.json`, `T_color_depth.json`, 활성 `Min-Z`, 작업대 2높이 `20`점 TCP 접촉 `validation.md`, `apriltag_ros` 동치 시험, `T_marker_mouth_id{0,1,2}.json` 및 `SHA256SUMS` 재동결(마커 `min_edge_px ≥ 70 px` 조건 검증 포함)
- [ ] **Phase 3.5 비전·그리퍼 능동 촉진(쪼물딱) Step 0–2:** `mask_geometry.py`·`physical_prior.py`·`evaluate_k_drag_envelope` 오프라인 완료(`4cbc9a2`). 잔여: `workflows.py` 단축 yaw·포락선 연동, D455F 고정 거리 `other` 실물 임계값 보정, `flange_serial_read` 지연 벤치·`Tick mod 32768` 정정, 10구간 양방향 `w(p)`·`z(p)` 및 빈손 `I_empty` 계측, `render_palpate_drl`, `palpation.py`, 건조 `12`종 키트·동기 `τ_g` 실측 및 대시보드 물성 카드 연동
- [ ] **대시보드 · 원격 실구동 검증:** 현장 입회 하 실물 카메라 클릭 투척·**웹 STOP 요청**(물리 비상정지와 별도) 지연 검증, `OTHER (ID 2)` 통 `scan-bin`/`stage-a` 보정 완료, 교차 PC 재기동 직후 경고 알람 `3014` 문구 확인
- [ ] **통합 ROS 2 · RL · E2E 평가:** `sort_interfaces` · `sort_mocks` 구현, 기존 RK4 ODE와 `sim/mujoco_throw/` MuJoCo(MJX) 연동 및 잔차 RL(`CEM→PPO`), 동적 `VERIFY`, `10–30`회 이진 편향 적응 및 3통 임의 이동·6순열 맞교환 최종 E2E 평가 수행
