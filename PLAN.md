# PLAN — AI 기반 쓰레기 분리배출 투척 로봇 개발 계획

- 미측정 수치는 **초기 설계값(가정)**이며, 현장 실측으로 갱신할 때마다 `records/param_changes.csv`에 근거와 함께 기록한다.
- 저장소 기준: ROS 2 Jazzy, `src/e0509_bringup` (`dsr01` 네임스페이스), MuJoCo(MJX/Python).

## 0. 원칙 및 설계 규약

### 0.1 개발 원칙

1. **단일 지휘:** 라운드 순서, 상태 전이, 투척 실행 결정은 `round_manager` 한 곳에서만 수행한다. 기능 노드는 작업 순서를 모른다.
2. **단계별 정량 검증:** 신규 Hand-Eye 보정과 접촉 검증을 마치기 전에는 비전 좌표로 로봇을 움직이지 않는다.
3. **연속 목표 기반 계획:** 쓰레기통은 고정 위치가 아니라 작업공간 내 임의 연속 좌표 `(x, y, z)`에 배치될 수 있으며, 모든 투척과 판정 자세는 매 라운드 실측 좌표에서 계산한다.
4. **모의 우선 오프라인 검증:** 2차 압력항력 ODE, MuJoCo(MJX) 시뮬레이션, 정책 학습·평가, 상태 머신, mock 오류 주입은 `[ON]`에서 먼저 검증하고, `[OFF]`(실기)에서는 보정·스플라인 재현성·이진 보상 편향 적응·E2E 판정에 집중한다.
5. **불명확·미인식 입력 보류:** 분류 신뢰도, 마커 지도, 파지 상태가 불명확하면 투척을 보류(`HOLD`)한다. **일반쓰레기(`general`)는 미인식 물체의 기본값으로 사용하지 않는다.**
6. **학습·배포 동치와 시연 중 동결:** 정책 입력 전처리, 정규화 계수, ODE 버전, 정책 가중치, 전역 편향값은 버전을 고정하고 시연 중 읽기 전용으로 동결한다.

### 0.2 설계 규약

1. **단위·좌표:** 프로젝트 내부는 SI(`m`, `s`, `rad`, quaternion `(x, y, z, w)`)만 사용한다. Doosan `mm`/`deg`/Euler(ZYZ) 변환은 `sort_motion`의 `motion_adapter` 한 곳에서만 수행한다. `T_A_B`는 `B → A` 동차변환이다.
2. **시각:** 모든 관측 메시지의 `header.stamp`는 **영상 노출 시각(`t_capture`)**이며 수신·처리 완료 시각으로 덮어쓰지 않는다. `T_base_ee`는 반드시 `t_capture` 시점 값을 사용한다.
3. **지령 권한 단일화:** 로봇과 그리퍼에 지령을 보내는 노드는 `sort_motion` 단일 executor뿐이다.
4. **순수 모듈 분리:** 탄도 계산, AprilTag 지도 융합, depth 결손 폴백, 정책 입력 전처리, 편향 사후 갱신, 판정 로직, 상태 머신은 ROS와 무관한 순수 Python 모듈로 구현한다.
5. **실기·시뮬레이션 데이터 분리:** 실기 레코드(`records/trials.jsonl`)에는 현장 D455F·로봇·그리퍼에서 실제 관측된 값과 명령값만 저장하고, 시뮬레이션 잠재 참값(실제 질량, 참 항력계수, 분리 시각 등)을 섞지 않는다.

## 1. 목표와 범위

- **작업:** 두산 E0509(6축) 손목에 장착한 RealSense D455F(Eye-in-Hand)와 ROBOTIS RH-P12-RN(A) 그리퍼로 **플라스틱(`plastic`), 캔(`can`), 일반쓰레기(`general`)** 3종을 인식하고, **임의의 연속 위치 `(x, y, z)`에 배치된** AprilTag `36h11` 마커 쓰레기통(`250 × 250 × 380 mm`)에 능동 그리퍼 릴리즈 투척으로 넣는다.
- **핵심 시연:** 라운드 사이에 심사위원이 쓰레기통 위치를 서로 맞바꾸거나 작업공간 내 새 위치로 옮기면, 다음 라운드 파지 전 빈손 다중 시점 스캔으로 마커 ID와 새 3D 좌표를 다시 연결하고 2차 압력항력 ODE + MuJoCo(MJX) 잔차 정책이 즉시 연속 투척을 계산해 골인시킨다.
- **포함 범위:**
  - 작업공간 내 임의 연속 좌표 `(x, y, z)` 자유 배치·이동·교환 대응(한 라운드 스캔부터 판정까지는 통 정지 가정)
  - Eye-in-Hand D455F(`30 fps`) 영상 단독 인지·사후 `VERIFY` 판정(`IN`, `WRONG_BIN`, `MISS`, `UNKNOWN`)
  - 2차 압력항력 ODE 기준해 + MuJoCo(MJX/Python) 6-DOF Domain Randomization(DR) Goal-Conditioned 1-step 잔차 RL
  - RH-P12-RN(A) 능동 릴리즈(제어기 상주 DRL 위상·방향 동기 1회 개방)
  - D455F 이진 보상(`IN`/`MISS`) 기반 소표본(`10–30`회) 전역 1–2축 명령 편향 적응(정책 가중치 동결)
  - 미인식(OOD) 물체 투입 시 투척 보류 시연
  - `YOLO11s-seg` 원해상도 `mask_full` 기반 단축 파지 정렬·형상 사전 단서와 **RH-P12-RN(A) 탁상 능동 촉진(쪼물딱: 2단 가압 눌림 `c` + 능동 후퇴·동일 방향 재접촉 복원 `ρ`) + `10 mm` 저고도 무재명령 리프트 + `VERIFY` 전후 토크 차분**을 결합한 계측 장비 없는 물성 인지 및 원형별 파지·투척 적응
- **제외 범위:**
  - 외부 런타임 카메라, 적외선 센서, 물리 분리·림 교차 외부 계측 장치
  - 실기 로그로부터 연속 물리량(항력, 슬립, 분리 시각)을 역추정하는 Real-to-Sim SysID
  - 시연 중 온라인 신경망 가중치 업데이트
  - `speedl`/`servol` PC 실시간 스트리밍 기반 투척
  - 일반쓰레기(`general`)의 미인식 기본 분류 처리
  - 입구 림 걸림·튕김 위험이 높은 장신 500 mL PET 병(높이 약 `210 mm`)의 기본 시편 사용
  - 투척 불가 초고항력·비정형 품목(비닐봉투, 펼쳐진 평면 종이 등)의 기본 투척 시편 사용
  - `1.5 L`급 대형 병(RH-P12 행정 `106 mm` 여유 부족) 및 액체 잔류·젖은 시편의 투척 실행(과중량 `HOLD` 음성 대조군으로만 사용)

### 1.1 장비·대상물 및 기준 실측값

| 항목 | 사양 및 실측 사실 | 구분 |
|---|---|---|
| 로봇 | Doosan E0509 (`dsr01`), 6축, 반경 `900 mm`, 가반하중 `5 kg`, J1–J6 최대속도 `120/120/150/225/225/225 °/s`, J3·J5 `±155°`, 나머지 `±360°`. `doosan-robot2` Jazzy 커밋 `dade65d`(`DRCF_VER=2` 빌드 필수; `DRCF_VER=3`는 실기 RT 연결 단계 비정상 종료 기록), `DRCF GF02100300`, `DRFL GL013304`, 제어기 TCP 미설정 시 `posx` = 플랜지(`link_6`), 직결 제어기 `110.120.1.63:12345`, PC `enp129s0` `110.120.1.4/24` | 실측(사양·현장) |
| 로봇 지연·알람 | `MoveLine` async(`sync_type=1`) ack `46.1 ms`·정착 `2.78 s`(`ac-async-summary.json`의 `joint_onsets_s`는 `null`), `MoveLine` 동기 `100 mm@50 mm/s` 개시 `137.9 ms`·완료 `2.63 s`, `servol_stream` 50 Hz 개시 `507.7 ms`. `speedl` 100 Hz `29 ms`·`servol` 100 Hz `100 ms`는 최대 `0.031 m/s` 저속 벤치값. 알람 `1216`(servo 한계 초과)·`3206`(특이점 전환) 기록 | 실측(`2026-12-14`·`2026-11-07`) |
| 그리퍼 | ROBOTIS RH-P12-RN(A), 자중 `500 g`, 행정 `0–106 mm`, 최대 **닫힘** 속도 `75 mm/s`(개방·분리 시간은 실측 불가로 DR 분포에 반영), 최대 파지력 `170 N`, Mode 5 Goal Current 제한, 플랜지 RS-485 Modbus-RTU 상주 DRL 연동. 이전 `OFF-2` 블로킹 `move_line` 트리거 지연 `0.405 s` vs 사전 대기 `3–5 ms` 기록 | 실측(사양·`2026-11-14`) |
| 카메라 | Intel RealSense D455F, 시리얼 `341522302478`, FW `5.17.3.10`, USB 3.2. 활성 스트림 color `1280×800@30`(해시 고정 출하 내부 `cal/2026-12-21-handeye-341522302478/camera.json`: `fx=645.64`, `fy=645.08`, `cx=646.60`, `cy=420.18`), depth `1280×720@30`(데이터시트 Min-Z `520 mm`, 활성 실측 `TBD(실측 Phase 1)`). `realsense-ros 4.58.4`, `fastdds_large_shm.xml`. **이전 보정 `cal-2026-11-07-handeye-01`(시리얼 `313522301601`) 사용 금지** | 실측(`2026-12-14`·`2026-12-21`)·사양 |
| 개발 PC | `legionpc` (RTX 5070 Ti): YOLO11s-seg 학습·추론 및 MuJoCo(MJX/JAX) 병렬 학습·평가 | 사양 |
| 쓰레기통 | 오픈형 얇은 플라스틱 정사각형 통 3개. **내경 `250 × 250 mm`, 높이 `380 mm`**(내측 반폭 `125 mm`, 벽 두께 무시 가능). 내부 무광·밝은 단색 라이너 및 바닥 완충 패드 권장 | 치수 확정(라이너 권장) |
| 마커 | **AprilTag `36h11`, `200 × 200 mm` 인쇄 카드**(내부 8×8 검은 사각형 `160 mm` + 사방 `20 mm` 흰색 여백). ID `0`=`plastic`, `1`=`can`, `2`=`general`. 통 전면 가로 중앙, 카드 상단 림 아래 `20 mm` → **마커 중심 림 아래 `120 mm`, 입구 중심까지 수평 오프셋 `125 mm`**(15° 상향 웨지는 별도 6자유도 파일) | 초기 설계값 |
| 대표 시편(3종) | 최대 길이 `≤ 80–100 mm`, 폭 `50–70 mm`, 질량 `10–30 g`, 최대 압력항력 계수 `k_max = 0.5 ρ C_d A_max / m ≤ 0.30 /m`를 만족하는 경량 소형품(`10 g` 미만 초경량·고면적 품목 제외). 시편·목표 쌍별 최소/최대 투영면적 자세 편차 `≤ 15 mm` 여부를 시뮬레이션에서 확인: `plastic`(200–300 mL 미니 PET 또는 작은 컵), `can`(190–250 mL 미니 알루미늄 캔), `general`(구긴 종이·폐스펀지). 확장 물성 인지 검증 키트(투척 12종 + 과중량 `HOLD` 대조군 2종, `≤ 106 mm` 행정 안전): 정상·찌그러진 `250 mL` 캔, 두꺼운/얇은 `500 mL` PET(밀봉·캡 제거·압착), 허리 있는 비대칭 `500–600 mL` PET, 구긴 종이공(`6–10 cm`), 건조 스펀지, 빈 종이컵/소형 접힌 상자(`10 cm`); 물 `30–100 mL` 잔류 PET/컵·젖은 스펀지는 `HOLD` 음성 대조군으로 분리 | 권장 기준 |

## 2. 연속 작업공간 · 2차 압력항력 기준해 · MuJoCo(MJX) 잔차 RL

### 2.1 연속 목표 및 작업공간 교집합

- 기준 좌표계는 `base`, 목표 `g`는 마커 중심이나 바닥이 아니라 **입구 중심**이다. 배치 좌표는 `(R, ψ, z)`(`R = norm(g_xy)`, `ψ = atan2(g_y, g_x)`, `z = g_z`)이며, 발사 방위각 `φ`는 이탈점 기준으로 따로 계산한다.
- 후보 이탈 동작별 실제 시편 이탈 위치·속도:
  - `p_r = p_tcp + R_tcp r_hat`
  - `v_r = J_v qdot + (J_ω qdot) × (R_tcp r_hat)`
  - 여기서 `r_hat`은 파지점·폭 기반 대표 오프셋이며 실제 질량중심 편차는 DR에 포함한다. 수평 자유 비행 거리 `d = norm(g_xy − p_r,xy)`, 낙차 `h = p_r,z − g_z`, 기준 방위각 `φ₀ = atan2(g_y − p_r,y, g_x − p_r,x)`.
- **실행·관측 가능 영역 교집합:**
  1. `W_throw(c)`: 시편·관측 조건 `c`에서 최소 자유 비행 거리 `d_min`(초기 `0.20 m`, `0.15/0.25 m` 비교)을 만족하고 준비–이탈–감속 전 구간 축별 `q, qdot, qddot` 한계를 만족하는 이탈 후보가 1개 이상 존재하는 연속 영역.
  2. `W_verify`: 통 바닥과 가장자리를 판정할 수 있는 빈손 `VERIFY` 관측 IK 해가 존재하는 영역(2.3절의 가시성 및 `Min-Z` 조건 반영).
  3. `W_scan(B)`: 3통 배치 `B`에 대해 빈손 `1–3`시점 합집합으로 ID `0/1/2` 마커를 모두 확보할 수 있는 조건.
  4. 배치 `B`의 3개 통 모두 `W_throw(c) ∩ W_verify` 내부이고 `W_scan(B)`를 만족해야 한다. 외접 구간 `(R_min–R_max, ψ_min–ψ_max, z_min–z_max)`과 함께 단면별 가능 반경 구간의 합집합 마스크를 유지하며, 격자 사이 후보도 매 라운드 연속 좌표로 온라인 재검사한다.

### 2.2 2차 압력항력 ODE 기준해

- 경량 시편(`10–30 g`) 비행 영역은 2차 압력항력 지배 영역이다.
  - 운동방정식: `p' = v`, `v' = −g e_z − k_nom |v| v`, `k_nom = 0.5 ρ C_d A_eff / m`(`ρ = 1.225 kg/m³`, `g = 9.81 m/s²`).
  - 수치해: 후보 이탈 자세·고각 `θ`마다 RK4(`dt ≤ 0.5–1 ms`)로 적분하고, 수평거리 `d`에서 **하강 중(`v_z < 0`)** 림 높이 교차 잔차를 선형 보간해 이분탐색으로 `v₀`를 푼다. 입구가 기울어진 경우 `n·(p − g) = 0`, `n·v < 0` 이벤트를 사용한다.
  - 무항력 회귀식(`k = 0`): `v₀ = d sqrt[g / (2 (h + d tan θ))] / cos θ` (`cos θ > 0`, `h + d tan θ > 0`).
- **독립 수치 회귀 예시 (`θ = 20°`, `k_nom = 0.15 /m`, `dt = 0.5 ms`, `0–5 m/s` 탐색):**

| `d / h` (`m`) | 무항력 `v` (`m/s`) | 기준 `v` (`m/s`) | 비행 시간 (`s`) | `k=0.30 /m` 변경 시 오차 (`mm`) | 속도 `+2%` 시 오차 (`mm`) |
|---|---:|---:|---:|---:|---:|
| `0.32 / 0.28` | `1.19778` | `1.21968` | `0.28750` | `−6.61` | `+7.39` |
| `0.51 / 0.37` | `1.61255` | `1.65870` | `0.34218` | `−16.46` | `+11.92` |
| `0.72 / 0.14` | `2.67622` | `2.77894` | `0.29171` | `−36.41` | `+20.33` |

- 위 표는 ODE 수치 검증 기준이며 `dt = 1 ms` 대비 최대 차이는 `2.5e-6 m/s` 미만이다. 원거리일수록 항력 민감도가 비선형 증가하므로 `k_max ≤ 0.30 /m` 단독이 아니라 **시편·목표 쌍별** 면적 극값 자세 편차 `≤ 15 mm` 조건을 함께 검사한다.

### 2.3 MuJoCo (MJX/Python) 환경 및 Domain Randomization

- **추상화 선택:** **E0509 실행 가능 스플라인 + 확률적 이탈 모델 + MJX 6-DOF 자유 물체(`freejoint`) + 오픈형 3통 접촉/반발**을 주 학습·평가 환경으로 사용한다. Full 팔+RH-P12 패드 접촉 모델은 손가락 비대칭 등 누락 모드 민감도 대조용으로만 제한한다.
- **분리 사건:** 스플라인 기준 위상 `t*`, 명령 선행시간 `L`에 대해 `t_cmd = t* − L`, `t_sep,sim = t_cmd + τ_route + τ_grip + ε`. 각 표본에서 실제 분리 시점 `t_sep,sim`의 FK·속도·자세·각속도를 재계산하고, 시간 이동으로 이미 반영된 위치 오차를 독립 슬립에 중복 가산하지 않는다.
- **자세 의존 2차 항력 외력:** 시편 몸체 유동 방향 `u = Rᵀ(v − v_air)/max(|v − v_air|, ε)`로 투영면적 `A(u)`와 `k_eff = k_max A(u)/A_max`를 산출해 세계 좌표 항력 `F = −m k_eff |v − v_air|(v − v_air)`과 압력중심 편심 토크 `τ = (R r_cp) × F − c_ω ω`를 매 substep(`xfrc_applied[body_id, :]`)마다 갱신한다. 내장 유체 효과는 끄고 중력은 엔진에 한 번만 적용한다.
- **통 기하·접촉·정착:** 각 통은 바닥 1개 + 유한 벽 4개 box(mocap body, 내벽 `±0.125 m`, 바닥 윗면 `z = −0.380 m`)로 구성한다. 고정 `dt = 0.5 ms`(2 ms당 4 substeps; 얇은 림·고속 표본은 `0.25/0.125 ms` 재검사)로 뚫림을 감사한다. `solref`/`solimp`의 유효 반발계수 `e`는 가상 낙하/벽 반사 시험으로 확인한다. 정착(`IN_sim`)은 목표 통 내부 잔류 및 속도 `< 0.03 m/s`·각속도 `< 1 rad/s`가 `0.25 s` 지속된 경우다.
- **GPU 병렬 실행(`legionpc` RTX 5070 Ti):** `jit(vmap(rollout))` + 고정 길이 `lax.scan`, 시편 형상군별 고정 모델과 사전 컴파일. 배치 `64 → 128 → 256 → 512 → 1024 → 2048` 벤치마크로 포화 지점을 선택하며, YOLO 학습과 GPU 메모리를 분리한다.

| DR 잠재 변수 | 초기 시작 범위 |
|---|---|
| 질량·형상 | `10–30 g`, 대표 치수 `0.9–1.1`배(관성 동반 변경) |
| `k_max` / 면적 비 | `0.03–0.30 /m`, `A_min/A_max = 0.45–1.0` (`ρ=1.225 kg/m³` 일관 결합) |
| 초기 자세·편심·감쇠 | 축별 `±15°`, 압력중심 편심 `0–3 mm`, 회전 감쇠 시정수 `0.2–2 s`(+ 무감쇠 대조) |
| 이탈 오프셋·슬립·스핀 | 파지 오프셋 `TN σ 2–4 mm`(`±10 mm`), 진행 슬립 `0–8 mm`, 추가 각속도 `0–20 rad/s` |
| 이탈 속도·각도 잔차 | 속도 배율 `0.97–1.03`·회별 `σ 1–3%`(희귀 슬립 `0.90–0.97`), 각도 편향 `±1°`·`σ 0.5–1.5°` |
| 명령–분리 총 지연 | 경로·파지군 평균 `20–90 ms`, 회별 지터 `σ 2–10 ms`(`±25 ms`), 희귀 추가 `15–35 ms` 대조 |
| 벽·림·바닥 접촉 | 벽 유효 `e=0.10–0.65`, `μ=0.15–0.65`; 바닥 유효 `e=0.05–0.45`, `μ=0.25–0.90`(누적 `0–3`개 분리 평가) |
| D455F 입구·대리 입력 | 외부보정 `±3 mm`/`±0.3°` 공통 + ID별 횡 `σ 2–6 mm`·광축 `4–12 mm`, 자세 `0.3–1.5°`, 마스크 `±10%`, 폭 `±1–3 mm`, 전류 `0.9–1.1`배 |

### 2.4 Goal-Conditioned 1-Step Residual RL (`CEM 증류 → 1-step PPO`)

- **관측 상태 `s`(실기 동일 전처리, 잠재 참값 절대 배제):**
  - 목표 입구 상대 좌표 `g_hat − p_r,hat`·입구 법선/x축, 나머지 2통 상대 좌표(ID 순), 관측 공분산·경과시간
  - YOLO11s-seg 3클래스 one-hot, 원해상도 마스크 면적 비·가로세로 폭·유효 비트
  - RH-P12 실측 파지 폭, 닫힘 후 고정 창 전류 중앙값·산포·유효 비트
  - (확장) `mask_full` 단축 폭·`solidity`·주름·캡 힌트 및 능동 촉진 지표(`w_1, c, ρ`, 유효 비트)는 `feature_schema` 버전을 분리해 확장한다
  - E0509 6축 `sin q, cos q`, 관절 분기·회전수(유효 시 `qdot`)
  - ODE 기준해 `(v₀, θ₀, sin φ₀, cos φ₀, L₀)`, 계획 이탈점/방향, 축별 한계 사용률, 실행 경로 ID
- **행동 잔차 `a_res = (Δv, Δθ, Δφ, Δt_lead)`:** `u = tanh(f(s))` 스케일 후 실행 가능 스플라인 집합으로 공동 사영한다.
  - 초기 탐색 폭: `Δv ∈ ±min(0.08 v₀, 0.15 m/s)`, `Δθ ∈ ±4°`, `Δφ ∈ ±3°`, `Δt_lead ∈ ±15 ms`.
  - 적용 명령: `v_cmd = v₀ + Δv + δv_bias`, `θ_cmd = θ₀ + Δθ`, `φ_cmd = wrap(φ₀ + Δφ)`, `L = L₀ + Δt_lead + δt_lead`.
- **1-step 종결 보상 (`done=True`):**
  - 실행 불가 또는 수치상 유효 해 없음: `r = −2`
  - 그 외: `r = 1.00 I_target_settled − 1.00 I_wrong_settled + 0.10 C − 0.04 I_rim − 0.15 I_enter_then_exit − 0.05 P_motion − 0.05 P_proj`
  - 여기서 `C = exp(−2 u_m²)`, `u_m = max(|x|/a_x, |y|/a_y)`(하강 교차 시 반폭 `a_i = 0.125 − b_i` 기준 정규화 거리; 무교차 시 `0`), `P_motion`은 속도·가속도·감속 한계 초과 사용률, `P_proj`는 정규화 사영량.
- **학습 절차 및 대조 평가:** 초기 2층 64–128유닛 MLP 기준으로 `ODE 단독 → CEM 탐색·증류(문맥당 32–64후보, 상위 10–20%, 3–5회) → 1-step PPO 정련`을 수행한다. 미사용 연속 영역(방위 부채꼴·높이 띠·반경 구간·DR 편향 세션 통째 보류)에서 정착률·계획률로 비교하며, `Δt_lead=0`·`Δφ=0`·상관 DR 제거 대조군을 함께 검증한다.

### 2.5 D455F 이진 보상 기반 실기 경량 적응 (`10–30`회)

- 정책 가중치·ODE·전처리는 **동결**한다. `10–30`회의 이진 결과만으로는 항력·속도·지연을 고유하게 분리할 수 없으므로, 성공확률을 높이는 **전역 명령 편향 `b = (δv_bias, δt_lead)`**만 추정한다.
- 사전 민감도 분석에서 두 축이 거의 평행하거나(특이값 비 `< 0.1`) 한 축이 평탄/해상도 이하이면 **1축(`δv_bias` 등)**부터 시작하고, `20–30`회 예산에서 직교 효과가 확인될 때만 2축을 연다. 후보 예시: `δv_bias ∈ {−0.04, 0, +0.04} m/s`, `δt_lead ∈ {−8, 0, +8} ms`.
- **갱신 모형:** 베르누이 로지스틱 사후분포 + 제한 Thompson Sampling(`2–3`회 단위 갱신, 이웃 후보 이동):
  `logit p_i = α + u_class[i] + λ logit(clip(p_sim(s_i, b_i), 0.05, 0.95)) + βᵀ b_norm,i − 0.5 b_norm,iᵀ H b_norm,i`
  (클래스별 편향 차이 `ε_c = 0` 기본, 위치 교환 반복으로 일관된 차이가 없을 때 분리하지 않음).
- **예산 배분 및 표본 처리:**
  - `10`회: 기준(`b=0`) `3` / 탐색 `4` / 동결 확인 `3`
  - `20`회: 기준 `6` / 탐색 `8` / 동결 확인 `6`
  - `30`회: 기준 `6` / 탐색 `15` / 동결 확인 `9`
  - `IN = 1`, `MISS = 0`, 확정 목표 `WRONG_BIN = 0`(별도 집계). `UNKNOWN`은 예산에 포함하되 우도 갱신에서 제외한다(초기 `5`회 중 `≥ 2`회 `UNKNOWN`이면 시야·정렬 복구 우선). 채택 기준(예: `P(개선 > 0.03) > 0.8` 및 확인군 반전 없음) 미달 시 `b = 0` 유지.
- 물성 원형 확장 시 소표본(`10–30` 또는 `30–45`회) 과적합을 막기 위해 연속 회귀 대신 **원형 규칙표 + `[k_lo, k_hi]` 착지 가능성 게이트(퍼짐이 입구 `250 mm`의 `80%` 초과 시 `HOLD`) + `u_class[i]` 원형별 이진 편향 공유**를 기본으로 한다.

## 3. 시스템 구조

```text
  운영 UI / CLI ──▶ round_manager (sort_task)             [RunRound 액션 서버]
                     │  상태 머신 · 시간 예산 · 기록(trials.jsonl)
   ┌─────────────────┼──────────────────┬──────────────────┐
   ▼                 ▼                  ▼                  ▼
sort_perception   sort_motion      sim/mujoco_throw    sort_mocks
 (hand_eye,        (ode_solver,     (MJX DR 환경,       (가짜 시계·카메라·
  bin_mapper,       policy_runner,   CEM/PPO 학습,       로봇·그리퍼, 연속
  object_detector,  bias_adapter,    동결 모델 내보내기,  배치·오류 주입)
  dynamic_verifier) single exec,     실기 이진 적응)
                    DRL gripper)
   │ /bins, /detections, /throw_result  │ /dsr01/* (유일 지령 경로)
   ▼                                    ▼
D455F (341522302478)              E0509 + RH-P12-RN(A) 상주 DRL
```

- **패키지 6종 + 시뮬레이션·보조 도구:** `e0509_bringup`(기존 유지, `mock`/`virtual`/`real`), `sort_interfaces`(`SPEC-010` schema `v0.2`), `sort_perception`, `sort_motion`, `sort_task`, `sort_mocks`, `sim/mujoco_throw/`, `tools/handeye/`(`collect.py`, `calibrate.py`, `camera_view.py`), `tools/yolo/`, `tools/generate_markers.py`.
- **TF 트리:** `base ─ T_base_ee(t_capture) ─ link_6 ─ T_ee_cam(cal/2026-12-21-handeye-341522302478) ─ camera_color_optical_frame ─ T_cam_marker ─ marker_<id> ─ T_marker_mouth ─ bin_<id>_mouth`.
- **주요 ROS 2 인터페이스 (`SPEC-010` schema `v0.2`):** Action(`RunRound`, `ScanBins`, `Pick`, `Throw`, `Verify`), Service(`PlanThrow`, `Stop`), Topic(`/bins`, `/detections`, `/throw_result`, `/heartbeat`, `/status`). 중복 `throw_id`는 `Throw` 재실행에서 거부하고, 만료 `deadline` 명령은 실행 전에 폐기한다.

## 4. 비전 · 보정 · 다중 시점 스캔 · 동적 `VERIFY`

### 4.1 D455F 보정 및 신규 Hand-Eye

- color `1280×800@30`(16:10), raw depth `1280×720@30`(16:9)의 내부 파라미터, `T_color_depth.json`, `depth_scale`을 `341522302478`에서 분리 관리하고 `T_ee_cam`은 parent `link_6`, child `camera_color_optical_frame` 기준으로 고정한다.
- `640×640` letterbox manifest(color 상하 `120 px`, raw depth 상하 `140 px`, aligned `1280×800`은 `120 px`). AprilTag PnP와 마스크→depth 투영은 **원해상도 `1280×800`**에서만 수행한다.
- **완료(`cal/2026-12-21-handeye-341522302478/`, `tools/handeye/`):** `camera.json`(color `1280×800`, `fx=645.64`, `fy=645.08`, `cx=646.60`, `cy=420.18`), 작업대 ArUco `DICT_4X4_50` ID `6–11`(`60 mm`, 2×3) `19`자세 수집(`poses.json`), OpenCV `calibrateHandEye` 5종 비교 후 `PARK` 채택(`T_ee_cam.json`: `t=[−21.48, +43.25, +36.85] mm`, 재투영 평균 `0.36 px`/최대 `0.42 px`, 보드 흩어짐 평균 `0.72 mm`/최대 `1.35 mm`·회전 `0.19°`/`0.40°`), `calibrate_log.txt`, `README.md`, `SHA256SUMS` 검증 완료.
- **미완료(비전 좌표 구동 전 필수):** ① depth `1280×720@30` 내부(`depth_camera.json`)·`T_color_depth.json`·`depth_scale`·활성 `Min-Z` 및 raw vs aligned 고정, ② 작업대 2높이 독립 `20`점 TCP 접촉 검증(`p95 ≤ 5 mm`·최대 `≤ 8 mm`, 회전 `p95 ≤ 0.3°`·최대 `≤ 0.5°`) 및 연속 다지점 정적 표적 검증(`p95 ≤ 15 mm`·최대 `≤ 20 mm`) → `validation.md` 작성(오차 초과 시 ChArUco 재보정), ③ ID별 실측 `T_marker_mouth_id{0,1,2}.json` 추가 및 `SHA256SUMS` 재동결.

### 4.2 다중 시점 빈손 `SCAN_BINS` (임의 연속 통 위치)

- `AprilTag 36h11`(`200 × 200 mm` 카드, 검은 변 `160 mm`, ID별 실측 `tag_size` 해시 반영). OpenCV 코너는 `[2, 3, 0, 1]` 재배열(또는 `Rz(π)` 1회)로 `apriltag_ros`와 동치 검증(`≤ 1 px`, `≤ 3 mm`, `≤ 0.5°`).
- **탐색 절차(`1–3`자세):**
  1. 첫 자세: 연속 작업공간 전체를 넓게 조망하는 광역 사선 시점.
  2. 두 번째 자세: 미관측 영역과 가림 면을 가장 많이 줄이는 좌우·높이 변경 시점.
  3. 세 번째 자세: 누락 영역 또는 불확실도가 큰 ID의 시차를 확대하는 시점.
- 정지 `200 ms` + 초기 2–3장 폐기 후 `10`장을 획득한다. **세 ID가 한 프레임에 동시 등장할 필요가 없으며, 각 ID가 어느 한 유효 시점에서 `8/10`장 이상** 관측되면 MAD 이상치 제거 + SO(3) 평균으로 융합한다.
- 유효 집합 `{0, 1, 2}` 완료 시 조기 종료한다. 3시점 후 누락이 남으면 빈손 1회 재탐색 → 재실패 시 `MAP_INCOMPLETE`/`HOLD`. 상충 기하·중복 ID·미등록 ID는 `MAP_CONFLICT`/`HOLD`, 시점 간 통 이동 감지 시 구 지도 전체 폐기.
- `BinMap` 만료는 `first_capture` 기준(`last_capture`, `view_ids`, `covariance` 함께 보존)이며 `map_revision`을 투척 전 점유 기준 영상과 묶는다.

### 4.3 3종 분류 · OOD 보류 · Depth 결손 폴백

- `YOLO11s-seg` 4클래스(`plastic`, `can`, `general`, `other`), `tools/yolo/` 파이프라인(`inspect_dataset.py --schema 4class --prepare-out <출력> --dedup-splits` → 학습 `data.yaml`에서 `test:` 키 제거 → `train_yolo.py --data <출력>/data.yaml --model yolo11s-seg.pt --export-onnx`), 인스턴스·장면 단위 `70 / 15 / 15` 분할.
- **4클래스 데이터 준비 2단계 경로 및 학습 환경 연동:**
  - **공개 사전 코퍼스(경로 1):** 공식 **TACO**(`1,500`장, `4,784`개 polygon, `CC BY 4.0`)를 `download_taco.py` → `convert_coco_seg.py --preset taco4` → `merge_seg_datasets.py --link-mode copy --portable-yaml`로 누수 없는 `70 / 15 / 15` 이식형 4클래스 데이터셋으로 구축한다(`ians-research/trashscan` v5는 `1,401`장 실라벨 검사에서 `waste 4,622 / botella 5` 단일화가 확인되어 4클래스 제외; 타 Roboflow COCO 후보 추가 시 `--inspect-only` 선행 검증).
  - **국내 실물 외형 보강(경로 2):** **AI-Hub 「재활용품 분류 및 선별 데이터」**(및 「생활 폐기물 이미지」) 수동 다운로드 후 `convert_aihub_seg.py`(COCO/`IMAGE_INFO`·`Bounding` `POLYGON`·LabelMe 3형식 지원, OOD 검증 시편은 `--exclude-labels`로 분리)로 필요 4클래스 polygon만 추출해 `merge_seg_datasets.py`로 병합한다.
  - **학습 환경:** 사전학습은 `home` PC(WSL2 `Ubuntu-24.04`, RX 6700 XT ROCm, `setup_homepc_wsl_env.sh` + `HIP_VISIBLE_DEVICES=1`) 또는 `legionpc`(RTX 5070 Ti CUDA `cu128`)에서 수행하고, 대표 시편 3종 동결 후 현장 D455F 탑뷰 4클래스 촬영·polygon 데이터를 병합해 최종 본 학습 및 `thresholds-v1.yaml` 동결을 완료한다.
- `HOLD` 우선순위: `other` → OOD 점수 초과(`thresholds-v1.yaml`) → `confidence < τ` → `margin` 미달 → 다중 병합/경계 걸림 → 파지 폭(`> 106 mm`) 불일치 → `5`프레임 다수결 `≥ 2`표 불일치(`general` 폴백 금지).
- Depth 결손 폴백(무효 비율 초기 `30–40%` 이상): RANSAC 평면 + RGB 배경 차분 + 치수 prior + 필요 시 `±150–200 mm` 측방 다시점 융합(`σ > 15 mm` 시 `HOLD`, `Min-Z` 미만 점 폐기).

### 4.4 임의 위치 동적 `VERIFY`

- `mouth` 프레임 기준 바닥 `z = −D`(`D = 0.380 m`), 반폭 `a = 0.125 m`, 광학 중심 `C = (c_x, c_y, h_c)`에서 **가림 없는 바닥 가시성 필요조건**:
  `r_xy = (D C_xy + h_c B_xy) / (D + h_c)`, `|c_i| ≤ a − m(1 + h_c / D)` (예: `h_c = 0.30 m`, 입구 안쪽 여유 `m = 10 mm` 시 각 축 오프셋 한도 약 **`107 mm`**).
- **깊이 유효 범위:** `Z_cut = max(0.520 m, Z_active) + 0.050 m` 기준 각 점의 depth 광학축 `Z`를 검사한다(바닥이 유효해도 림은 근거리라 무효일 수 있으므로 림 정렬은 RGB+기하, 깊이 증거는 바닥·시편에 한정).
- **동적 관측 IK 및 기준 영상:** 임의 `BinPose`마다 `T_base_ee* = T_base_mouth T_mouth_color* inverse(T_ee_color)`를 풀어 단일(부족 시 2시점 합집합) 관측 자세와 가시 마스크를 생성한다. 6순서 최소 이동 시간 경로로 세 통을 빈손 순회해 동일 관절·수동 노출·화이트밸런스의 **직전 점유 기준 영상**을 저장한다.
- **투척 후 판정:** 예상 도착 `+1.0 s` 뒤 `0.5 s` 간격 `2`회 정지 촬영. 방문 순서는 **목표 통 → 최근접 타 통 → 잔여 통**(목표 `IN` 확증 시 조기 종료 가능). 통별 `NEW / CLEAR / UNCERTAIN`을 조합해 상호 배타 판정:
  - `IN`: 목표 통 `2/2` 동일 신규 잔류 확증, 모순 없음
  - `WRONG_BIN`: 목표 통 신규 잔류 없음 + 타 통 한 곳 `2/2` 확증(ID·방문 순서 기록)
  - `MISS`: 세 통 모두 검증 가능한 가시 범위에서 신규 잔류 없음
  - `UNKNOWN`: 복수 통 변화, 1회 관측, 가림/사각, 정렬 불일치, 지도 불일치(자동 성공·자동 재투척·우도 갱신 금지)

### 4.5 비전 사전 촉진 · 그리퍼 능동 촉진(쪼물딱) · 물성 원형 판정

1. **비전 사전 촉진 (`sort_perception/core/mask_geometry.py`):**
   - `vision_worker`가 산출하는 원해상도 `mask_full`에서 스칼라 필드만 추출해 평가 출력에 추가한다(기존 `HOLD` 계약 불변).
   - 파지점·방향 선정: `solidity < 0.85`(오목·압착·구긴 물체)는 Distance Transform medial axis 피크와 최소 폭 waist 교차 검증을 사용하고, `solidity ≥ 0.85`는 PCA 장축과 단면 폭 프로파일 `w(s)` 양단 비대칭으로 `J6 = ±90°`(굵은 끝 전방)를 자동 결정한다. 컵 테두리·병목·상자 모서리는 회피하고, 고정 `home_ori` yaw 대신 단축 정렬로 파지한다.
   - 외형 사전 단서: `solidity`, 침식(eroded) 내부 주름 밀도, `A_proj`, 캡 끝단 불투명 blob 힌트(밀봉/개방 교차 확인용). `Δw = w_vis − w_1`은 접촉 현·링크 `z(p)` 오차가 섞이므로 물성 지표가 아니라 **투명 PET 라벨-only 마스크 감지 게이트**(`w_1 > w_vis + 10 mm` → `w_vis_valid=False`, 촉각 단독 폴백)로만 쓴다(`bg_cache` 및 `Min-Z 520 mm` 미만 `View 2` 깊이 유효율 게이트는 배제).

2. **탁상 능동 촉진(쪼물딱, `sort_motion` `render_palpate_drl`):**
   - RH-P12 Mode 5 전류는 상한이므로 물체에 막히면 정지 전류가 지령 상한으로 수렴한다. 물성은 **눌림 `c = w_1 − w_2`**과 **능동 후퇴 후 동일 전류·동일 닫힘 방향 재접촉 복원 `ρ = (w_3 − w_2) / (w_1 − w_2)`**(`c ≥ δ`일 때만 정의, 미만이면 `RIGID / ρ = NaN`)으로 판정한다.
   - `1181:1` 감속기 비역구동성 때문에 전류만 낮추는 방식은 배제한다. 단일 DRL에서 기존 `I_1` 파지(`w_1`) 재사용 → `I_2`(`I_1 + 25 mA`, 초기 상한 `150 mA` 후보) + 변위 하드 상한 `p_cap` 1회 가압(`p_2, cur_2`) → 탁상 지지 상태에서 `p_1` 기준 백래시+반복오차 이상 능동 후퇴(`FC16`) → 동일 속도·방향·`I_1` 재접촉(`p_3`) → 최종 유지 전류 및 **원래 `Profile_Velocity` 복구 확인**(`FC16` 개방 프레임 저속 복사 방지) → 레지스터 `17–23` 압축 반환 순으로 수행한다.
   - 선행 실측(`TBD(실측)`): 10구간 양방향 `w(p)`·손끝 높이 `z(p)` 보정(실측 전 mm 환산 및 `grasp_z` 하한 간극 `−4.9 mm` 위험 진입 금지), 빈손 냉·온간 기동전류 `I_empty(p, v, dir, T)` P99, `flange_serial_read` `timeout`×선대기 100회 지연 벤치 및 `Tick mod 32768` 정정, `GRASP_TARGET_PULSE`/`pulse_ok` 창 재설정.

3. **저고도 리프트 · 질량 차분 · 6종 원형 판정 (`sort_task/core/palpation.py`):**
   - 탁상 촉진 통과 후 **`10 mm` 저고도 무재명령 리프트**로 `Δp_lift` 미끄럼을 확인한다(`485 mm` 선리프트·`680` 재닫힘 배제).
   - 빈 밀봉 PET와 액체 잔류 PET 축퇴는 파지 전·후 고정 방문하는 `VERIFY` 자세에서 추가 동작 0회 **`get_joint_torque` 차분**으로 보완한다(`GF02100300` DRCF v2 지원·MDM은 `TBD(실측)`).

| 대상 원형 | 비전 사전 | 눌림 `c` | 복원 `ρ` | 판별 및 후속 처리 |
|---|---|---|---|---|
| 두꺼운 rigid PET / 정상 캔 | `pet`/`can`, `solidity` 높음 | `< δ` | `NaN` | `RIGID`. 액체 잔류와 축퇴 → `VERIFY` 토크 차분 검사 |
| 밀봉 얇은 PET | `pet`, 캡 끝단 불투명 blob | 중간 | `≥ 0.7` | 공기 스프링(초기 유연 후 경화, 복원). 캡 blob × `ρ` 교차 확인 |
| 캡 제거 얇은 PET | `pet`, 캡 blob 없음 | 큼(좌굴) | `< 0.4` | 소성 찌그러짐 잔류. 저전류 유지 + `HOLD` 또는 완만 투척 |
| 압착 PET | `pet`, `solidity < 0.85` | 작음–중간 | 중간 | 얇은 축이 `680` 이하로 갈 수 있어 목표 펄스·`w(p)` 확장 필요 |
| 구긴 종이공 | `other`, 무광·주름 | 중간 | `< 0.4` | 소성 위주. 원형 `[k_lo, k_hi]` 착지 퍼짐 검사 후 투척/보류 |
| 스펀지/폼 | `other`, 직육면체·무광 | 매우 큼 | `≥ 0.85` | 선형·즉시 복원. 최소 유지전류 + 변위 상한 |

   - 위 문턱 `δ`·`c`·`ρ`는 모두 `TBD(실측)`이다. 폴백 규칙: DRL `status ≠ 250` → 클래스 기본값 / `p_2` 포화 → 미접촉 재파지 또는 `HOLD` / `w_3 > w_1 + δ` → 손 안 회전·미끄럼 / `cur_2 < 0.8·I_2` → 미정착 / 캡 blob × `ρ` 불일치 → `AMBIGUOUS` / 토크 차분 초과 또는 `[k_lo, k_hi]` 퍼짐 > 입구 `80%` → `HOLD`.
   - 대시보드 물성 카드(`_emit_event("PALPATE", card=...)`): 마스크 단축선·캡 썸네일, **`w–I` 히스테리시스 삼각형** `(I_1, w_1) → (I_2, w_2) → (I_1, w_3)`, `c`·`ρ`·질량 차분 막대, 판정 원형·선정 제어값 표시(무효 지표 회색).

## 5. 모션 · 능동 그리퍼 릴리즈 제어

| 구간 | 제어 인터페이스 | 핵심 규칙 |
|---|---|---|
| 스캔·대기·복귀·관측 | `/dsr01/motion/move_joint` | 자세·속도·완료 3조건 정착 확인(`STANDBY` 단독 신뢰 금지) |
| 파지 접근·수직 인출 | `move_line` | 저속(`20–50 mm/s`), `Min-Z` 미만 구간은 계획 좌표·관절 피드백만 사용 |
| 투척 스윙 | `move_spline_joint(sync_type=1)` | 준비–이탈–감속 단일 스윙. `time` 지정 시 `vel`/`acc` 무시되므로 실제 관절 경로·통과 특성 검증. 공존 실패 시 다음 시도부터 동일 DRL `amovesj` 별도 버전으로 전환 |
| 능동 릴리즈 | 상주 DRL + RH-P12-RN(A) | Mode 5 전류 제한, `FC16(275..283)` 단일 원자 개방(파지 전류와 개방 전류 분리, 스윙 전 선가압 제거), 촉진 후 원래 `Profile_Velocity` 복구 확인, 관절 위상·진행 방향 조건에서 1회만 개방(결과 불명 시 재발행 금지), 원형별 패드·물체 동기 영상으로 실제 `τ_g` 실측(탄성 팽창에 의한 접촉 연장 가능성 포함, 부호 가정 금지) |

- `GRASP_VERIFY`: 탁상 촉진 후 **`10 mm` 저고도 무재명령 리프트(`Δp_lift`) + `50–80 mm` 리프트/작업대 차분 + `VERIFY` 전후 토크 차분** 확인(미파지 시 1회 재시도 → `HOLD`).
- `speedl`/`servol` PC 스트리밍은 기본 투척 경로에서 배제한다.

## 6. 상태 머신 · 오류 복구 · 사이클 예산

- **상태 흐름:** `IDLE → PRECHECK → SCAN_BINS → MAP_LOCKED → DETECT → PICK → PALPATE → GRASP_VERIFY → PLAN_THROW → THROW → VERIFY → PARK → IDLE` (`HOLD` 및 `ERROR` 종결 분리).
- **오류 처리:**
  - `MAP_INCOMPLETE` / `MAP_CONFLICT`: 빈손 1회 재탐색 후 `HOLD`(부분 지도 확정 금지).
  - `NO_FEASIBLE_PLAN`: 연속 작업공간 밖·IK/한계 불가 시 무투척 `HOLD`.
  - `PRECHECK` 시리얼/보정 해시 불일치·직결망(`enp129s0`, `110.120.1.4/24`, GW/DNS/기본경로 없음) 소실·드라이버 알람(`1216`/`3206`): 실행 차단 및 `ERROR` 기록.
  - `WRONG_BIN` / `UNKNOWN`: 기록 후 후속 자동 재투척 금지(필요 시 재스캔).
- **초기 사이클 예산(실측 재조정):** 다중 시점 `SCAN_BINS`·동적 `VERIFY` 기준 영상·인식·파지·계획·투척·사후 `VERIFY` 각각의 단계 소요시간을 `trials.jsonl`로 실측해 TTL과 timeout을 확정한다(`TBD(실측 Phase 1)`).

## 7. 검증 단계 및 정량 지표

| 단계 | `[ON]` 오프라인 검증 | `[OFF]` 실기 정량 기준 |
|---|---|---|
| **Phase 0** 계약·mock | `SPEC-010` schema `v0.2`, SI 변환, 연속 배치·오류 mock, `trials.jsonl` 분리 검증 | 직결망 영구 수동 IPv4(`enp129s0`) 연결, D455F `341522302478` 활성 스트림·`Min-Z` 확인 |
| **Phase 1** 보정·스캔·관측 | 구 보정 거부, `640` 패딩 역변환, OpenCV 동치, 다중 시점 융합·가시성 IK | color 재투영 `0.36 px`·`PARK` `19`자세 완료(`T_ee_cam.json`), 잔여 depth(`depth_camera.json`/`T_color_depth.json`/`Min-Z`)·`20`점 TCP 접촉 `p95 ≤ 5 mm`·최대 `≤ 8 mm`·회전 `p95 ≤ 0.3°`·연속 다지점 정적 지도 `p95 ≤ 15 mm`·최대 `≤ 20 mm`·3통 스캔·`VERIFY` 가시 마스크 검증 |
| **Phase 2** ODE·MJX·RL | `k=0`/항력 3점 회귀(`≤ 1e-3 m/s`, `≤ 1 mm`), `W_throw∩W_verify` 공백 처리, MJX 외력/접촉/`dt` 회귀, `ODE → CEM 증류 → 1-step PPO` 미사용 영역 대조, 배포 동치 | `move_spline_joint`+DRL 공존 및 위상 해상도 확인(불가 시 `amovesj` 별도 버전), RTX 5070 Ti 병렬 처리량·VRAM 벤치마크 |
| **Phase 3** YOLO·`VERIFY` | 4클래스 `70/15/15` 분할·누수 `0`건, OOD 보류 `≥ 95%`, depth 폴백, 4종 상호 배타 판정·누적 `0–3`개 | `general` `N ≥ 30` 오분류 `0`건 목표, 동적 `VERIFY` 정렬 `p95 ≤ 2 px`·`≤ 5 mm`, 빈 통/그림자/투명 대조군 오판 `IN` `0`건 |
| **Phase 4** 적응·통합 E2E | 적응 예산·`UNKNOWN` 제외·편향 복원 단위 시험, 정책/데이터 분할 감사 | 동결 정책 `10–30`회 전역 1–2축 편향 적응(채택 미달 시 `b=0`), 별도 연속 배치 독립 E2E 평가 및 6순열·임의 이동 재스캔 확인 |

- **실기 지표 정의(`T`: 실제 투척 수, `U`: `UNKNOWN`, `I`: `IN`):**
  - 판정률 `(T − U) / T`
  - 판정 가능분 성공률 `I / (T − U)`
  - 전체 확인 성공률 `I / T`
  - 결측 민감도 구간 `[I / T, (I + U) / T]`
  - `WRONG_BIN` 건수·비율 별도 표기, 정상 입력의 `HOLD`·미파지·`NO_FEASIBLE_PLAN`·`UNKNOWN`을 모두 E2E 분모에 포함.
  - 분위수는 오름차순 정렬 후 `⌈pN⌉`번째로 고정한다.

## 8. 기록 스키마 및 시연 구성

- **실기 기록 `records/trials.jsonl`:** `boot_epoch`, `round_id`, `throw_id`(선택), `target_id`, `map_revision`, `calibration_id`, `cal_sha256`, `route`, `trajectory_version`, `policy_hash`, `feature_schema`, `ode_version`, `dr_version`, `bias_version`, `split`, `layout_group`, `goal_pose`, `nominal`, `residual_raw`, `bias`, `applied_action`, `projection_error`, `lead_time_s`, `class_pred`, `class_conf`, `class_margin`, `ood_score`, `mask_yaw_rad`, `mask_solidity`, `w_vis_valid`, `palp_w1_m`, `palp_c_m`, `palp_rho`, `palp_archetype`, `palp_valid`, `verify_torque_diff_nm`, `grasp_width_m`, `grasp_current`, `observed_id_mask`, `changed_id_mask`, `verdict_machine`, `unknown_reason`, `status`, `cycle_s`, `alarm_codes`, `missing_reason`. (실측 불가 `t_sep`·`t_rim_cross`·림 좌표·참 `k`는 실기 필수 필드에서 제외.)
- **시뮬레이션 기록 `records/sim_trials.jsonl`:** `pred_*`, `sim_*` 잠재 참값·세부 접촉·정착·보상 분리 저장.
- **변경 기록 `records/param_changes.csv`:** 변경 시각, 키, 전/후 값, 근거, 승인자.
- **라이브 시연 흐름 (`3–5 min`):**
  1. `0:00–0:30`: 임의 위치 배치·연속 투척 구조 소개 및 초기 빈손 다중 시점 스캔 지도 표시.
  2. `0:30–1:30`: 정상 라운드(분류·신뢰도·ODE 기준해+잔차·능동 투척·동적 `VERIFY` 결과 표시).
  3. `1:30–2:50`: 심사위원이 통을 **임의의 새 위치로 이동·맞교환** → 빈손 재스캔·새 3D 지도·동적 관측 IK 갱신 → 연속 위치 투척·판정.
  4. `2:50–3:30`: 미인식(OOD) 물체 투입 → `HOLD` 및 “분류 불명확 — 투척 보류” 표시(`general` 미전송).
