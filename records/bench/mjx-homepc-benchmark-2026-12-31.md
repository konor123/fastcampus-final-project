# MJX 6-DOF 투척 시뮬레이션 벤치마크 (`home` PC WSL2: RX 6700 XT GPU vs CPU)

- **측정 일시 (UTC):** `2026-12-31T14:47Z`–`15:00Z` (클린 비트마스크 최종 비교); 초기 비트마스크 수정 전 CPU 기록(`13:37Z`–`13:49Z`) 별도 표기
- **대상 장비:** `home` PC (`DESKTOP-VQ2KDIU`, WSL2 `Ubuntu-24.04.5 LTS`, 커널 `6.18.33.2-microsoft-standard-WSL2`, 12 CPU 스레드, WSL RAM `15 GiB`, AMD Ryzen 5 7600 + AMD Radeon RX 6700 XT 12 GB `gfx1031`)
- **백엔드:** `rocm:0` (`AMD Radeon RX 6700 XT`, `SIM_BACKEND=rocm`) 및 `cpu:0` (`SIM_BACKEND=cpu`) — `legionpc` RTX 5070 Ti GPU 벤치마크(`records/bench/mjx-throughput.md`, 대기)와 별개 기록
- **가상환경:** `/home/user/sim-mujoco/.venv` (`5.9 GB`, `rocm-sdk-device-gfx1030` 추가 포함; 기존 `~/genesis-wsl` `16 GB`·`~/yolo-rocm` `7.1 GB` 미변경)

## 1. 설치 버전

| 패키지 | 버전 |
|---|---|
| `Python` | `3.12.3` |
| `mujoco` / `mujoco-mjx` | `4.2.0` / `4.2.0` |
| `jax` / `jaxlib` | `0.12.2` / `0.12.2` |
| `jax-rocm10-plugin` / `jax-rocm10-pjrt` | `0.12.2.dev20261220+rocm10.4.0a20261221` |
| `rocm-sdk-{core,libraries,device-gfx1030,device-gfx1031}` | `10.4.0a20261231` |
| `flax` / `optax` | `0.12.12` / `0.2.9` |
| `numpy` / `scipy` / `onnxruntime` / `pytest` | `2.6.0` / `1.18.1` / `1.32.0` / `9.2.0` |

## 2. PyTorch/Genesis TheRock 대비 JAX/MJX GPU 차이 및 해결

- **PyTorch(`~/yolo-rocm`)·Genesis(`~/genesis-wsl`)가 바로 동작한 이유:** PyTorch는 `TORCH_DISABLE_NATIVE_JIT=1`/`AOT=1`로 Triton을 우회해 네이티브 `rocBLAS`(`TensileLibrary_*_gfx1031.*`)로 실행했고, Genesis는 `ld.lld`로 HIP 커널을 직접 컴파일했다.
- **JAX/XLA(`jax-rocm10-plugin 0.12.2`) 초기 차단 원인:**
  1. StreamExecutor가 `gfx1031`을 미지원으로 거부(지원 목록에 `gfx1030` 포함, `gfx1031` 제외).
  2. `HSA_OVERRIDE_GFX_VERSION=10.3.0` 적용 시 Triton 경로가 `unsupported target: 'gfx1030'`으로 실패하고, `--xla_gpu_enable_triton_gemm=false` 단독 설정 시 `GEMM is not supported by cublasLt and legacy cublas fallback is removed.`가 발생.
  3. Triton 패스를 우회해도 `rocm-sdk-device-gfx1031`만 설치된 상태에서는 `rocblas_strsm_batched`가 `gfx1030` 커널 부재(`hipErrorInvalidKernelFile:218`)로 종료.
- **활성화 구성 (`~/sim-mujoco/env.sh` 기본값 `SIM_BACKEND=rocm`):**
  - `rocm-sdk-device-gfx1030==10.4.0a20261231` 추가 설치.
  - `HIP_VISIBLE_DEVICES=1` (`ROCR_VISIBLE_DEVICES`·`JAX_PLATFORMS` 해제), `HSA_OVERRIDE_GFX_VERSION=10.3.0`.
  - `XLA_FLAGS="--xla_gpu_autotune_level=0 --xla_gpu_enable_triton_gemm=false --xla_gpu_gemm_rewrite_size_threshold=1000000000 --xla_gpu_experimental_enable_fusion_block_level_rewriter=false --xla_disable_hlo_passes=triton-softmax-rewriter,triton-gemm-rewriter,scan-rewriter-triton"`.
- **EGL 헤드리스 렌더링:** `MUJOCO_GL=egl` 정상 (`shape=(120, 160, 3)`, `mean=99.62359375`).

## 3. 충돌 비트마스크 수정 및 정밀도·접촉 검증 (`REQ-SIM-001`–`004`)

- **결함 수정 (`sim/mujoco_throw/scene.py`):** 초기 기본값 `contype="1" conaffinity="1"` 상태에서 3개 mocap 통 바닥(`z = −0.760`)과 `ground_plane`(`z = −0.760`)이 매 스텝 정적 충돌(`active_contacts = 26`, `efc_force_sum = 3.3×10¹³ N`)을 일으켜 `float32` 접촉 풀이 오차(`53.5 mm` 바닥 침투)와 속도 저하를 유발했다. 시편 `<geom>`을 `contype="1" conaffinity="2"`, 통·바닥을 `contype="2" conaffinity="1"`로 분리해 제거했다.
  - 수직 낙하 대조(`sphere`, `r=0.025`, `Euler`, `duration=0.8 s`): 수정 전 CPU/GPU 차 `53.5 mm` → 수정 후 CPU/GPU 모두 `final_z = −0.725106 m` (`outcome = IN_sim`), 최대 궤적 차 **`0.0005 mm`**.
- **전체 테스트 (`pytest -v sim/mujoco_throw/tests/`):**
  - **RX 6700 XT GPU (`rocm:0`):** **`17 passed, 6 warnings`** (`315.29 s`).
  - **CPU (`cpu:0`, `SIM_BACKEND=cpu`):** **`17 passed, 6 warnings`** (`61.55 s`; 수정 전 `207.30 s` 대비 **`3.4×` 단축**).
  - 경고 `6`건은 모두 MJX `scan.py:408`의 `np.append` `FutureWarning`.
- **ODE 3점 회귀 (`θ = 20°`, `k_nom = 0.15 /m`, `dt = 0.5 ms`, CPU MuJoCo 기준):**

| `d / h` (`m`) | `RK4` `x` (`m`) | `RK4` 오차 (`mm`) | `RK4` `Δt` (`ms`) | `Euler` `x` (`m`) | `Euler` 오차 (`mm`) | `Euler` `Δt` (`ms`) |
|---|---:|---:|---:|---:|---:|---:|
| `0.32 / 0.28` | `0.319992` | `−0.0085` | `−0.0104` | `0.319657` | `−0.3431` | `−0.3053` |
| `0.51 / 0.37` | `0.509980` | `−0.0196` | `−0.0195` | `0.509516` | `−0.4841` | `−0.3228` |
| `0.72 / 0.14` | `0.719942` | `−0.0583` | `−0.0195` | `0.718991` | `−1.0091` | `−0.3975` |

- GPU(`rocm:0`) `RK4` `0.51 / 0.37` 오차: `x = 0.509981 m` (`−0.0194 mm`, CPU와 `0.0002 mm` 차).
- **유효 반발계수:** 바닥 `e = 0.0885` (`solref=(0.004, 0.65)`), 벽 `e = 0.2182` (`solref=(0.004, 0.35)`).
- **얇은 벽 관통 감사 (`3.5 m/s`, `dt = 0.5 / 0.25 / 0.125 ms`):** 관통 `0`건.

## 4. 클린 비트마스크 동일 조건 벤치마크 (`shape=capsule`, `dt=0.0005 s`, `duration=1.2 s`, `n_steps=2400`, `repeats=2`, `cap=45 s`)

### 4.1 `Euler`: RX 6700 XT GPU (`rocm:0`) vs CPU (`cpu:0`)

| Batch | Backend | Compile+1st (s) | Steady mean (s) | Throws/s | Env-steps/s | Recompiles | Tunnels | `IN` / `EXIT` | 상대 속도 |
|---:|---|---:|---:|---:|---:|---:|---:|---|---:|
| `64` | GPU (`rocm:0`) | `23.77` | `19.63` | `3.26` | `7824.4` | `1/0` | `0` | `6 / 58` | CPU `1.07×` |
| `64` | CPU (`cpu:0`) | `21.36` | `18.33` | `3.49` | `8380.2` | `1/0` | `0` | `6 / 58` | 기준 |
| `128` | GPU (`rocm:0`) | `43.31` | `39.31` | `3.26` | `7815.2` | `1/0` | `0` | `8 / 120` | CPU `1.08×` |
| `128` | CPU (`cpu:0`) | `39.49` | `36.39` | `3.52` | `8441.7` | `1/0` | `0` | `8 / 120` | 기준 |
| `256` | GPU (`rocm:0`) | `152.27` | `146.69` | `1.75` | `4188.3` | `1/0` | `0` | `27 / 229` | CPU `2.44×` |
| `256` | CPU (`cpu:0`) | `62.77` | `60.15` | **`4.26`** | **`10215.1`** | `1/0` | `0` | `27 / 229` | 기준 |

- GPU `512`–`2048`은 `batch=256` 정상 시간(`146.69 s`)이 `45.0 s` 상한을 초과해 자동 생략됨.

### 4.2 `RK4`: RX 6700 XT GPU (`rocm:0`) vs CPU (`cpu:0`)

| Batch | Backend | Compile+1st (s) | Steady mean (s) | Throws/s | Env-steps/s | Recompiles | Tunnels | `IN` / `EXIT` | 상대 속도 |
|---:|---|---:|---:|---:|---:|---:|---:|---|---:|
| `64` | GPU (`rocm:0`) | `75.41` | `67.52` | `0.95` | `2274.9` | `1/0` | `0` | `8 / 56` | CPU `1.07×` |
| `64` | CPU (`cpu:0`) | `69.11` | `62.90` | **`1.02`** | **`2442.1`** | `1/0` | `0` | `8 / 56` | 기준 |

- GPU `128`–`512`는 `batch=64` 정상 시간(`67.52 s`)이 `45.0 s` 상한을 초과해 자동 생략됨.
- **결과 일치성:** 동일 시드 `512`건(`Euler` `64+128+256`, `RK4` `64`) 전부 GPU/CPU 판정 분포(`IN`/`WRONG_BIN`/`ENTER_THEN_EXIT`/`MISS`) 완전 일치, 관통 `0`건, 유한값 `True`.
- **실무 해석:** RX 6700 XT(`rocm:0`) GPU 가속이 정상·정확하게 동작하지만, `jax-rocm10-plugin 0.12.2`에서 Triton 융합을 비활성화한 상태와 WSL2 DXG 커널 실행 오버헤드 때문에 본 소형 강체(`n_body=5`) 장면에서는 **`cpu:0`이 `batch=64`–`128`에서 `1.07`–`1.08×`, `batch=256`에서 `2.44×` 더 빠르다.** `env.sh`는 GPU 검증용 기본값(`SIM_BACKEND=rocm`)을 유지하되 실전 로컬 배치 실행에서는 `SIM_BACKEND=cpu` 사용을 권장한다.
- **`1.2 s` 단축 창 참고:** 착지 후 `0.25 s` 정착 판정 전에 창이 끝나 `ENTER_THEN_EXIT` 비중이 높으므로, 후속 학습/평가 롤아웃에서는 `duration ≥ 1.5–2.0 s`를 권장한다.
- **(참고) 비트마스크 수정 전 초기 CPU 기준선:** `RK4 batch=64` `139.37 s`(`0.46 throws/s`), `Euler batch=64/128/256` `38.37 / 56.74 / 124.10 s`(`1.67 / 2.26 / 2.06 throws/s`).
