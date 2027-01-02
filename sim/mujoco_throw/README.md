# MuJoCo / MJX 6-DOF Throwing Simulation (`sim/mujoco_throw/`)

SPEC-410 기반 6-DOF 자유 물체(`freejoint`) + 오픈형 3통(`250 × 250 × 380 mm`) 접촉 + 자세 의존 2차 압력항력(`xfrc_applied`) 시뮬레이션 골격입니다.

## 구성

| 파일 | 역할 |
|---|---|
| `setup_homepc_wsl_env.sh` | `home` PC WSL2 (`Ubuntu-24.04`) 전용 `~/sim-mujoco` 가상환경 설치 및 `env.sh` 생성 |
| `constants.py` | SI 물리 상수, 통 치수, 정착 판정 기준, ODE 회귀 3점, 쿼터니언(`wxyz` ↔ `xyzw`) 변환 |
| `scene.py` | MJX 호환 MJCF 생성기 (`capsule`/`box`/`sphere`/`compound_pet`, mocap 3통, 단일 `<inertial>`) |
| `aero.py` | 자세 의존 2차 압력항력 · 압력중심 편심 토크 · 회전 감쇠 (`NumPy` / `JAX`) |
| `dr.py` | `ρ = 1.225 kg/m³` 결합 제약 Domain Randomization 샘플러 및 검증기 |
| `env.py` | `ThrowSimCPU`(기준 MuJoCo), `ThrowSimMJX`(`impl="jax"`, `lax.scan` + `jit(vmap)`), 정착·관통 판정기 |
| `benchmark.py` | 배치 크기(`64`–`2048`)별 컴파일 시간, 초당 투척 수, env-step/s, 재컴파일 횟수 측정 CLI |
| `tests/` | `REQ-SIM-001`–`004` 단위·회귀 테스트 |

## 규약

- 단위: SI (`m`, `s`, `rad`, `kg`) 전용.
- 쿼터니언: MuJoCo/MJX 내부는 `(w, x, y, z)`, ROS 변환 시 `quat_wxyz_to_xyzw` 사용.
- 속도 프레임: `freejoint` `qvel[0:3]`은 세계 좌표 선속도, `qvel[3:6]`은 몸체 좌표 각속도입니다. 항력·감쇠 토크 계산 시 `omega_world = R @ qvel[3:6]`으로 변환해 `xfrc_applied`에 적용합니다.
- 충돌 프리미티브: MJX `4.2.0` JAX 구현의 `(BOX, CYLINDER)`/`(BOX, ELLIPSOID)` 미지원을 피하기 위해 `capsule`, `box`, `sphere`, `compound_pet`만 사용합니다.
- 디바이스 선택: `mjx.put_model(..., impl="jax")`를 명시하여 ROCm/CUDA/CPU에서 동일 경로로 실행합니다.

## 설치 및 실행 (`home` PC WSL2)

```bash
bash sim/mujoco_throw/setup_homepc_wsl_env.sh
source ~/sim-mujoco/env.sh
python -m pytest -v sim/mujoco_throw/tests/
python -m sim.mujoco_throw.benchmark --batches 64,128,256,512,1024,2048 --duration 1.2
```

`home` PC WSL2(`RX 6700 XT`, `gfx1031`)에서 `env.sh` 기본값은 `SIM_BACKEND=rocm`(`rocm:0` GPU)입니다. `jax-rocm10-plugin 0.12.2` 호환을 위해 `rocm-sdk-device-gfx1030`, `HSA_OVERRIDE_GFX_VERSION=10.3.0`, Triton 우회 `XLA_FLAGS`를 함께 설정합니다. CPU 백엔드가 필요하면 아래와 같이 전환합니다.

```bash
SIM_BACKEND=cpu source ~/sim-mujoco/env.sh
python -c "import jax; print(jax.default_backend(), jax.devices())"
```
