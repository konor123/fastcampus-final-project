# 공기저항 탄도·관절/그리퍼 제어·비전+촉각 베이지안 밀도 추정 수식 명세

- 버전: `v1.0` (`2027-01-02`)
- 기준 명세: [SPEC-400](../specs/SPEC-400-throwing-control.md) `v0.4`, [SPEC-410](../specs/SPEC-410-sim-rl.md), [PLAN.md](../PLAN.md) 2.1–2.5, 4.5, 5절
- 범위: 내부 SI 단위(`m`, `s`, `rad`, `kg`, `N`) 기반 이중 밀도 베이지안 사후분포, 2D/3D 2차 압력항력 RK4 탄도, E0509 일반 6축 기구학 및 `WHIP-C45-E5`·`WHIP-LONG-Y` 파라미터화 스윙, 4축 잔차·편향 공동 사영, RH-P12-RN(A) 파지·3점 능동 촉진·단일 원자 `FC16(275..283)` 릴리즈 제어.

---

## 1. 좌표계·변환 체인·기호 규약

동차변환 $T_{A\_B}$는 좌표계 $B \to A$ 변환을 뜻하며, Doosan 제어기 단위(`mm`, `deg`, 내인성 `ZYZ` Euler)와 SI 단위 변환은 `sort_motion/motion_adapter.py` 한 곳에서만 수행한다.

$$T_{\text{base\_mouth}} = T_{\text{base\_ee}}(t_{\text{capture}})\, T_{\text{ee\_cam}}\, T_{\text{cam\_marker}}\, T_{\text{marker\_mouth}}$$

- `base`: 로봇 베이스 원점(REP-103: $+X$ 전방, $+Y$ 좌측, $+Z$ 상방).
- `link_6`: E0509 플랜지 원점(제어기 TCP 미설정 시 `posx` 기준).
- `tcp_grasp`: `link_6` 대비 $z_{\text{tcp}} = +0.1656\,\text{m}$ (`DEFAULT_TCP_Z_OFFSET_M`).
- `bin_<id>_mouth`: 목표 입구 중심 $\mathbf{g} = [g_x, g_y, g_z]^\top \in \mathbb{R}^3$, 입구 법선 $\hat{\mathbf{n}} \in \mathbb{S}^2$ (수평 배치 시 $[0, 0, 1]^\top$), 내경 $W_{\text{bin}} = 0.250\,\text{m}$ (내측 반폭 $a = 0.125\,\text{m}$, 깊이 $D = 0.380\,\text{m}$).
- 배치 극좌표: $R_{\text{bin}} = \sqrt{g_x^2 + g_y^2}$, $\psi = \operatorname{atan2}(g_y, g_x)$.

| 기호 | 의미 | 단위 |
|---|---|---|
| $\rho_{\text{air}}$ | 공기 밀도 (`1.225`) | $\text{kg/m}^3$ |
| $g$ | 중력 가속도 (`9.81`) | $\text{m/s}^2$ |
| $C_d$ | 압력항력계수 | 무차원 |
| $\sigma$ | 속빈 용기(`shell`) 표면밀도 | $\text{g/m}^2$ |
| $\rho_{\text{bulk}}$ | 채움형(`bulk`) 부피밀도 | $\text{kg/m}^3$ |
| $k_{\text{drag}}$ | 질량 정규화 2차 항력 계수 $\tfrac{1}{2}\rho_{\text{air}} C_d A_{\text{eff}} / m$ | $\text{m}^{-1}$ |
| $C_{\text{comp}}$ | 촉각 변위 컴플라이언스 $(w_1 - w_2) / (I_2 - I_1)$ | $\text{mm/mA}$ |
| $\rho_{\text{rec}}$ | 능동 후퇴 재접촉 탄성 복원율 $(w_3 - w_2) / (w_1 - w_2)$ | 무차원 |
| $L = \tau_{\text{lead}}$ | 총 선행시간 $t^* - t_{\text{cmd}}$ (양의 $\Delta t_{\text{lead}}$는 조기 개방) | $\text{s}$ |
| $v_s$ | 스윙 속도 스케일 (`vel_scale`) | 무차원 |

---

## 2. 비전+촉각 이중 밀도 모델 및 연속 베이지안 사후분포

구현: `src/sort_perception/sort_perception/core/physical_prior.py` (`estimate_density_posterior`, `BAYESIAN_REGIME_SPECS`).

### 2.1 3D 기하 복원 및 이중 밀도 질량 모델

원해상도 `mask_full`에서 추출한 폭 $w_{\text{vis}}$와 촉각 1차 접촉 폭 $w_{\text{touch}} = w_1$로 투명 PET 라벨 전용 마스크를 판정한다.

$$w_{\text{vis\_valid}} = \neg\bigl(w_{\text{touch}} > w_{\text{vis}} + 10\,\text{mm}\bigr)$$

유효 폭이 무효화되면 $D = w_{\text{touch}}$로 대체한다. 3D 복원된 외피 볼록 표면적 $S_{\text{convex}}$, 유효 외피 면적 $S_{\text{shell}}$, 내부 부피 $V$로부터 코시 평균 투영면적 $A_{\text{eff}} = S_{\text{convex}} / 4$를 얻고, 자세 변동 투영 계수를 $\eta_A \in [\max(A_{\min}/A_{\text{eff}}, 0.85),\ \min(A_{\max}/A_{\text{eff}}, 1.15)]$로 둔다.

재질 구조에 따라 물성 파라미터 $\theta_z$의 질량·등가 부피밀도·항력 관계식을 이중 모델로 분리한다.

1. **속빈 용기 모델 (`shell`: 캔, PET, 종이컵, 접힌 상자), $\theta_z = \sigma_z\ [\text{g/m}^2]$:**
   $$m_{\text{g}} = \sigma_z S_{\text{shell},z}, \qquad \rho_{\text{eq}} = \frac{m_{\text{g}}}{1000\, V_z}\ [\text{kg/m}^3], \qquad k_{\text{drag}} = \frac{\rho_{\text{air}} A_{\text{eff},z}}{2 \times 10^{-3} S_{\text{shell},z}}\,\frac{C_{d,z}\eta_{A,z}}{\sigma_z}$$
2. **채움형/다공질 모델 (`bulk`: 구긴 종이공, PU 스펀지, 미상), $\theta_z = \rho_{\text{bulk},z}\ [\text{kg/m}^3]$:**
   $$m_{\text{g}} = 1000\, \rho_{\text{bulk},z} V_z, \qquad \rho_{\text{eq}} = \rho_{\text{bulk},z}, \qquad k_{\text{drag}} = \frac{\rho_{\text{air}} A_{\text{eff},z}}{2 V_z}\,\frac{C_{d,z}\eta_{A,z}}{\rho_{\text{bulk},z}}$$

### 2.2 로그정규 켤레 사후 갱신 및 혼합 분포

각 원형 $z$의 90% 문헌 구간 $[\theta_{\text{lo},z}, \theta_{\text{hi},z}]$ ($z_{0.95} = 1.6448536$)를 $u = \ln \theta_z$의 정규 사전분포로 변환한다.

$$\mu_{0,z} = \ln \theta_{\text{nom},z}, \qquad s_{0,z} = \frac{\ln \theta_{\text{hi},z} - \ln \theta_{\text{lo},z}}{2 z_{0.95}}$$

유효 능동 촉진 관측 $y_c = \ln(\max(C_{\text{comp}}, 0.005))$에 대해 로그-선형 탄성 관측 우도를 적용한다.

$$y_c \mid u, z \sim \mathcal{N}\!\bigl(\ln c_{0,z} - \beta_z (u - \mu_{0,z}),\ \tau_{c,z}^2\bigr)$$

이는 정규 사전분포와 정확히 켤레(conjugate)이므로 해석적 사후분포 및 주변 우도를 닫힌 형식으로 얻는다.

$$\Lambda_z = \frac{1}{s_{0,z}^2} + \frac{\beta_z^2}{\tau_{c,z}^2}, \qquad s_{\text{post},z} = \Lambda_z^{-1/2}, \qquad \mu_{\text{post},z} = \mu_{0,z} - s_{\text{post},z}^2\,\frac{\beta_z}{\tau_{c,z}^2}(y_c - \ln c_{0,z})$$

$$\ln p(y_c \mid z) = \ln \mathcal{N}\!\bigl(y_c;\ \ln c_{0,z},\ \tau_{c,z}^2 + \beta_z^2 s_{0,z}^2\bigr)$$

강체가 아니며(`is_rigid = False`) 유효 복원율 $\rho_{\text{rec}}$가 정의될 때($c \ge \delta$), $\tilde{\rho}_{\text{rec}} = \operatorname{clip}(\rho_{\text{rec}}, 0, 1)$의 우도를 가산한다.

$$\ln p(\tilde{\rho}_{\text{rec}} \mid z) = \ln \mathcal{N}\!\bigl(\tilde{\rho}_{\text{rec}};\ \mu_{\rho,z},\ \tau_{\rho,z}^2\bigr)$$

비전 사전 확률 $\pi_z$(클래스·`solidity`·`cap_blob_hint`·`other` 세부 유형 단서 반영)로부터 원형 사후 가중치를 log-sum-exp로 정규화한다.

$$w_z = \frac{\pi_z\, p(y_c \mid z)\, p(\tilde{\rho}_{\text{rec}} \mid z)}{\sum_{j} \pi_j\, p(y_c \mid j)\, p(\tilde{\rho}_{\text{rec}} \mid j)}, \qquad H = -\sum_z w_z \ln w_z$$

각 원형별 항력계수 $k_{\text{drag}} \mid z$의 로그정규 모수는 오차 전파로 닫힌 형식에 따라 계산된다.

$$\mu_{\ln k, z} = \ln K_{\text{geom}, z} + \ln C_{d,\text{nom},z} + \frac{\ln\eta_{A,\text{lo},z} + \ln\eta_{A,\text{hi},z}}{2} - \mu_{\text{post},z}$$

$$s_{\ln k, z} = \sqrt{s_{\text{post},z}^2 + s_{\ln C_d, z}^2 + s_{\ln \eta_A, z}^2}$$

전체 사후분포는 혼합 로그정규분포 $p(k_{\text{drag}} \mid \text{vis}, \text{tac}) = \sum_z w_z\,\text{LogNormal}(\mu_{\ln k, z}, s_{\ln k, z}^2)$이며, 다음을 산출한다.

- 분위수 $[k_{\text{lo}}, k_{\text{med}}, k_{\text{hi}}]$: 55회 이분탐색으로 $\sum_z w_z \Phi\bigl((\ln k - \mu_{\ln k, z}) / s_{\ln k, z}\bigr) = p$를 풀이($p \in \{0.05, 0.50, 0.95\}$).
- 모멘트: $E[X] = \sum_z w_z \exp(\mu_z + \tfrac{1}{2}s_z^2)$, $\text{Std}[X] = \sqrt{\sum_z w_z \exp(2\mu_z + 2s_z^2) - E[X]^2}$.
- 등확률 분위수 구적법(`n_quadrature = 25`): $q_j = (j + 0.5)/N$, 가중치 $1/N$으로 RK4 착지 확률 적분에 직접 전달한다.

### 2.3 초기 촉각 우도 파라미터 (`BAYESIAN_REGIME_SPECS`, Step 2 실측 전 초기값)

| 원형 키 | 모델 | $\sigma\ [\text{g/m}^2]$ 또는 $\rho_{\text{bulk}}\ [\text{kg/m}^3]$ | $C_d$ (`lo/nom/hi`) | $c_0$ (`mm/mA`) | $\beta_z$ | $\tau_{c,z}$ | $\mu_{\rho,z} \pm \tau_{\rho,z}$ |
|---|---|---|---|---:|---:|---:|---:|
| `can_aluminum_std` | `shell`/`cylinder` | `350 / 405 / 465` | `0.68 / 0.80 / 0.95` | `0.012` | `1.00` | `0.50` | `0.35 ± 0.25` |
| `can_dented` | `shell`/`cylinder` | `350 / 405 / 465` | `0.70 / 0.82 / 0.98` | `0.025` | `1.00` | `0.55` | `0.25 ± 0.20` |
| `pet_thin_water` | `shell`/`cylinder` | `180 / 215 / 255` | `0.70 / 0.82 / 0.95` | `0.160` | `1.50` | `0.45` | `0.25 ± 0.18` |
| `pet_csd_medium` | `shell`/`cylinder` | `385 / 445 / 505` | `0.70 / 0.82 / 0.95` | `0.045` | `1.50` | `0.45` | `0.45 ± 0.20` |
| `pet_thick_sports` | `shell`/`cylinder` | `450 / 540 / 640` | `0.68 / 0.80 / 0.92` | `0.015` | `1.50` | `0.45` | `0.30 ± 0.25` |
| `pet_sealed_air_spring` | `shell`/`cylinder` | `210 / 330 / 460` | `0.70 / 0.82 / 0.95` | `0.030` | `0.35` | `0.55` | `0.88 ± 0.12` |
| `pet_crushed` | `shell`/`cylinder` | `190 / 320 / 480` | `0.70 / 0.85 / 0.98` | `0.080` | `1.40` | `0.50` | `0.35 ± 0.20` |
| `other_paper_cup` | `shell`/`frustum` | `260 / 360 / 480` | `0.78 / 0.90 / 1.05` | `0.065` | `1.40` | `0.45` | `0.30 ± 0.18` |
| `other_folded_box` | `shell`/`box` | `350 / 650 / 1150` | `0.80 / 0.95 / 1.10` | `0.018` | `1.30` | `0.50` | `0.30 ± 0.20` |
| `other_crumpled_paper` | `bulk`/`ellipsoid` | `40 / 95 / 200` | `0.45 / 0.55 / 0.65` | `0.060` | `1.60` | `0.35` | `0.25 ± 0.18` |
| `other_pu_sponge` | `bulk`/`box` | `16 / 24 / 38` | `0.82 / 0.95 / 1.08` | `0.200` | `1.20` | `0.40` | `0.90 ± 0.10` |
| `other_general_unknown` | `bulk`/`ellipsoid` | `24 / 80 / 190` | `0.50 / 0.75 / 1.00` | `0.070` | `1.20` | `0.70` | `0.45 ± 0.30` |

---

## 3. 공기저항(2차 압력항력) 탄도 방정식 및 착지 포락선 게이트

구현: `src/sort_motion/sort_motion/core/ballistics.py`, `src/sort_motion/sort_motion/core/planner.py`.

### 3.1 3D/2D 운동방정식 및 RK4 수치 적분

상대 유동 속도 $\mathbf{v}_{\text{rel}} = \mathbf{v} - \mathbf{v}_{\text{air}}$에 대해:

$$\dot{\mathbf{p}} = \mathbf{v}, \qquad \dot{\mathbf{v}} = -g\,\mathbf{e}_z - k_{\text{drag}}\|\mathbf{v}_{\text{rel}}\|\,\mathbf{v}_{\text{rel}}$$

4차 Runge-Kutta(`dt = 0.0005 s`)로 전방 적분한다. 임의 기울어진 입구 평면($\mathbf{g}$, 단위 법선 $\hat{\mathbf{n}}$)의 부호 거리 $s(t) = \hat{\mathbf{n}}^\top(\mathbf{p}(t) - \mathbf{g})$가 하강 교차($s_n \ge 0 > s_{n+1}$ 이고 $\hat{\mathbf{n}}^\top\mathbf{v}_{n+1} < 0$)하면 선형 보간 계수 $\alpha = s_n / (s_n - s_{n+1})$로 착지 시각·위치·속도를 구한다.

- **무항력 닫힌 해 (`k = 0`, 회귀 기준):**
  $$v_{0,\text{vac}} = \frac{d}{\cos\theta}\sqrt{\frac{g}{2(h + d\tan\theta)}} \qquad (\cos\theta > 0,\ h + d\tan\theta > 0)$$
- **역탄도 이분탐색 (`solve_v0_for_target`):** $v_0 \in [0.05, 8.0]\,\text{m/s}$ 구간에서 `45`회 이분탐색으로 $x = d$ 교차 높이 잔차 $|z(d) + h| \le 5\,\text{mm}$ 및 $v_z(d) < 0$를 검증한다.
- **SPEC-400 6점 회귀 기준 (`θ = 20°`, `k_nom = 0.15 /m`, `dt = 0.5 ms`):**
  `(d, h) = (0.32, 0.28)` → `1.19778 / 1.21968 m/s`, `(0.51, 0.37)` → `1.61255 / 1.65870 m/s`, `(0.72, 0.14)` → `2.67622 / 2.77894 m/s`.

### 3.2 국소 탄도 민감도 및 사후 착지 확률 게이트

중앙 유한차분으로 $\partial r / \partial v_0$, $\partial r / \partial \theta$, $\partial r / \partial k$, $\partial t_f / \partial k$를 산출하고 항력 변화 1단위당 속도 보상 계수를 구한다.

$$\left.\frac{\mathrm{d}v_0}{\mathrm{d}k}\right|_{r=\text{const}} \approx -\frac{\partial r / \partial k}{\partial r / \partial v_0}$$

베이지안 사후 구적 점쌍 $\{(k_j, w_j)\}_{j=1}^{N}$과 물체 반폭 $b_{\text{obj}} = w/2$를 반영한 유효 입구 반폭 $a_{\text{eff}} = \max(0.010,\ a - b_{\text{obj}})$으로 착지 포락선 게이트(`evaluate_posterior_landing_envelope`)를 판정한다.

$$S_{\text{spread}} = |r(k_{\text{lo}}) - r(k_{\text{hi}})| \le 0.80 W_{\text{bin}}, \qquad E_{\max} = \max\bigl(|r(k_{\text{lo}}) - R_{\text{bin}}|,\ |r(k_{\text{hi}}) - R_{\text{bin}}|\bigr) \le 0.45 W_{\text{bin}}$$

$$P_{\text{in}} = \sum_{j=1}^{N} w_j\,\mathbb{I}\!\bigl(|r(k_j) - R_{\text{bin}}| \le a_{\text{eff}}\bigr) \ge 0.80$$

세 조건을 모두 만족하면 `THROW`, 미달이고 촉진 전이면 `PALPATE_REQUIRED`, 촉진 후에도 미달이거나 명목해 불가면 `HOLD`로 분기한다.

---

## 4. E0509 관절 제어 공식 (일반 6축 기구학 + 실기 스윙 + 4축 잔차 사영)

구현: `src/sort_motion/sort_motion/core/kinematics.py`, `src/sort_motion/sort_motion/core/profiles.py`, `src/sort_motion/sort_motion/core/planner.py`, `src/sort_motion/sort_motion/core/refine.py`.

### 4.1 일반 6축 기하학적 야코비안 및 이탈 속도 역산

시편 질량중심이 TCP(`link_6 + [0, 0, z_tcp]`) 기준 $\hat{\mathbf{r}}$에 있을 때, $\mathbf{r}_w = R_{\text{tcp}}(\mathbf{q})\hat{\mathbf{r}}$ 및 $6 \times 6$ 기하학적 야코비안 $J(\mathbf{q}) = [J_v(\mathbf{q})^\top, J_\omega(\mathbf{q})^\top]^\top$에 대해:

$$J_{v,i} = \mathbf{z}_i \times (\mathbf{p}_{\text{tcp}} - \mathbf{o}_i), \qquad J_{\omega,i} = \mathbf{z}_i$$

$$\mathbf{p}_r = \mathbf{p}_{\text{tcp}}(\mathbf{q}) + \mathbf{r}_w, \qquad \mathbf{v}_r = J_v(\mathbf{q})\dot{\mathbf{q}} + \bigl(J_\omega(\mathbf{q})\dot{\mathbf{q}}\bigr) \times \mathbf{r}_w = J_{\text{com}}(\mathbf{q})\dot{\mathbf{q}}, \qquad J_{\text{com}} = J_v - [\mathbf{r}_w]_\times J_\omega$$

목표 이탈 선속도 $\mathbf{v}_{r,\text{des}}$를 만드는 가중 감쇠 최소노름 관절 속도 역산(`solve_joint_vel_for_release_v`):

$$\dot{\mathbf{q}} = W^{-1} J_{\text{com}}^\top \bigl(J_{\text{com}} W^{-1} J_{\text{com}}^\top + \lambda^2 I_3\bigr)^{-1} \mathbf{v}_{r,\text{des}}$$

실행 가능 조건: $\max_i |\dot{q}_i| / \dot{q}_{i,\max} \le 1.0$, $\|J_{v,\text{fl}}(\mathbf{q})\dot{\mathbf{q}}\| \le 2.45\,\text{m/s}$ (`global-normal` `2500 mm/s` 안전 마진), $\|\mathbf{v}_r - \mathbf{v}_{r,\text{des}}\| \le 0.02\,\text{m/s}$.

### 4.2 실기 파라미터화 스윙 (`WHIP-C45-E5`, `WHIP-LONG-Y`)

방위각은 횡방향 오프셋 `0.000 mm` 대칭성에 따라 $J_1 = \operatorname{atan2}(g_y, g_x)$로 정렬하고 $J_1 \in [40^\circ, 140^\circ]$를 강제한다.

- **궤적 시간 스케일링:**
  $$T(v_s) = T_{\text{ref}}\,\frac{v_{s,\text{max}}}{v_s}$$
  - `WHIP-C45-E5`: $v_s \in [0.22, 0.76]$, $T_{\text{ref},76} = 0.950\,\text{s}$, $J_2:-45^\circ \to 5^\circ$, $J_3:45^\circ \to 85^\circ$, $J_5:-95^\circ \to -10^\circ$, $J_6 = +90^\circ$.
  - `WHIP-LONG-Y`: $v_s \in [0.45, 0.88]$, $T_{\text{ref},88} = 1.12\,\text{s}$, $J_2:20^\circ \to 55^\circ$, $J_3:-60^\circ \to 10^\circ$, $J_5:-120^\circ \to 10^\circ$, 기본 $J_6 = -90^\circ$ (비전 `mask_j6_mode_hint` 또는 PET 걸림 회피 시 `j6_deg_override = +90°` 적용).
- **속도·가속도 명령:**
  $$\text{vel}_j(v_s) = \operatorname{round}(\dot{q}_{j,\max} v_s), \qquad \text{acc}_j(v_s) = \operatorname{round}\!\left(\ddot{q}_{j,\text{def}}\, v_s \frac{v_s}{v_{s,\max}}\right) \qquad (j \in \{2, 3, 5\})$$
- **이탈 상태 (속도 보정 계수 $v_{\text{gain}}, v_{\text{eff}}$ 반영):**
  $$\mathbf{v}_{\text{rel}}(u, v_s) = v_{\text{eff}}\, v_{\text{gain}}\, \frac{1}{T(v_s)}\frac{\mathrm{d}\mathbf{p}_{\text{com}}(u)}{\mathrm{d}u}, \qquad \theta_{\text{rel}} = \operatorname{atan2}(v_z, v_r)$$
- **플랜지 속도 가드:** `WHIP-LONG-Y` $v_{\text{fl,peak}} \le 2.38\,\text{m/s}$, Stage A 검증 $< 2.45\,\text{m/s}$.
- **Stage A 폐루프 보정 (`refine_plan_from_stage_a`):** 100 Hz 실측 관절 로그로부터 $T_{\text{ref,meas}} = T_{\text{move}}(v_{s,A}/v_{s,\max})$, $v_{\text{gain,meas}} = \operatorname{clip}(v_{\text{act}} / v_{\text{ref}}(u_{\text{act}}), 0.75, 1.30)$, $\tau_{\text{lead,eff}} = \tau_{\text{drl,lag}} + \tau_{\text{grip}}$를 갱신해 Stage B 계획을 재풀이한다.

### 4.3 4축 잔차·전역 편향 공동 사영 (`project_throw_action_4dof`)

명목해 $(v_0, \theta_0, \phi_0, L_0)$에 잔차 $(\Delta v, \Delta\theta, \Delta\phi, \Delta t_{\text{lead}})$와 실기 이진 적응 편향 $(\delta v_{\text{bias}}, \delta t_{\text{lead}})$을 결합한다.

$$v_{\text{des}} = v_0 + \Delta v + \delta v_{\text{bias}}, \quad \theta_{\text{des}} = \theta_0 + \Delta\theta, \quad \phi_{\text{des}} = \operatorname{wrap}(\phi_0 + \Delta\phi), \quad L_{\text{des}} = L_0 + \Delta t_{\text{lead}} + \delta t_{\text{lead}}$$

실행 가능 스플라인/스윙 다양체 $(u_{\text{rel}}, v_s, J_1, L)$ 위에서 공동 사영 문제를 풀어 `residual_raw`, `bias`, `applied_action`, `projection_error`, `projection_norm`을 분리 저장한다.

$$(u_{\text{rel}}^*, v_s^*, L^*) = \arg\min_{(u, v_s, L)\in\mathcal{F}} \sqrt{\left(\frac{v(u, v_s) - v_{\text{des}}}{0.15}\right)^2 + \left(\frac{\theta(u) - \theta_{\text{des}}}{4.0^\circ}\right)^2 + \left(\frac{\operatorname{wrap}(J_1 - \phi_{\text{des}})}{3.0^\circ}\right)^2 + \left(\frac{L - L_{\text{des}}}{0.015}\right)^2}$$

여기서 $\mathcal{F}$는 $v_s \in [v_{s,\min}, v_{s,\max}]$, $v_{\text{fl}} \le 2.38\,\text{m/s}$, $L \in [0.05,\ (u - 0.04)T(v_s)]$, `TRIG_J5` 각도 한계를 동시에 만족하는 집합이다.

---

## 5. RH-P12-RN(A) 그리퍼 제어 공식 (촉진·히스테리시스·원자 릴리즈)

구현: `src/sort_motion/sort_motion/core/gripper_control.py`, `src/sort_motion/sort_motion/core/registers.py`, `src/sort_motion/sort_motion/core/drl.py`, `src/sort_task/sort_task/core/palpation.py`.

### 5.1 폭·높이 사상 및 3점 능동 촉진(쪼물딱) 히스테리시스

10구간 양방향 실측 보정표(`cal_table`) 제공 시 선형 보간을 사용하고, 미실측 시 명목 선형식($W_{\max} = 106\,\text{mm}$, $p_{\text{closed}} = 740\,\text{pulse}$)을 사용한다.

$$w(p) = W_{\max}\,\operatorname{clip}\!\left(1 - \frac{p}{p_{\text{closed}}},\ 0,\ 1\right)$$

`1181:1` 비역구동 감속기 특성상 Mode 5 전류만 낮춰서는 하중이 해소되지 않으므로, 단일 DRL(`render_palpate_drl`)에서 탁상 지지 상태로 3점 계측을 수행한다.

1. 기존 `Profile_Velocity`(주소 `280..281`)와 `mid_ram`(`276..281`) 백업.
2. 점 1($I_1$, 목표 $p_{\text{tgt}}$) 정착 계측: $(p_1, \text{cur}_1)$, $w_1 = w(p_1)$.
3. 점 2($I_2 > I_1$, 변위 하드 상한 $p_{\text{cap}} = \min(1150, p_1 + \Delta p_{\text{cap}})$) 정착 계측: $(p_2, \text{cur}_2)$, $w_2 = w(p_2)$.
4. 능동 후퇴(`FC16(275..283)` 원자 프레임, $p_{\text{ret}} = \max(0, p_1 - \Delta p_{\text{ret}})$) 후 동일 닫힘 방향·동일 $I_1$ 재접촉(점 3): $p_3$, $w_3 = w(p_3)$.
5. 원래 `Profile_Velocity` 복구 및 재읽기 검증(`vel_restored = 1`).
6. `16..23` 출력 레지스터에 무손실 패킹(12비트 펄스 3개 + 플래그 4비트 + `int16` `cur2_ma` + 근사 `cur1_ma`).

파생 물성 지표 및 폴백 조건(`δ = 1.2 mm` 초기값, 실측 `3σ` 갱신 대기):

$$c = w_1 - w_2, \qquad C_{\text{comp}} = \frac{\max(0, c)}{I_2 - I_1}, \qquad \rho_{\text{rec}} = \begin{cases} \text{None (강체/미끄럼 특이점 회피)}, & c < \delta \text{ 또는 } w_3 > w_1 + \delta \\ \operatorname{clip}\!\left(\dfrac{w_3 - w_2}{c},\ 0,\ 1.2\right), & \text{그 외} \end{cases}$$

유효성 조건(`palp_valid`): $p_2 < p_{\text{cap}} - 2$ (미포화), $|\text{cur}_2| \ge 0.80 I_2$ (정착), $w_3 \le w_1 + \delta$ (손 안 미끄럼 없음), $|p_{\text{lift}} - p_3| \le 25$ (`10 mm` 저고도 무재명령 리프트 통과).

### 5.2 개방 속도, 선행시간 분해, `TRIG_J5` 및 원자 `FC16(275..283)`

`2026-12-24` 개방 속도 벤치(`300 mA -> 218.5 pps`, `650 mA -> 596.0 pps`) 기준 근사:

$$r_{\text{open}}(I_{\text{open}}) = \operatorname{clip}\!\bigl(218.5 + 1.07857\,(I_{\text{open}} - 300),\ 80,\ 650\bigr)\ [\text{pulse/s}]$$

총 선행시간 분해($t_{\text{tx}} = 27\text{ B} \times 10\text{ bit} / 57600\text{ bps} \approx 4.69\,\text{ms}$):

$$\tau_{\text{grip}} = \max\!\left(0.05,\ \tau_{\text{act}} + \frac{\Delta p_{\text{clear}}}{r_{\text{open}}(I_{\text{open}})} + \tau_{\text{rebound}}(\text{archetype})\right)$$

$$\tau_{\text{lead}} = \max\!\left(0.05,\ \tau_{\text{drl\_lag}} + t_{\text{tx}} + \tau_{\text{grip}} + \Delta t_{\text{lead}} + \delta t_{\text{lead}}\right)$$

정규화 발사 위상 및 $J_5$ 트리거 각도(`compute_trigger_j5_deg`):

$$u_{\text{fire}} = u_{\text{rel}} - \frac{\tau_{\text{lead}}}{T(v_s)} \ge 0.04, \qquad \text{TRIG\_J5} = J_{5,\text{start}} + s_{\text{grid}}(u_{\text{fire}})\,(J_{5,\text{end}} - J_{5,\text{start}})$$

스윙 중에는 선가압 없이 단일 원자 `FC16(275..283)` 프레임(`27 B`)을 관절 위상·진행 방향 조건에서 정확히 1회 송신한다.

---

## 6. 통합 실행 파이프라인 및 코드 기반 수치 예시

```text
YOLO11s-seg mask_full ─▶ mask_geometry (w_vis, solidity, cap_hint, j6_hint)
                                │
             ┌──────────────────┴──────────────────┐
             ▼ (비전 사전)                          ▼ (촉진 필요 시 1회)
      estimate_density_posterior ◀──────── render_palpate_drl (p1→p2→후퇴→p3)
             │                              compute_palpation_metrics (c, C_comp, ρ_rec)
             ▼  (원형 w_z, [k_lo, k_med, k_hi], 25점 구적)
      classify_tactile_archetype ─▶ select_gripper_control_params (I_hold, I_open, τ_rebound, J6)
             ▼
      plan_density_aware_throw (τ_lead → WHIP ODE → 4축 사영 → P_in ≥ 0.80 포락선 게이트)
             ▼
      THROW (단일 FC16 원자 릴리즈) │ PALPATE_REQUIRED │ HOLD
```

### 6.1 동일 목표 $g = (0.0, 1.35, 0.38)\,\text{m}$ (`profile="long"`) 수치 대조

아래 수치는 `src/sort_task/sort_task/core/palpation.py`의 `plan_vision_tactile_throw`로 직접 계산한 결과다.

| 시편 시나리오 | 원형 판정 | $m_{\text{med}}$ (`g`) | $\rho_{\text{eq,med}}$ (`kg/m³`) | $k_{\text{drag}}$ `lo / med / hi` (`/m`) | $k_{\text{hi}}/k_{\text{lo}}$ | `I_hold / I_open` (`mA`) | $\tau_{\text{lead}}$ (`s`) | `vel_scale` | `TRIG_J5` (`°`) | `spread` (`mm`) | $P_{\text{in}}$ | 최종 동작 |
|---|---|---:|---:|---|---:|---|---:|---:|---:|---:|---:|---|
| 355 mL 캔 (비전 단독) | `RIGID_CAN` | `12.94` | `31.38` | `0.2223 / 0.2818 / 0.3573` | `1.607` | `300 / 300` | `0.35707` | `0.7774` | `-100.56` | `58.9` | `1.00` | `THROW` |
| 500 mL PET (비전 단독, 유캡) | `PET_SEALED_AIR_SPRING` | `19.71` | `29.11` | `0.1955 / 0.3179 / 0.6687` | `3.420` | `200 / 550` | `0.32356` | `0.7906` | `-97.01` | `191.8` | `0.84` | `PALPATE_REQUIRED` |
| 두꺼운 PET (촉진 후, 무캡) | `RIGID_PET` | `27.32` | `40.35` | `0.1642 / 0.2154 / 0.2845` | `1.732` | `280 / 550` | `0.31556` | `0.7562` | `-94.00` | `52.4` | `1.00` | `THROW` |
| 밀봉 얇은 PET (촉진 후, 유캡) | `PET_SEALED_AIR_SPRING` | `16.40` | `24.23` | `0.2327 / 0.3671 / 0.5769` | `2.479` | `200 / 550` | `0.32356` | `0.8083` | `-97.97` | `147.1` | `0.96` | `THROW` |
| 무캡 얇은 PET (촉진 후) | `PET_THIN_PLASTIC` | `10.37` | `15.31` | `0.4406 / 0.5813 / 0.7623` | `1.730` | `150 / 500` | `0.32214` | — | — | — | `0.00` | `HOLD` |
| 구긴 종이공 (단단함) | `CRUMPLED_PAPER` | `26.88` | `140.02` | `0.0307 / 0.0548 / 0.2434` | `7.918` | `140 / 500` | `0.32414` | `0.7107` | `-92.49` | `87.6` | `0.96` | `THROW` |
| 구긴 종이공 (느슨함) | `CRUMPLED_PAPER` | `11.09` | `58.96` | `0.0801 / 0.1237 / 0.4046` | `5.051` | `140 / 500` | `0.32414` | `0.7309` | `-93.69` | `130.6` | `0.92` | `THROW` |
| 건조 스펀지 | `ELASTIC_SPONGE` | `5.47` | `23.56` | `0.4249 / 0.6221 / 0.9107` | `2.143` | `110 / 450` | `0.33802` | — | — | — | `0.00` | `HOLD` |

### 6.2 수식-코드 추적표

| 절 | 핵심 수식 / 알고리즘 | 구현 위치 |
|---|---|---|
| 2.1–2.3 | 이중 밀도 베이지안 켤레 갱신·혼합 분위수·25점 구적 | `src/sort_perception/sort_perception/core/physical_prior.py` (`estimate_density_posterior`) |
| 3.1–3.2 | 무항력 해, 3D 기울어진 입구 RK4, 민감도 | `src/sort_motion/sort_motion/core/ballistics.py` (`solve_v0_vacuum`, `simulate_flight_3d`, `compute_ballistic_sensitivities`) |
| 3.2, 4.3 | 사후 착지 확률 게이트, 4축 공동 사영, 밀도 기반 플래너 | `src/sort_motion/sort_motion/core/planner.py` (`evaluate_posterior_landing_envelope`, `project_throw_action_4dof`, `plan_density_aware_throw`) |
| 4.1 | 6×6 기하 야코비안, 이탈 COM 속도, 감쇠 역산 | `src/sort_motion/sort_motion/core/kinematics.py` (`jacobian_e0509_rad`, `compute_release_kinematics`, `solve_joint_vel_for_release_v`) |
| 5.1–5.2 | 폭 사상, 개방 속도, 선행시간 분해, `TRIG_J5`, 촉진 지표 | `src/sort_motion/sort_motion/core/gripper_control.py` |
| 5.1 | 촉진 결과 16..23 무손실 패킹 및 3점 DRL 생성 | `src/sort_motion/sort_motion/core/registers.py`, `src/sort_motion/sort_motion/core/drl.py` (`render_palpate_drl`) |
| 6 | 비전+촉각 → 원형 → 그리퍼·투척 통합 결정 | `src/sort_task/sort_task/core/palpation.py` (`plan_vision_tactile_throw`) |

---

## 7. 실측 보정 대기 항목 (`TBD(실측)`)

- RH-P12 양방향 10구간 $w(p)$·$z(p)$ 보정표 및 빈손 마찰전류 $I_{\text{empty}}(p, v, \text{dir}, T)$ P99.
- 캔 반복 `3σ` 강체 문턱 $\delta$ 및 건조 12종 키트 기반 원형별 $(c_0, \beta_z, \tau_{c,z}, \mu_\rho, \tau_\rho)$ 우도 파라미터 재보정.
- 패드·물체 동기 고속 영상 기반 원형별 $\tau_{\text{rebound}}(\text{archetype})$ 실측 및 Stage A `drl_lag_s` 지터 저감.
- `workflows.py` 실기 경로에 `plan_vision_tactile_throw` 및 `render_palpate_drl` 연동(부하 중 `FC16(275..283)` 검증 이후 활성화).
