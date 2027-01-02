# sim/mujoco_throw

E0509 투척을 MuJoCo로 모사하고 스윙(J2/J3/J5 시작·끝 각도, 시간, 릴리즈 위상)을 최적화한다. 로봇에 명령을 보내는 코드는 없다.

```bash
python3 -m venv ~/.venvs/mujoco-throw
~/.venvs/mujoco-throw/bin/pip install mujoco numpy matplotlib pytest
cd sim/mujoco_throw
~/.venvs/mujoco-throw/bin/python -m pytest -q .          # 검증
~/.venvs/mujoco-throw/bin/python study.py out.json 10    # 현재 스윙과 비교 (3만 회, 약 100초)
~/.venvs/mujoco-throw/bin/python demo.py out.gif         # 영상
```

| 파일 | 내용 |
|---|---|
| `swing.py` | 실측 S-커브(12/24 로그, `sort_motion` 격자) 기반 평면 스윙과 비행 계산 |
| `model.py` | E0509(URDF 기구학·관성, 단순 형상), 물체, 통 MJCF 생성 |
| `env.py` | 릴리즈 → 6자유도 비행(자세별 항력) → 통 접촉 → `IN`/`MISS`/`WRONG_BIN` |
| `optimize.py` | ±50 ms 릴리즈 오차에 강한 스윙 탐색(CEM, CPU 약 0.5초) |
| `study.py`, `demo.py` | 일괄 비교, 영상 |

## 가정과 한계
- 그리퍼 손가락과 물체의 접촉(걸림·미끄러짐)은 모사하지 않는다. 시각·속도·각도 오차로만 넣는다. 따라서 성공률은 방법끼리 비교하는 용도이며 실물 성공률 예측이 아니다.
- 물체 치수·질량·항력계수, 통 반발·마찰, 오차 크기는 `PLAN.md` 범위 안의 가정값이다.
- 새 스윙도 같은 S-커브로 움직인다고 가정한다. 실기 전 빈손 스윙(Stage A)으로 확인해야 한다.
- 탐색 범위는 검증된 `WHIP-LONG` 주변으로 제한했고, 플랜지 속도 2.38 m/s 이하와 현재 스윙 최대 가속도 이하를 지킨다. 자기충돌과 카메라 간섭은 검사하지 않는다.
