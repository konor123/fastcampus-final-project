# Eye-in-Hand 보정 도구

D455F(손목)와 E0509로 핸드아이 보정을 하는 스크립트다. `pyrealsense2`가 필요하다(예: `python3 -m venv --system-site-packages .venv && .venv/bin/pip install pyrealsense2`).

| 파일 | 용도 |
|---|---|
| `collect.py` | 현재 자세를 기준으로 19자세를 돌며 영상과 플랜지 posx 저장. `--dry-run`은 계획만 출력 |
| `calibrate.py` | 저장된 데이터로 `T_ee_cam` 계산, 5개 방법 비교 후 결과 JSON 저장 |
| `camera_view.py` | 카메라 화면 웹 뷰어(`http://localhost:8080`), ArUco 표시·깊이·스냅샷 |

## 순서

```bash
source /opt/ros/jazzy/setup.bash && source ~/doosan_ws/install/setup.bash
ros2 launch e0509_bringup robot.launch.py mode:=real gui:=false   # 다른 터미널
PYTHONPATH=$PYTHONPATH:<venv>/lib/python3.12/site-packages python3 collect.py --dry-run
PYTHONPATH=$PYTHONPATH:<venv>/lib/python3.12/site-packages python3 collect.py --out data/run1
python3 calibrate.py data/run1
```

- 제어기에 TCP가 설정돼 있으면 posx가 플랜지가 아니므로, 수집 전에 TCP를 해제하거나 코드를 고쳐야 한다.
- 안전 제한: 플랜지는 시작 높이 아래로 내려가지 않고, x ≥ 250 mm, 시작점 기준 x·y ±160 mm, 50 mm/s.
- 마커 사전·크기(`DICT_4X4_50`, 60 mm, ID 6–11)는 각 파일 상단 상수로 바꾼다.
- 제어기가 v2(`GF02...`)면 `doosan-robot2`를 `DRCF_VER=2`(기본값)로 빌드해야 한다. `DRCF_VER=3` 빌드는 실기 연결 시 RT 연결 단계에서 비정상 종료했다.
