# 두산 E0509 브링업

ROS 2 Jazzy에서 `dsr01` 네임스페이스로 E0509 드라이버를 실행한다. 미니프로젝트1에서 사용한 드라이버는 [doosan-robot2의 Jazzy 커밋 `dade65d`](https://github.com/DoosanRobotics/doosan-robot2/tree/dade65d3a99dd8b29d8eca3689a4ead74f228d77)이다.

## 빌드

프로젝트 루트에서 실행한다. 두산 드라이버를 다른 경로에 빌드했다면 두 번째 줄의 경로를 바꾼다.

```bash
source /opt/ros/jazzy/setup.bash
source ~/doosan_ws/install/setup.bash
colcon build --packages-select e0509_bringup
source install/local_setup.bash
```

## 실행

가상 모드는 로컬 DRCF 에뮬레이터와 Docker가 필요하다. 기본값으로 실행하면 RViz가 함께 열린다.

```bash
ros2 launch e0509_bringup robot.launch.py
```

실제 로봇에 연결할 때는 `mode:=real`을 지정한다. 현재 제어기 주소는 `110.120.1.63`, 포트는 `12345`다. 장비 주소가 다르면 `host`를 바꾼다.

```bash
ros2 launch e0509_bringup robot.launch.py mode:=real host:=110.120.1.63 gui:=false
```

같은 ROS 환경을 불러온 다른 터미널에서 관절 상태를 한 번 읽어 연결을 확인한다.

```bash
ros2 topic echo /dsr01/joint_states --once
```

## 직결 네트워크

공유기 없이 제어기와 PC를 직접 연결하면 DHCP가 없으므로 PC의 유선 인터페이스에 고정 주소를 설정한다. 현재 직결 현장 구성은 PC `110.120.1.4/24`, 제어기 `110.120.1.63`이다.

```bash
sudo ip addr replace 110.120.1.4/24 dev enp129s0
ping -c 3 110.120.1.63
```

인터페이스 이름은 `ip -br link`로 확인한다. NetworkManager가 DHCP 실패 뒤 주소를 지우면 정적 연결 프로필로 바꾼다. 게이트웨이와 DNS는 설정하지 않는다.

현재 현장의 D455는 시리얼 `341522302478`이다. 이전 보정 파일(`cal-2026-11-07-handeye-01`)은 시리얼 `313522301601`과 이전 카메라·매트 배치 기준이므로, 새로 Hand-Eye 보정과 접촉 검증을 마치기 전에는 비전 좌표로 로봇을 움직이지 않는다.
