# E0509 · D455F 팀 대시보드 (`tools/dashboard`)

`legionpc`에 연결된 Doosan E0509(`dsr01`), RH-P12-RN(A), RealSense D455F(`341522302478`)를 팀원들이 브라우저에서 동시에 관측하고 현장 데이터를 수집하며 제어권 잠금 하에 안전하게 조작하는 웹 대시보드입니다.

## 구성

| 파일 | 실행 환경 | 역할 |
|---|---|---|
| `robot_bridge.py` | 시스템 `/usr/bin/python3` (ROS 2 Jazzy + `doosan_ws`) | 단일 `SingleThreadedExecutor` 스레드, 비동기 모션(`sync_type=1`), Unix 소켓(`0600`) + 토큰 인증, 서버측 안전 한도·세대 펜싱·우선 정지 |
| `vision_worker.py` | YOLO venv (`ultralytics` + `pyrealsense2`) | 캡처/추론 2스레드 분리, `FrameBundle` 단일 인코딩, `model.names` 정확 스키마 판별(3클래스 `pet/can/other` 기본, 구 4클래스 `class_other` 보류 유지, 미지 스키마 `HOLD`), 원자적 현장 데이터 수집 |
| `auth_lock.py` | 공통 | `HttpOnly; SameSite=Strict`(HTTPS 시 `Secure`) 세션, PIN 시도 제한(5회 실패/60초 → 30초 잠금), 90초 임대 + 30초 ARM 감시, 세대 번호 펜싱 |
| `server.py` | YOLO venv (`0.0.0.0:8090`) | MJPEG·스냅샷 폴링·SSE 스트림, 동시성 상한(MJPEG 12, SSE 24), Cloudflare 프록시 헤더 검증 |
| `static/` | 브라우저 | 반응형 UI(데스크톱 1440 px / 모바일 390 px), 단일 스텝 조그, 프레임 고정 후 라벨 확정 수집 |

## 실행 및 중지 (`legionpc`)

```bash
# 실기 연결 + Cloudflare HTTPS 터널 포함 실행
bash tools/dashboard/start_legionpc.sh

# 관측·수집 전용(모션/그리퍼 명령 차단)으로 실행
bash tools/dashboard/start_legionpc.sh --readonly

# Cloudflare 터널 없이 LAN·Tailscale만 사용
bash tools/dashboard/start_legionpc.sh --no-cloudflare

# 대시보드·브리지·터널 중지 (--all 추가 시 e0509_bringup 포함 중지)
bash tools/dashboard/stop_legionpc.sh
```

고정 도메인 Cloudflare Named Tunnel을 쓸 경우 `CLOUDFLARED_TUNNEL_TOKEN` 환경변수를 지정한 뒤 `start_legionpc.sh`를 실행합니다.

## 팀 접속 및 권한 확인

- 고정 팀 PIN은 `~/.config/final-project-dashboard/pin.txt`(디렉터리 `0700`, 파일 `0600`)에 저장되어 재부팅·재시작 후에도 그대로 유지됩니다. 기존 CLI(`sort_task`, `tools/throw_bench`) 호환을 위해 실행 시 `/tmp/final-project-dashboard/pin.txt`(`0600`)에 동일하게 미러링되며, 저장소나 로그에는 기록하지 않습니다.
- PIN을 변경할 때는 `~/.config/final-project-dashboard/pin.txt`를 수정하거나 `DASHBOARD_PIN=<새PIN> bash tools/dashboard/start_legionpc.sh`로 기동합니다.
- 제어권 임대 시간은 `90초`, ARM 독립 감시 시간은 `30초`이며, 탭이 숨김 상태로 전환되면 자동 무장 해제됩니다.
- 상단 **즉시 정지 (웹 STOP 요청)** 버튼은 제어권·ARM 없이 로그인된 모든 팀원(및 직접 LAN/Tailscale 접속)이 즉시 호출할 수 있으며, 물리 펜던트 비상정지 스위치와 별개의 소프트웨어 정지 요청입니다.

## 안전 한도 (`robot_bridge.py`)

- 관절 속도 `5–30 °/s`, 가속도 `10–60 °/s²`
- 관절 조그 1회 `±15°` 이내
- 직교 조그 1회 `±50 mm` 이내, 플랜지 허용 범위 `X 180–680 mm`, `Y -450–450 mm`, `Z 180–750 mm`
- 그리퍼 펄스 `0–700`, 전류 `100–650 mA`
- 기본 자세는 표준 `Home [0, 0, 90, 0, 90, 0]°`만 제공

## 현장 데이터 수집 라벨

- 대시보드 기본 수집 라벨은 3클래스 마커와 동일한 `pet`, `can`, `other` 및 보류용 `ood_reject`, `unlabeled`입니다(과거 `plastic`/`general` 캡처도 통계에서 `pet`/`other`로 호환 집계).
- 저장 경로는 `datasets/field_captures/YYYY-MM-DD/<timestamp>_<label>_f<id>/`이며, 2단계 파인튜닝 초안은 `tools/yolo/prepare_field_captures.py`로 변환합니다.

## 오프라인 테스트

```bash
python3 -m pytest -v tools/dashboard/test_dashboard.py
```
