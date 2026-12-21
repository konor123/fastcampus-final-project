# Eye-in-Hand 보정 2026-12-21 (D455F `341522302478`)

손목에 단 RealSense D455F와 E0509 플랜지(`link_6`) 사이의 변환 `T_ee_cam`이다.

| 항목 | 값 |
|---|---|
| 카메라 | D455F, 시리얼 `341522302478`, FW `5.17.3.10`, color `1280×800`, 출하 내부 파라미터(`camera.json`) |
| 로봇 | E0509, DRCF `GF02100300`, `doosan-robot2` `dade65d`(`DRCF_VER=2` 빌드), 제어기 TCP 미설정(posx = 플랜지) |
| 타깃 | 작업대 위 ArUco `DICT_4X4_50` ID `6–11`, 한 변 `60 mm`, 2열×3행(피치 약 `90 × 85 mm`, 배치는 데이터에서 추정) |
| 데이터 | 19자세(기울기 12°/20°, 회전 ±30°, 높이 +60/+120 mm), 모든 자세에서 마커 6개 검출 |
| 방법 | OpenCV `calibrateHandEye` 5종 비교, 보드 위치 흩어짐이 가장 작은 `PARK` 채택 |

## 결과

`T_ee_cam` (parent `link_6`, child `camera_color_optical_frame`, 위치 m):

```
[[-0.999617,  0.012144,  0.024885, -0.021485],
 [-0.012080, -0.999923,  0.002703,  0.043252],
 [ 0.024916,  0.002402,  0.999687,  0.036853],
 [ 0.000000,  0.000000,  0.000000,  1.000000]]
```

```bash
ros2 run tf2_ros static_transform_publisher --x -0.02148 --y 0.04325 --z 0.03685 \
  --qx 0.012451 --qy 0.001276 --qz 0.999903 --qw -0.006057 \
  --frame-id link_6 --child-frame-id camera_color_optical_frame
```

## 품질

- 재투영 오차 평균 `0.36 px`(최대 `0.42 px`)
- 고정 보드의 베이스 좌표 흩어짐: 위치 평균 `0.72 mm` / 최대 `1.35 mm`, 회전 평균 `0.19°` / 최대 `0.40°`
- TSAI·PARK·HORAUD·DANIILIDIS가 서로 `1 mm` 안에서 일치(ANDREFF만 z가 약 19 mm 다름)
- **아직 하지 않은 것:** PLAN 4.1의 TCP 접촉 검증(20점, `p95 ≤ 5 mm`)과 원거리 검증. 이 검증 전에는 비전 좌표로 로봇을 움직이지 않는다.

## 파일

- `T_ee_cam.json` 결과 행렬, 쿼터니언, 품질 지표
- `camera.json` 내부 파라미터, `poses.json` 자세별 측정 플랜지 posx와 검출 ID
- `calibrate_log.txt` 계산 로그
- 원본 영상(19장, 약 20 MB)은 저장소에 넣지 않았다(PC `~/doosan_ws/handeye/data/run1/`).
- `SHA256SUMS` 위 파일 해시
