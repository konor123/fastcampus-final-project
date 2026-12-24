# 4클래스 `YOLO11s-seg` 모델 (`models/`)

`SPEC-300` 4클래스(`0: plastic`, `1: can`, `2: general`, `3: other`) 세그멘테이션 사전학습·파인튜닝 가중치입니다.

## 목록

| 디렉터리 | 학습 데이터 | 파일 | 용량 (`pt` / `onnx`) | 주요 지표 (`mAP50` / `mAP50-95`) |
|---|---|---|---:|---|
| `yolo11s_seg_4class_taco_aihub/` | TACO + AI-Hub `71362` `VS_1` (`train 2,350` / `val 332` / `test 331`, `polygon 4,906`) | `best.pt`, `best.onnx`, `train_summary.json`, `eval_taco_test_metrics.json`, `SHA256SUMS` | `20M` / `39M` | 통합 `val` Box `0.5872` / `0.5150`, Mask `0.5873` / `0.4959`; 통합 `test` Box `0.5133` / `0.4488`, Mask `0.5188` / `0.4287`; TACO `test`(`140`장) Box `0.4020` / `0.3244`, Mask `0.4112` / `0.3034` |
| `yolo11s_seg_4class_taco/` | 공식 TACO `taco4` (`train 647` / `val 141` / `test 140`, `polygon 1,432`) | `best.pt`, `best.onnx`, `train_summary.json`, `SHA256SUMS` | `20M` / `39M` | `val` Box `0.4409` / `0.3621`, Mask `0.4328` / `0.3400`; `test` Box `0.3290` / `0.2574`, Mask `0.3315` / `0.2383` |

## ONNX 입출력 규격

- 입력: `images`, shape `[1, 3, 640, 640]`, `float32`
- 출력:
  - `output[0]`: `(1, 40, 8400)`, `float32`
  - `output[1]`: `(1, 32, 160, 160)`, `float32`

## 무결성 검증

```bash
(cd models/yolo11s_seg_4class_taco_aihub && sha256sum -c SHA256SUMS)
(cd models/yolo11s_seg_4class_taco && sha256sum -c SHA256SUMS)
```

## 파인튜닝 사용 예

```bash
python tools/yolo/train_yolo.py \
  --data ./datasets/<field_dataset>/data.yaml \
  --task segment \
  --model ./models/yolo11s_seg_4class_taco_aihub/best.pt \
  --epochs 60 --batch 16 --imgsz 640 \
  --name field_4class_seg --export-onnx
```
