# YOLO11-seg 모델 (`models/`)

기본 모델은 인쇄 AprilTag 마커(`ID 0: PET`, `ID 1: CAN`, `ID 2: OTHER`)와 일치하는 **3클래스(`0: pet`, `1: can`, `2: other`) `YOLO11s-seg`**입니다. 기존 4클래스(`0: plastic`, `1: can`, `2: general`, `3: other`) 모델 2종도 비교·회귀용으로 함께 보관합니다.

## 목록

| 디렉터리 | 스키마 | 학습 데이터 | 파일 | 용량 (`pt` / `onnx`) | 주요 지표 (`mAP50` / `mAP50-95`) |
|---|---|---|---|---:|---|
| `yolo11s_seg_3class_pet_can_other/` | `3class` (`pet`, `can`, `other`) | TACO `taco3`(유리 95장 격리) + PBC SAM2.1-b(train 1,850 상한) + 공통 배경 Copy-Paste(897장, train 전용) (`train 3,731` / `val 739` / `test 750`, `polygon 8,251`) | `best.pt`, `best.onnx`, `train_summary.json`, `eval_breakdown.json`, `SHA256SUMS` | `20M` / `39M` | 통합 `val` Box `0.7763` / `0.7081`, Mask `0.7723` / `0.6875`; 통합 `test` Box `0.7973` / `0.7228`, Mask `0.7957` / `0.7037` (`pet 0.9528`, `can 0.9327`, `other 0.5017`); TACO `test`(`210`장) Mask `0.5329` / `0.3979`; PBC `test`(`540`장) Mask `0.9716` / `0.9177` |
| `yolo11s_seg_4class_taco_aihub/` | `4class` (구) | TACO + AI-Hub `71362` `VS_1` (`train 2,350` / `val 332` / `test 331`, `polygon 4,906`) | `best.pt`, `best.onnx`, `train_summary.json`, `eval_taco_test_metrics.json`, `SHA256SUMS` | `20M` / `39M` | 통합 `val` Box `0.5872` / `0.5150`, Mask `0.5873` / `0.4959`; 통합 `test` Box `0.5133` / `0.4488`, Mask `0.5188` / `0.4287`; TACO `test`(`140`장) Box `0.4020` / `0.3244`, Mask `0.4112` / `0.3034` |
| `yolo11s_seg_4class_taco/` | `4class` (구) | 공식 TACO `taco4` (`train 647` / `val 141` / `test 140`, `polygon 1,432`) | `best.pt`, `best.onnx`, `train_summary.json`, `SHA256SUMS` | `20M` / `39M` | `val` Box `0.4409` / `0.3621`, Mask `0.4328` / `0.3400`; `test` Box `0.3290` / `0.2574`, Mask `0.3315` / `0.2383` |

## ONNX 입출력 규격

- 입력: `images`, shape `[1, 3, 640, 640]`, `float32`
- 3클래스 출력 (`yolo11s_seg_3class_pet_can_other/best.onnx`):
  - `output[0]`: `(1, 39, 8400)`, `float32`
  - `output[1]`: `(1, 32, 160, 160)`, `float32`
- 구 4클래스 출력 (`yolo11s_seg_4class_*/best.onnx`):
  - `output[0]`: `(1, 40, 8400)`, `float32`
  - `output[1]`: `(1, 32, 160, 160)`, `float32`

## 무결성 검증

```bash
(cd models/yolo11s_seg_3class_pet_can_other && sha256sum -c SHA256SUMS)
(cd models/yolo11s_seg_4class_taco_aihub && sha256sum -c SHA256SUMS)
(cd models/yolo11s_seg_4class_taco && sha256sum -c SHA256SUMS)
```

## 2단계 현장 파인튜닝 사용 예 (`3class`)

```bash
python tools/yolo/train_yolo.py \
  --data ./datasets/<field_3class_replay_mix>/data.yaml \
  --task segment \
  --model ./models/yolo11s_seg_3class_pet_can_other/best.pt \
  --epochs 10 --patience 4 --batch 12 --imgsz 640 \
  --optimizer AdamW --lr0 0.0001 --cos-lr \
  --skip-test --name field_3class_seg_ft --export-onnx
```
