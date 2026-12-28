# YOLO11-seg 모델 (`models/`)

기본 모델은 인쇄 AprilTag 마커(`ID 0: PET`, `ID 1: CAN`, `ID 2: OTHER`)와 일치하는 **3클래스(`0: pet`, `1: can`, `2: other`) `YOLO11s-seg`**입니다. 기존 4클래스(`0: plastic`, `1: can`, `2: general`, `3: other`) 모델 2종도 비교·회귀용으로 함께 보관합니다.

## 목록

| 디렉터리 | 스키마 | 학습 데이터 | 파일 | 용량 (`pt` / `onnx`) | 주요 지표 (`mAP50` / `mAP50-95`) |
|---|---|---|---|---:|---|
| `yolo11s_seg_3class_pet_can_other/` | `3class` (`pet`, `can`, `other`) | **2단계 현장 파인튜닝본 (`field_v4`):** 1단계 `waste_3class_seg_v1` 기반 + 현장 D455F(`field_train 17`×4 + `empty_bg`×10 + 양방향 노출 `wb_paste 160` [밝음 80/어두움 80] + 리플레이 `650`, `val 158`) `15` epoch (`AdamW`, `lr0=0.0001`) | `best.pt`, `best.onnx`, `train_summary.json`, `eval_breakdown.json`, `eval_field_v4_compare.json`, `SHA256SUMS` | `20M` / `39M` | 현장 `field_val`(`8`장) **`8/8` (`100%`)**, 밝기 반사실 **`8/8` (`100%`)** (`f103164` `other 0.9233`, `f25747` `pet 0.8754`); 통합 `test`(`750`장) Mask **`0.7768` / `0.6874`** (`pet 0.9402`, `can 0.9211`, `other 0.4692`); PBC `test`(`540`장) Mask `0.9621` / `0.9042`; TACO `test`(`210`장) Mask `0.4813` / `0.3615`; `glass_only`(`47`장) `pet >= 0.75` `6/47` (1단계 `5746ce1`·이전 2단계 `8382492` 보존) |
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
