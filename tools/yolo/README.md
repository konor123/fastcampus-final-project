# YOLO 학습 파이프라인 (`tools/yolo`)

`PLAN.md` 4.3절 기준 **4클래스(`0: plastic`, `1: can`, `2: general`, `3: other`) `YOLO11s-seg`** 전환 및 2클래스 베이스라인 학습용 도구 모음입니다.

## 1. 환경 구축

### `legionpc` (RTX 5070 Ti, CUDA `cu128`)
```bash
bash tools/yolo/setup_legionpc_env.sh
# Python: $HOME/.venvs/final-project-yolo/bin/python
```

### `home` PC (WSL2 Ubuntu-24.04, AMD Radeon RX 6700 XT `gfx1031` / TheRock ROCm)
```bash
bash tools/yolo/setup_homepc_wsl_env.sh
source "$HOME/yolo-rocm/env.sh"   # HIP_VISIBLE_DEVICES=1 + venv 활성화
```
- 기존 `~/genesis-wsl` 환경은 건드리지 않습니다.
- WSL2에서 HIP 장치 `0`번은 CPU 내장 그래픽으로 잡히므로 반드시 `HIP_VISIBLE_DEVICES=1`로 실행합니다.
- ROCm에서 AMP 오류가 날 경우 `train_yolo.py --no-amp`를 사용합니다.

## 2. 경로 1 — 공개 4클래스 세그멘테이션 (공식 `TACO` `taco4`)

`ians-research/trashscan` v5는 실라벨 검사 결과 `waste`(`4,622`개)·`botella`(`5`개)만 존재해 4클래스 분류에 부적합하므로 제외했습니다. 기본 공개 세그멘테이션 경로는 공식 **TACO**(`CC BY 4.0`, `1,500`장, `4,784`개 polygon)를 사용합니다.

```bash
PY="$HOME/.venvs/yolo-data-prep/bin/python"   # GCE 경량 전처리 venv (또는 GPU venv)

# 1) 공식 TACO 다운로드 (EXIF 보정 + 종횡비 검증, 재개 지원)
"$PY" tools/yolo/download_taco.py \
  --output ./datasets/taco_raw \
  --workers 6 --prefer-640 --max-size 1024

# 2) 4클래스 YOLO-seg 변환 (0: plastic, 1: can, 2: general, 3: other)
"$PY" tools/yolo/convert_coco_seg.py \
  --input ./datasets/taco_raw \
  --output ./datasets/taco_4class_seg \
  --preset taco4 \
  --max-empty-ratio 0.15 \
  --seed 42

# 3) 누수 없는 70/15/15 이식형 데이터셋 생성 (실제 파일 복사 + path: .)
"$PY" tools/yolo/merge_seg_datasets.py \
  --source taco=./datasets/taco_4class_seg \
  --output ./datasets/taco_4class_seg_portable \
  --split 0.70,0.15,0.15 \
  --link-mode copy --portable-yaml \
  --seed 42

# 4) 무결성·누수 최종 검증
"$PY" tools/yolo/inspect_dataset.py ./datasets/taco_4class_seg_portable \
  --schema 4class \
  --report ./datasets/taco_4class_seg_portable/prepared_report.json
```

(향후 다른 Roboflow COCO 세그멘테이션 데이터셋을 검토할 때는 `download_roboflow.py --format coco-segmentation` 후 `convert_coco_seg.py --inspect-only`로 실제 카테고리 인스턴스 수를 먼저 확인하세요.)

## 3. 경로 2 — AI-Hub 국내 폐기물 변환·병합

AI-Hub에서 **「재활용품 분류 및 선별 데이터」** 또는 **「생활 폐기물 이미지」**를 수동 다운로드해 압축을 푼 뒤 실행합니다. 세 가지 JSON 구조(COCO/`IMAGE_INFO`·`ANNOTATION_INFO`, `Bounding` `POLYGON`/`BOX`, LabelMe `shapes`)를 자동 판별합니다.

```bash
"$PY" tools/yolo/convert_aihub_seg.py \
  --input /path/to/aihub_unpacked \
  --output ./datasets/aihub_4class_seg \
  --exclude-labels 건전지,전지류 \
  --max-per-class 1500 \
  --resplit-stratified 0.70,0.15,0.15 \
  --seed 42
```
- OOD 보류 검증용 시편(예: 건전지)은 `--exclude-labels`로 학습에서 분리합니다.
- `BOX` 전용 항목은 기본 제외됩니다(`--allow-bbox-as-rect` 명시 시에만 4점 사각 폴리곤 변환).
- 기존 공개 데이터셋과 병합할 때는 `merge_seg_datasets.py --source aihub=./datasets/aihub_4class_seg ...`를 추가합니다.

## 4. `home` PC로 이식 및 `YOLO11s-seg` 학습

`home` PC에서 독립적으로 학습할 때는 `--link-mode copy --portable-yaml`로 이식형 패키지를 만들거나 `tar`로 묶어 복사(`rsync`/`sftp`)합니다.

```bash
# 이식형 통합 예시 (다른 PC에서 심볼릭 링크 깨짐 방지)
"$PY" tools/yolo/merge_seg_datasets.py \
  --source taco=./datasets/taco_4class_seg \
  --source trashscan=./datasets/trashscan_v5_4class_seg \
  --output ./datasets/waste_4class_seg_portable \
  --link-mode copy --portable-yaml \
  --split 0.70,0.15,0.15 --seed 42

# home PC WSL2에서 학습 실행
source "$HOME/yolo-rocm/env.sh"
python tools/yolo/train_yolo.py \
  --data ./datasets/taco_4class_seg_portable/data.yaml \
  --task segment \
  --model yolo11s-seg.pt \
  --epochs 100 --batch 16 --imgsz 640 \
  --name waste_4class_seg_homepc \
  --export-onnx
```
- 현장 D455F 탑뷰 시편(`plastic`, `can`, `general` 및 일부 OOD `other`) 촬영·라벨링 데이터는 `merge_seg_datasets.py --source field=...`로 합쳐 최종 파인튜닝합니다.

## 5. 기존 2클래스 베이스라인 (`detection`) 명령

```bash
"$PY" tools/yolo/download_roboflow.py \
  --url https://universe.roboflow.com/chompoo-poo/plastic-bottle-and-can-v8uxc-4evl3/dataset/1 \
  --format yolov8 \
  --output ./datasets/plastic-bottle-and-can

"$PY" tools/yolo/inspect_dataset.py ./datasets/plastic-bottle-and-can \
  --prepare-out ./datasets/plastic-bottle-and-can-prepared \
  --polygon-to-bbox \
  --resplit-stratified 0.70,0.15,0.15 --seed 42

"$PY" tools/yolo/train_yolo.py \
  --data ./datasets/plastic-bottle-and-can-prepared/data.yaml \
  --epochs 100 --batch 32 --name plastic_can_baseline --export-onnx
```
