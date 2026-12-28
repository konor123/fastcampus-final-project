# YOLO 학습 파이프라인 (`tools/yolo`)

기본 스키마는 인쇄 AprilTag 마커(`ID 0: PET`, `ID 1: CAN`, `ID 2: OTHER`)와 일치하는 **3클래스(`0: pet`, `1: can`, `2: other`) `YOLO11s-seg`**(`imgsz=640`)입니다. 기존 4클래스(`taco4`, `convert_aihub_seg.py --schema 4class`) 및 2클래스 베이스라인 옵션도 함께 지원합니다.

## 0. 3클래스(`pet`, `can`, `other`) 1단계 구축 및 2단계 현장 파인튜닝

```bash
PY=/home/umm/.venvs/final-project-yolo/bin/python

# 1) 공식 TACO 3클래스 변환 + 유리 장면 95장 완전 격리(OOD 평가셋)
"$PY" tools/yolo/convert_coco_seg.py \
  --input ./datasets/taco_raw \
  --output ./datasets/taco_3class_seg \
  --preset taco3 \
  --exclude-images-with-categories "Glass bottle,Broken glass,Glass cup,Glass jar" \
  --export-excluded-dir ./datasets/taco_glass_ood_eval \
  --max-empty-ratio 0.15 --link-mode hardlink --seed 42

# 2) plastic-bottle-and-can bbox -> SAM2.1-b 마스크 변환(엄격 QC, 실패 시 이미지 전체 격리)
"$PY" tools/yolo/bbox_to_sam2_seg.py \
  --input ./datasets/plastic-bottle-and-can-prepared \
  --output ./datasets/pbc_3class_seg \
  --sam-model sam2.1_b.pt --min-box-iou 0.75 --min-raster-iou 0.97 \
  --link-mode hardlink --portable-yaml --seed 42

# 3) TRAIN 전용 3클래스 공통 배경 랜덤 Copy-Paste 합성(브레드보드 격자 포함)
"$PY" tools/yolo/build_shared_bg_paste.py \
  --source taco=./datasets/taco_3class_split \
  --source pbc=./datasets/pbc_3class_seg \
  --output ./datasets/shared_bg_paste_train \
  --num-images 900 --weights 0.35,0.30,0.35 --seed 42

# 4) 누수 없는 통합 병합 (학습용 data.yaml에서 test 키 제외)
"$PY" tools/yolo/merge_seg_datasets.py \
  --schema 3class \
  --source taco=./datasets/taco_3class_split \
  --source pbc=./datasets/pbc_3class_seg \
  --source paste=./datasets/shared_bg_paste_train \
  --max-source-train pbc=1850 \
  --preserve-source-splits --omit-test-in-yaml \
  --link-mode hardlink --portable-yaml \
  --output ./datasets/waste_3class_seg_v1 --seed 42

# 5) YOLO11s-seg 3클래스 학습 (AdamW, cosine LR, 80 epoch)
"$PY" tools/yolo/train_yolo.py \
  --data ./datasets/waste_3class_seg_v1/data.yaml \
  --task segment --model yolo11s-seg.pt --imgsz 640 \
  --epochs 80 --patience 20 --batch 12 --workers 4 --device 0 --seed 42 \
  --optimizer AdamW --lr0 0.001 --cos-lr \
  --degrees 45.0 --flipud 0.5 --fliplr 0.5 --copy-paste 0.10 --erasing 0.0 \
  --mosaic 0.5 --close-mosaic 15 --hsv-h 0.015 --hsv-s 0.4 --hsv-v 0.3 \
  --scale 0.35 --mixup 0.0 --skip-test --export-onnx \
  --project ./runs --name waste_3class_seg_v1

# 6) 동결 후 소스별 분리 평가 + 유리병 단독 OOD 감사 + ONNX 검증
"$PY" tools/yolo/eval_3class_breakdown.py \
  --weights ./runs/waste_3class_seg_v1/weights/best.pt \
  --onnx ./runs/waste_3class_seg_v1/weights/best.onnx \
  --combined ./datasets/waste_3class_seg_v1 \
  --source-test taco=./datasets/taco_3class_split \
  --source-test pbc=./datasets/pbc_3class_seg \
  --glass-ood ./datasets/taco_glass_ood_eval \
  --imgsz 640 --device 0 --output ./runs/waste_3class_seg_v1/eval_breakdown.json
```

대시보드에서 D455F 현장 시편(PET/CAN/OTHER 각 30–60장)을 수집한 뒤에는 `prepare_field_captures.py`로 시편·세션 단위 그룹 분할 초안을 만들고 마스크 오버레이를 육안 검수한 다음, 1단계 리플레이 `75%` + 현장 `25%` 비율로 병합해 저학습률(`--epochs 10 --patience 4 --optimizer AdamW --lr0 0.0001 --cos-lr`) 파인튜닝합니다.

```bash
"$PY" tools/yolo/prepare_field_captures.py \
  --input ./datasets/field_captures \
  --output ./datasets/field_3class_v3 \
  --empty-bg ./datasets/field_captures/<date>/<empty_frame>/raw_color.png \
  --roi 160,0,1200,680 --burst-gap-sec 3.0 --val-per-class 3,2,3 \
  --lock-splits-from ./datasets/field_3class_v2 --reuse-locked-labels \
  --force-val <pose_holdout_folder_substr>

# 검수 완료된 field_train + 양방향 노출 빈 작업대 Copy-Paste + 1단계 리플레이 병합
"$PY" tools/yolo/build_field_mix.py \
  --field-dir ./datasets/field_3class_v3 \
  --empty-bg ./datasets/field_captures/<date>/<empty_frame>/raw_color.png \
  --stage1-dir ./datasets/waste_3class_seg_v1 \
  --output ./datasets/waste_3class_field_ft_v4 \
  --field-repeat 4 --empty-repeat 10 --paste-count 160 \
  --replay-train 650 --replay-val 150 --weights 0.35,0.28,0.37 --seed 42
```

- `--lock-splits-from`: 이전 `field_3class_*`의 `train`/`val` 분할을 잠가 비교 기준을 고정합니다.
- `--reuse-locked-labels`: 잠긴 기존 라벨 `.txt`(수동 정제본 포함)를 재사용하고 검수 시트에는 그대로 오버레이합니다.
- `--force-val`: 폴더명·스템 부분 문자열이 일치하는 신규 캡처를 `val`에 고정 배정합니다.
- `diff_fg_boxes`는 ROI 중앙값 차분이 `18`을 초과하면(조명·노출 급변) 이전 빈 작업대 차분을 건너뛰고 `meta.json` 박스로 폴백합니다.
- `build_field_mix.py`는 밝기 공변량 방지를 위해 현장 반복본·빈 작업대(`--empty-repeat 10`)·`wb_paste` 캔버스에 어두움/밝음 양방향 노출 증강과 도너-캔버스 밝기 정합을 적용합니다.

(향후 `home` PC 복귀 시 `convert_aihub_seg.py --schema 3class`로 AI-Hub `71362`도 3클래스 스키마로 바로 변환해 병합할 수 있습니다.)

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

AI-Hub 관련 데이터셋 키(2026-12-23 라이브 목록 기준):
- `71362`: 재활용품 분류 및 선별 데이터 (우선 사용)
- `140`: 생활 폐기물 이미지
- `71385`: 생활폐기물 데이터 활용·환류

### 3.1 `aihubshell` 설치 및 API 키 등록 (`home` PC WSL2)

```bash
mkdir -p "$HOME/.local/bin" "$HOME/.config/aihub" /mnt/d/aihub-staging
chmod 700 "$HOME/.config/aihub"
curl -fsSL https://api.aihub.or.kr/api/aihubshell.do -o "$HOME/.local/bin/aihubshell"
sed -i 's/\r$//' "$HOME/.local/bin/aihubshell"
chmod 755 "$HOME/.local/bin/aihubshell"
```

AI-Hub 웹에서 다운로드 승인 신청과 API 키 발급을 마친 뒤, 키를 셸 히스토리 없이 저장합니다:

```bash
mkdir -p ~/.config/aihub && chmod 700 ~/.config/aihub && read -rs -p "AIHUB_APIKEY: " k && echo && printf '%s\n' "$k" > ~/.config/aihub/api_key && chmod 600 ~/.config/aihub/api_key && unset k && echo "saved"
```

### 3.2 `71362` 선별 다운로드 (`filekey` 지정)

`71362` 전체는 `1.5 TB`를 넘으므로 반드시 `-filekey`로 필요한 부분만 `/mnt/d/aihub-staging`에 내려받습니다.

1. **라벨 선검사 (약 `33 MB`):** `VL_1.영상추출` 라벨 zip(`482535`–`482547`)만 먼저 받아 JSON 스키마(`POLYGON` 여부)와 클래스 분포를 확인합니다.
   ```bash
   cd /mnt/d/aihub-staging
   export AIHUB_APIKEY="$(tr -d '\r\n' < ~/.config/aihub/api_key)"
   aihubshell -mode d -datasetkey 71362 \
     -filekey 482535,482536,482537,482538,482539,482540,482541,482542,482543,482544,482545,482546,482547
   unset AIHUB_APIKEY
   ```
2. **핵심 4클래스 경량 다운로드 (`VS_1` + `VL_1`, 약 `9.6 GB`):**
   - `can`: 철캔 `482507`/`482535` (`2 GB`), 알루미늄캔 `482508`/`482536` (`1 GB`)
   - `plastic`: 무색 페트병 `482510`/`482538` (`2 GB`), 유색 페트병 `482511`/`482539` (`2 GB`)
   - `general`: 종이 `482509`/`482537` (`1 GB`)
   - `other` (유리병): 갈색 `482517`/`482545` (`509 MB`), 녹색 `482518`/`482546` (`523 MB`), 투명 `482519`/`482547` (`561 MB`)
   - 선택적 OOD 검증용 (`VS_2` + `VL_2`, 추가 약 `2 GB`): 건전지 `482533`/`482561` (`1 GB`), 형광등 `482534`/`482562` (`1 GB`)

### 3.3 변환 및 병합

압축을 푼 뒤 실행합니다. 세 가지 JSON 구조(COCO/`IMAGE_INFO`·`ANNOTATION_INFO`, `Bounding` `POLYGON`/`BOX`, LabelMe `shapes`)를 자동 판별합니다. `71362`의 `IMAGE_INFO`는 `HEIGHT`에 촬영 높이를 문자열로 담으므로 픽셀 해상도(`IMAGE_WIDTH`/`IMAGE_HEIGHT`)를 우선 사용하며, `BOX`가 섞인 이미지는 기본 제외됩니다.

```bash
"$PY" tools/yolo/convert_aihub_seg.py \
  --input /path/to/aihub_unpacked \
  --output ./datasets/aihub_4class_seg \
  --frame-burst-gap 15 \
  --max-per-burst 3 \
  --max-per-class 1200 \
  --resplit-stratified 0.70,0.15,0.15 \
  --link-mode hardlink --portable-yaml \
  --seed 42
```
- `--frame-burst-gap`: 같은 촬영 세션(`@<session>__<frame>`)에서 지정 간격 이하의 연속 프레임을 한 버스트 그룹으로 묶어 분할 간 누수를 차단합니다(기본 `15`, `0`이면 비활성).
- `--max-per-burst`: 동일 버스트당 균등 간격으로 유지할 최대 이미지 수입니다(클래스 상한 `--max-per-class`보다 먼저 적용).
- OOD 보류 검증용 시편(예: 건전지)은 `--exclude-labels`로 학습에서 분리합니다.
- `BOX` 전용 항목은 기본 제외됩니다(`--allow-bbox-as-rect` 명시 시에만 4점 사각 폴리곤 변환).
- 기존 공개 데이터셋과 병합할 때는 `merge_seg_datasets.py --source aihub=./datasets/aihub_4class_seg --preserve-source-splits ...`를 추가하면 각 소스의 기존 `train`/`val`/`test` 분할을 유지한 채 중복 컴포넌트만 `train > val > test` 우선순위로 고정합니다.

## 4. `home` PC로 이식 및 `YOLO11s-seg` 학습

`home` PC에서 독립적으로 학습할 때는 `--link-mode copy --portable-yaml`로 이식형 패키지를 만들거나 `tar`로 묶어 복사(`rsync`/`sftp`)합니다. `train_yolo.py`는 `data.yaml`의 상대 `path`(예: `path: .`)를 원본 파일을 건드리지 않고 프로젝트 디렉터리의 임시 절대 경로 YAML(`.data.resolved.yaml`)로 자동 변환하며, 로컬 `.pt` 체크포인트 전달 시 내부 메타데이터로 태스크(`segment`/`detect`)를 자동 판별합니다.

```bash
# 이식형 통합 예시 (다른 PC에서 심볼릭 링크 깨짐 방지)
"$PY" tools/yolo/merge_seg_datasets.py \
  --source taco=./datasets/taco_4class_seg \
  --source aihub=./datasets/aihub_4class_seg \
  --output ./datasets/waste_4class_seg_portable \
  --link-mode copy --portable-yaml \
  --split 0.70,0.15,0.15 --seed 42

# home PC WSL2에서 사전학습 가중치(best.pt)로부터 이어서 파인튜닝
source "$HOME/yolo-rocm/env.sh"
python tools/yolo/train_yolo.py \
  --data ./datasets/waste_4class_seg_portable/data.yaml \
  --task segment \
  --model ./runs/taco_4class_seg_homepc/weights/best.pt \
  --epochs 100 --batch 16 --imgsz 640 \
  --name waste_4class_seg_aihub_ft \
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
