# YOLO 학습 파이프라인 (`tools/yolo`)

Roboflow Universe `plastic-bottle-and-can-v8uxc-eehkg` 데이터셋 다운로드, 품질·누수 검사, 정규화, YOLO11 학습·평가용 도구 모음입니다.

## 대상 환경 (`legionpc`)

- 작업 경로: `/home/umm/orca-workspace/projects/final-project`
- 전용 가상환경: `/home/umm/.venvs/final-project-yolo` (PyTorch `cu128`, RTX 5070 Ti `sm_120` 대응)

환경 최초 설치:

```bash
bash tools/yolo/setup_legionpc_env.sh
```

## 1. 인증 설정 또는 ZIP 준비

API 키 방식 (환경변수 우선, 없으면 키 파일 읽기):

```bash
export ROBOFLOW_API_KEY="<YOUR_PRIVATE_API_KEY>"
```

또는 키 파일로 저장:

```bash
mkdir -p "$HOME/.config/roboflow"
printf '%s' "<YOUR_PRIVATE_API_KEY>" > "$HOME/.config/roboflow/api_key"
chmod 600 "$HOME/.config/roboflow/api_key"
```

API 키 없이 Roboflow 웹에서 내보낸 ZIP(`YOLOv11` 형식)을 `--zip`으로 직접 전달할 수도 있습니다.

## 2. 실행 절차

가상환경 Python을 사용합니다.

```bash
PY="$HOME/.venvs/final-project-yolo/bin/python"
cd /home/umm/orca-workspace/projects/final-project

# 1) 다운로드 (원본 plastic-detection-m4jyi는 발행 버전이 없어 동일 6,059장 공개 v1 포크 사용)
"$PY" tools/yolo/download_roboflow.py \
  --url https://universe.roboflow.com/chompoo-poo/plastic-bottle-and-can-v8uxc-4evl3/dataset/1 \
  --format yolov8 \
  --output ./datasets/plastic-bottle-and-can

# 2) 품질·형식·누수 검사 및 정규화 데이터셋 생성
#    --polygon-to-bbox: 혼합된 소수 polygon 라벨을 외접 bbox로 통일
#    --resplit-stratified: (원본 스템, SHA256) 그룹 단위 누수 차단 및 클래스 계층 재분할
"$PY" tools/yolo/inspect_dataset.py ./datasets/plastic-bottle-and-can \
  --prepare-out ./datasets/plastic-bottle-and-can-prepared \
  --polygon-to-bbox \
  --resplit-stratified 0.70,0.15,0.15 \
  --seed 42

# 3-a) 1 epoch GPU 스모크 테스트
"$PY" tools/yolo/train_yolo.py \
  --data ./datasets/plastic-bottle-and-can-prepared/data.yaml \
  --smoke-test \
  --name plastic_can_smoke

# 3-b) 본 학습 (detection이면 yolo11s.pt, segmentation이면 yolo11s-seg.pt 자동 선택)
"$PY" tools/yolo/train_yolo.py \
  --data ./datasets/plastic-bottle-and-can-prepared/data.yaml \
  --epochs 100 \
  --batch 32 \
  --name plastic_can_baseline \
  --export-onnx
```

## 3. 산출물 및 검사 항목

- `download_meta.json`: 프로젝트·버전·형식·다운로드 시각(UTC) 기록(키 미포함).
- `dataset_report.json`: `task_type`(`detect`/`segment`/`mixed`), 이미지–라벨 1:1 매칭, 손상 이미지, 좌표 범위 이탈, 클래스 분포, Roboflow `.rf.` 증강 배수 및 split 간 원본 스템·SHA256 중복 건수.
- `prepare_manifest.json`: 심볼릭 링크 기반 정규화 결과, 제외된 손상·누수 파일 목록.
- `train_summary.json`: 실행 하이퍼파라미터, GPU/CUDA/패키지 버전, `val`/`test` `mAP50`·`mAP50_95`·클래스별 지표, 가중치 및 ONNX 경로.

## 4. `PLAN.md` 4클래스 및 `YOLO11s-seg` 전환

- Roboflow 공개 `plastic-bottle-and-can` 데이터셋은 일반적으로 `plastic`/`can` 2클래스 베이스라인입니다.
- 최종 모델은 `PLAN.md` 4.3절 기준 **`YOLO11s-seg` 4클래스(`0: plastic`, `1: can`, `2: general`, `3: other`)**입니다(`AprilTag` ID `0=plastic`, `1=can`, `2=general`과 일치).
- 현장 D455F 탑뷰 시편(`plastic`, `can`, `general`) 및 일부 OOD(`other`) 세그멘테이션 데이터를 합친 뒤, `inspect_dataset.py --schema 4class --dedup-splits`로 재정규화하고 `train_yolo.py --model yolo11s-seg.pt`로 최종 학습합니다.
- 학습·평가 시에는 프레임 랜덤 분할 대신 물체 인스턴스·장면 단위 `70 / 15 / 15` 분할을 유지하고, 보류 검증용 미지 시편 일부는 `test` 전용으로 분리합니다.
