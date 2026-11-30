# Real-IAD 재학습 프로젝트

Real-IAD 원본 이미지와 팀이 제공한 CSV를 사용해 이상 탐지 모델 3개와 객체 검출 모델 3개를 비교하기 위한 프로젝트입니다. CSV는 이미지 경로, 품목, 라벨, Train/Val/Test 분할을 지정합니다. 공통 로더가 이 정보를 읽고 모델별 어댑터가 각 모델에 맞는 입력 배치를 만듭니다.

아래 표에서 모델 ID와 실행 가능 범위를 확인한 다음 환경을 설치하고 데이터를 연결하세요. 학습 명령과 보고서 위치는 [6모델 재학습](#6-6모델-재학습)에 있습니다.

| 모델 | 명령에 쓰는 모델 ID | 작업 | CPU PyTorch | 현재 지원 범위 |
|---|---|---|---|---|
| HVQ-Trans | `hvq_trans` | 이상 탐지 | 1.11.0 | 학습 실행기 제공. 공식 소스를 내려받고 EfficientNet-B4 가중치를 사용합니다. |
| Dinomaly-Small | `dinomaly_small` | 이상 탐지 | 1.12.0 | 학습 실행기 제공. 공식 소스를 내려받고 DINOv2 Small/14 register 가중치를 사용합니다. |
| MCDD | `mcdd` | 이상 탐지 | 2.5.1 | 공통 CSV 입력 어댑터 제공. 공식 학습 코드·의존성 공개 대기 중입니다. |
| RT-DETRv2-S | `rtdetrv2_s` | 객체 검출 | 2.5.1 | 47클래스 입력 어댑터 제공. 공식 Trainer 연결이 남아 있습니다. |
| YOLO11s | `yolo11s` | 객체 검출 | 2.5.1 | 학습 실행기 제공. 47클래스 데이터로 모델을 초기화합니다. |
| ECF-YOLOv7-tiny | `ecf_yolov7_tiny` | 객체 검출 | 1.11.0 | 47클래스 입력 어댑터 제공. 후보 모델 확정과 공식 Trainer 연결이 남아 있습니다. |

## 1. 팀 코드 맞추기

Ubuntu 또는 WSL Ubuntu(x86-64)에서 Git과 uv를 준비합니다. 팀원이 같은 커밋을 체크아웃한 뒤, `README.md`와 `pyproject.toml`이 있는 저장소 루트에서 아래 명령을 실행합니다. 첫 줄에 출력된 커밋 ID가 서로 같은지 확인하세요. [uv 설치 안내](https://docs.astral.sh/uv/getting-started/installation/)

```bash
git rev-parse --short HEAD
uv --version
```

## 2. 실행 환경 설치 및 검증

GPU로 학습하려면 아래의 **공통 CUDA 학습 환경**을 준비하세요. 모델별 패키지와 입력만 확인하려면 **CPU 입력 검증 환경**을 사용하면 됩니다.

### 모델별 CPU 입력 검증 환경

모델별 CPU 입력 검증에는 uv가 준비한 Python 3.10을 사용합니다. 모델마다 필요한 PyTorch 버전이 달라 uv가 `.venvs/<모델 ID>`에 각각 독립된 환경을 만듭니다. 아래 반복문은 6개 환경을 순서대로 설치하고, 각 환경에서 패키지와 합성 CSV 입력을 검사합니다. 담당 모델만 설치할 때는 `for` 줄에 해당 ID만 남기세요. 예를 들어 HVQ-Trans, Dinomaly-Small, YOLO11s만 설치하려면 `for model in hvq_trans dinomaly_small yolo11s; do`로 바꿉니다.

```bash
uv python install 3.10 && (
  set -e
  for model in hvq_trans dinomaly_small mcdd rtdetrv2_s yolo11s ecf_yolov7_tiny; do
    UV_PROJECT_ENVIRONMENT=".venvs/$model" uv sync \
      --locked --python 3.10 --no-default-groups --group "$model"
    bash project/scripts/verify_ubuntu.sh "$model"
  done
)
```

검사가 실패하면 반복문이 해당 모델에서 멈춥니다. 검사 로그는 `workspace/artifacts/ubuntu/<모델 ID>/`에 저장됩니다. [환경 안내](project/environments/README.md)

### 팀이 공유하는 파일

`pyproject.toml`은 모델별 직접 의존성을 정의합니다. `uv.lock`은 uv가 결정한 패키지와 하위 의존성의 정확한 버전, 다운로드 위치, 해시를 기록합니다. `uv sync --locked`는 그 기록으로 환경을 재현하고, 잠금 파일 갱신이 필요하면 오류를 냅니다. 의존성을 수정한 사람은 `uv lock`을 실행하고 두 파일을 함께 커밋합니다. 각 PC는 이 파일로 자신의 `.venvs/`를 생성합니다. [프로젝트 설정](pyproject.toml) · [잠금 파일](uv.lock)

### 공통 CUDA 학습 환경

학습 실행에는 Ubuntu 24.04 또는 WSL Ubuntu의 Python 3.12와 `uv`를 사용합니다. 이 환경은 `requirements.txt`로 `.venv/`에 설치합니다. 위의 모델별 CPU 환경은 `uv.lock`으로 `.venvs/`에 설치하므로 두 환경을 함께 사용할 수 있습니다.

```bash
uv venv --python /usr/bin/python3 .venv
uv pip install --python .venv/bin/python --index https://download.pytorch.org/whl/cu124 --index-strategy unsafe-best-match -r requirements.txt -e .
uv pip check --python .venv/bin/python
.venv/bin/python -m pytest -q
.venv/bin/python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'
```

공통 환경은 PyTorch 2.5.1과 torchvision 0.20.1 CUDA 12.4 wheel을 사용합니다.
모델마다 하나의 Python 프로세스로 실행하고, 공식 모델 소스의 requirements를 이 환경에 다시 설치하기 전에 충돌 여부를 확인합니다.

PR #3에서는 공통 CUDA 환경으로 패키지 호환성 검사, 입력 테스트 19개, RTX 3070 CUDA 연산,
YOLO11s 448 forward, RT-DETRv2 R18 448 forward(47클래스), HVQ-Trans 모듈 import를 확인했습니다.

## 3. 실제 CSV와 원본 이미지 연결

팀에서 받은 CSV와 원본 이미지 경로를 준비합니다. CSV는 예를 들어 `workspace/input/metadata/`에 둘 수 있고, 원본 이미지는 각 PC의 기존 데이터 폴더를 그대로 참조할 수 있습니다.

```bash
cp -n project/configs/data.example.json project/configs/data.local.json
```

각 PC의 `data.local.json`에서 아래 값을 맞춥니다. 이 파일은 Git에서 제외됩니다. [설정 예시](project/configs/data.example.json) · [CSV 규격](project/docs/CSV_CONTRACT.md)

| 설정 | 입력할 값 |
|---|---|
| `csv_path` | 팀 CSV의 절대 경로 또는 설정 파일 폴더 기준 상대 경로 |
| `data_root` | CSV에 기록된 이미지·마스크 상대 경로가 시작되는 원본 폴더 |
| `columns` | 프로젝트가 기대하는 필드와 실제 CSV 헤더의 매핑. 예를 들어 현재 3만 장 CSV는 `image_path → source_relative_path`, `item → category`, `image_label → status`, `mask_path → mask_relpath`를 사용 |
| `label_values` | CSV 라벨과 숫자의 매핑. 현재 3만 장 CSV의 소문자 제품 라벨을 읽으려면 예시 설정에 `"ok": 0`, `"ng": 1`을 추가 |
| `hvq_item_ids` | HVQ-Trans의 품목 ID 매핑. 팀 클래스 사전의 `item_ids`를 쓰는 설정이면 생략 가능 |

## 4. 10품목 공통 데이터와 47클래스 검출 데이터 준비

여섯 모델은 팀의 10품목·30,000장 선정 CSV와 원래 Train/Val/Test 분할을 공유합니다. 모델 유형에 따라 연결할 설정이 달라집니다.

| 대상 | 데이터 연결 |
|---|---|
| HVQ-Trans | 3단계의 `data.local.json`으로 선정 CSV와 원본 이미지·마스크를 읽습니다. CSV 전체 품목의 ID 매핑에는 `hvq_item_ids` 또는 팀 클래스 사전의 `item_ids`를 사용합니다. |
| Dinomaly-Small, MCDD | 3단계의 `data.local.json`으로 선정 CSV와 원본 이미지·마스크를 읽습니다. HVQ-Trans와 함께 이상 탐지 Train은 정상 제품의 정상 시점만 사용합니다. |
| YOLO11s, RT-DETRv2-S, ECF-YOLOv7-tiny | 선정 CSV와 `outputs/`의 원본 좌표 주석을 `image_id`로 연결합니다. 연결한 CSV와 `class_map_47.json`을 `data.47.local.json`에서 참조합니다. |

평가용 정상 제품 박스에 독립 검증 대기 표시가 있으면 YOLO11s 보고서에 해당 이미지 수를 기록하고 진단용 결과로 표시합니다. [데이터 연결 명령과 검출 클래스 규격](project/docs/COHORT_47.md)

## 5. 공통 전처리와 데이터로더 검증

### 공통 전처리와 모델별 입력

6개 입력 어댑터는 같은 선정 CSV와 제품 단위 Train/Val/Test 분할을 사용합니다. 이상 탐지의 Train은 정상 제품의 정상 시점만 사용하고, 객체 검출의 Train은 47클래스 박스 주석을 사용합니다.

1. **원본 전체 프레임**을 RGB로 읽습니다. 기본 설정은 `crop_to_roi: false`입니다.
2. **448×448 letterbox**를 적용합니다. 종횡비를 유지해 이미지를 bilinear로 리사이즈하고, 남는 공간에 RGB 값 114로 패딩합니다.
3. **마스크와 박스 좌표**에도 같은 리사이즈 비율과 패딩 위치를 적용합니다. 마스크는 최근접 보간 후 이진화하고, 박스는 원본 좌표에서 변환합니다. 원본 크기·스케일·패딩 정보는 좌표 역변환에 사용할 수 있습니다.
4. **증강은 기본 설정에서 끕니다.** 현재 학습 실행기 3개는 공통 로더에서 만든 배치를 그대로 사용합니다. 나머지 모델의 공식 학습기를 연결할 때는 내부 resize·crop·증강이 중복 적용되는지 확인합니다.

| 모델 | 공통 전처리 이후 입력 |
|---|---|
| HVQ-Trans, Dinomaly-Small, MCDD | `[0, 1]` RGB 텐서에 ImageNet 평균·표준편차 정규화를 적용합니다. MCDD의 448 입력은 공통 어댑터 검증에 사용합니다. |
| RT-DETRv2-S | `[0, 1]` RGB 텐서와 정규화한 중심점·너비·높이(`cx, cy, w, h`) 박스를 전달합니다. |
| YOLO11s, ECF-YOLOv7-tiny | 어댑터는 `uint8` RGB와 정규화한 `cx, cy, w, h` 박스를 전달합니다. YOLO11s 실행기는 모델에 넣기 직전에 이미지 값에 `/255`를 한 번 적용합니다. |

[공통 전처리 코드](src/relearn/data/transforms.py) · [모델별 어댑터](src/relearn/adapters/)

### 데이터로더 어댑터

`Manifest`가 CSV의 이미지 경로·라벨·분할을 읽고, 공통 데이터셋 `CSVImages`가 각 샘플을 전처리합니다. 모델별 어댑터는 그 샘플을 모델이 받는 딕셔너리나 튜플로 변환합니다. `build_loader()`는 모델 ID에 맞는 어댑터와 배치 조합 함수(`collate`)를 선택하고, Train에서만 샘플을 섞습니다.

| 모델 | 데이터로더가 반환하는 배치 |
|---|---|
| HVQ-Trans | `image`, `mask`, 이미지 이상 라벨 `label`, 품목명 `clsname`, 품목 ID `clslabel`, 파일명과 원본 크기를 담은 딕셔너리 |
| Dinomaly-Small | Train은 `(image, label)`, Val/Test는 `(image, mask, label, path)` |
| MCDD | `image`, `mask`, `mask_valid`, `label`, `path`를 담은 공통 입력 검증용 딕셔너리 |
| RT-DETRv2-S | `(images, targets)`. 이미지 텐서를 쌓고, 이미지마다 박스 수가 다를 수 있으므로 `targets`는 박스·클래스 ID·크기 정보를 담은 딕셔너리의 리스트로 유지 |
| YOLO11s | `img`, `cls`, `bboxes`, `batch_idx`, 경로·크기·좌표 변환 정보를 담은 딕셔너리. 박스는 배치 전체에서 이어 붙이고 `batch_idx`로 각 박스가 속한 이미지를 표시 |
| ECF-YOLOv7-tiny | `(images, labels, paths, shapes)`. `labels`의 각 행은 `[batch_idx, class_id, cx, cy, w, h]` |

모델을 생성하기 전에 실제 CSV로 첫 학습 배치를 확인할 수 있습니다. 아래 예시는 Dinomaly-Small에 배치 2를 사용합니다.

```python
from relearn.adapters import build_loader
from relearn.data import Manifest, load_config

manifest = Manifest.read(load_config("project/configs/data.local.json"))
loader = build_loader("dinomaly_small", manifest, "train", batch_size=2, workers=0)
images, labels = next(iter(loader))
print(images.shape, labels.shape)
```

검출 모델을 확인할 때는 모델 ID와 설정 경로를 해당 모델에 맞추고 `data.47.local.json`을 사용합니다. [로더 코드](src/relearn/adapters/registry.py) · [공통 데이터셋](src/relearn/data/dataset.py)

### 실제 CSV와 첫 배치 확인

실제 CSV를 연결한 뒤에는 먼저 경로와 분할을 검사하고, 이어서 한 배치를 읽어봅니다. 아래는 모델별 CPU 환경을 사용한 Dinomaly-Small 예시입니다. 공통 CUDA 환경을 설치했다면 `.venv/bin/python`으로 실행해도 됩니다.

```bash
.venvs/dinomaly_small/bin/python -m relearn.cli validate-csv \
  --config project/configs/data.local.json --check-files

.venvs/dinomaly_small/bin/python -m relearn.cli smoke \
  --config project/configs/data.local.json --model dinomaly_small --split train
```

`validate-csv` 결과에서 `"valid": true`와 분할별 장수를 확인하세요. `smoke`는 입력 배치의 형태와 자료형을 출력합니다. Val/Test 입력은 `--split val`, `--split test`로 각각 확인할 수 있습니다. 검출 모델은 클래스 사전과 함께 정상 제품의 검증된 ROI 또는 명시적 객체 라벨이 필요합니다. [모델별 실행 가이드](project/docs/USAGE.md)

## 6. 6모델 재학습

2단계의 공통 CUDA 환경을 설치하고 3~5단계에서 데이터를 준비한 뒤 실행합니다. 학습 실행기를 제공하는 세 모델의 기본값은 50에포크·배치 2이며, 매 에포크 후 Validation을 수행합니다. Test는 체크포인트를 지정한 별도 명령으로 시작합니다.

### 학습과 Validation

저장소 루트에서 모델 하나씩 실행합니다. 첫 두 줄은 HVQ-Trans 및 Dinomaly-Small 공식 소스를 준비하는 명령입니다.

```bash
python3 project/scripts/fetch_upstreams.py --model hvq_trans
python3 project/scripts/fetch_upstreams.py --model dinomaly_small

.venv/bin/python project/scripts/train.py --model hvq_trans \
  --config project/configs/data.local.json
.venv/bin/python project/scripts/train.py --model dinomaly_small \
  --config project/configs/data.local.json
.venv/bin/python project/scripts/train.py --model yolo11s \
  --config project/configs/data.47.local.json
```

### 별도 Test 실행

아래는 HVQ-Trans 예시입니다. `checkpoint`를 실제 저장 경로로 바꾸세요. Dinomaly-Small은 `--model dinomaly_small`과 `data.local.json`, YOLO11s는 `--model yolo11s`와 `data.47.local.json`을 사용합니다.

```bash
checkpoint='workspace/runtime/training/<실행 폴더>/<best에 기록된 파일명>'
.venv/bin/python project/scripts/train.py --model hvq_trans \
  --config project/configs/data.local.json --test-only "$checkpoint"
```

### 체크포인트와 성능 보고서

결과는 `workspace/runtime/training/<모델>-<실행시각>/`에서 확인합니다.

| 파일 | 저장 시점과 내용 |
|---|---|
| `checkpoints.json` | 최신 복구용(`latest`)과 최고 검증 성능용(`best`) 체크포인트 파일명 및 검증 기록 |
| `epoch-NNNN.pt` | 위 두 역할에 해당하는 모델·학습 상태 (같은 에포크면 한 파일) |
| `report.md` | 매 에포크의 학습 손실·속도·VRAM과 Validation 지표 이력 및 차트. 마지막 Val에서 픽셀 성능이나 박스 크기별 AP 같은 상세 차트도 추가 |
| `test_report.md` | 별도 Test 명령이 끝난 뒤 생성되는 Test 지표와 차트 |

기존 체크포인트에서 상세 Validation 보고서만 다시 만들려면 같은 모델과 데이터 설정으로 `--val-only "<체크포인트 경로>"`를 사용하세요. 새 보고서는 실행 폴더 안의 `evaluation/epoch-<번호>/`에 저장됩니다. [지표와 차트 안내](project/docs/USAGE.md#hvq-transdinomaly-smallyolo11s-학습)

## 추가 문서

- [전체 구조](project/docs/STRUCTURE.md)
- [Ubuntu 실행·기능별 검증](project/docs/USAGE.md)
- [팀 메타데이터 CSV 연결 규격](project/docs/CSV_CONTRACT.md)
- [구현·검증 상태](project/docs/IMPLEMENTATION_STATUS.md)
- [공식 모델 소스 확인 사항](project/docs/UPSTREAM_STATUS.md)
- [10품목·47클래스 공통 입력 준비](project/docs/COHORT_47.md)
