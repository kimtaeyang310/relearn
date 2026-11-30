# Real-IAD 재학습 프로젝트

Real-IAD 원본 이미지와 팀이 제공한 CSV를 사용해 이상 탐지 모델 3개와 객체 검출 모델 3개를 비교하기 위한 프로젝트입니다. CSV는 이미지 경로, 품목, 라벨, Train/Val/Test 분할을 지정합니다. 공통 로더가 이 정보를 읽고 모델별 어댑터가 각 모델에 맞는 입력 배치를 만듭니다.

현재 제공 범위는 **환경 설치, CSV 검증, 입력 배치 확인**입니다. 모델 학습기 연결, 체크포인트 평가, 8GB GPU 학습 검증은 후속 작업입니다. [구현·검증 상태](project/docs/IMPLEMENTATION_STATUS.md)

| 모델 | 명령에 쓰는 모델 ID | 작업 | CPU PyTorch |
|---|---|---|---|
| HVQ-Trans | `hvq_trans` | 이상 탐지 | 1.11.0 |
| Dinomaly-Small | `dinomaly_small` | 이상 탐지 | 1.12.0 |
| MCDD | `mcdd` | 이상 탐지 | 2.5.1 |
| RT-DETRv2-S | `rtdetrv2_s` | 객체 검출 | 2.5.1 |
| YOLO11s | `yolo11s` | 객체 검출 | 2.5.1 |
| ECF-YOLOv7-tiny | `ecf_yolov7_tiny` | 객체 검출 | 1.11.0 |

## 1. 코드와 Python 맞추기

Ubuntu 또는 WSL Ubuntu(x86-64)에서 Git과 uv를 준비합니다. 팀원이 같은 커밋을 체크아웃한 뒤, `README.md`와 `pyproject.toml`이 있는 저장소 루트에서 아래 명령을 실행합니다. 첫 줄에 출력된 커밋 ID가 서로 같은지 확인하세요. Python 3.10은 uv가 준비하므로 별도의 Conda 환경이 필요 없습니다. [uv 설치 안내](https://docs.astral.sh/uv/getting-started/installation/)

```bash
git rev-parse --short HEAD
uv --version
uv python install 3.10
```

## 2. 모델 환경 설치 및 검증

모델별로 필요한 PyTorch 버전이 다르므로 uv가 `.venvs/<모델 ID>`에 각각 독립된 환경을 만듭니다. 아래 반복문은 6개 환경을 순서대로 설치하고, 각 환경에서 패키지와 합성 CSV 입력을 검사합니다. 담당 모델만 설치할 때는 `for` 줄에 해당 ID만 남기세요. 예를 들어 HVQ-Trans, Dinomaly-Small, YOLO11s만 설치하려면 `for model in hvq_trans dinomaly_small yolo11s; do`로 바꿉니다.

```bash
(
  set -e
  for model in hvq_trans dinomaly_small mcdd rtdetrv2_s yolo11s ecf_yolov7_tiny; do
    UV_PROJECT_ENVIRONMENT=".venvs/$model" uv sync \
      --locked --python 3.10 --no-default-groups --group "$model"
    bash project/scripts/verify_ubuntu.sh "$model"
  done
)
```

검사가 실패하면 반복문이 해당 모델에서 멈춥니다. 검사 로그는 `workspace/artifacts/ubuntu/<모델 ID>/`에 저장됩니다. 위 절차는 CPU 입력 검증용이고, GPU 학습용 Torch/CUDA 조합은 모델별로 확인해야 합니다. MCDD는 공식 학습 코드와 의존성이 공개되기 전까지 공통 입력 어댑터를 검증할 수 있습니다. [환경 안내](project/environments/README.md)

### 팀이 공유하는 파일

`pyproject.toml`은 모델별 직접 의존성을 정의합니다. `uv.lock`은 uv가 결정한 패키지와 하위 의존성의 정확한 버전, 다운로드 위치, 해시를 기록합니다. `uv sync --locked`는 그 기록으로 환경을 재현하고, 잠금 파일 갱신이 필요하면 오류를 냅니다. 의존성을 수정한 사람은 `uv lock`을 실행하고 두 파일을 함께 커밋합니다. 각 PC는 이 파일로 자신의 `.venvs/`를 생성합니다. [프로젝트 설정](pyproject.toml) · [잠금 파일](uv.lock)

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
| `class_map` | 검출 모델에서 사용할 팀 검증 클래스 사전 경로. HVQ-Trans만 확인할 때는 `hvq_item_ids`에 CSV 전체 품목을 0부터 연속된 ID로 매핑할 수 있음 |

실제 CSV를 연결한 뒤에는 먼저 경로와 분할을 검사하고, 이어서 한 배치를 읽어봅니다. 아래는 Dinomaly-Small 환경을 설치한 경우의 예시입니다.

```bash
.venvs/dinomaly_small/bin/python -m relearn.cli validate-csv \
  --config project/configs/data.local.json --check-files

.venvs/dinomaly_small/bin/python -m relearn.cli smoke \
  --config project/configs/data.local.json --model dinomaly_small --split train
```

`validate-csv` 결과에서 `"valid": true`와 분할별 장수를 확인하세요. `smoke`는 입력 배치의 형태와 자료형을 출력합니다. Val/Test 입력은 `--split val`, `--split test`로 각각 확인할 수 있습니다. 검출 모델은 클래스 사전과 함께 정상 제품의 검증된 ROI 또는 명시적 객체 라벨이 필요합니다. [모델별 실행 가이드](project/docs/USAGE.md)

## 추가 문서

- [전체 구조](project/docs/STRUCTURE.md)
- [Ubuntu 실행·기능별 검증](project/docs/USAGE.md)
- [팀 메타데이터 CSV 연결 규격](project/docs/CSV_CONTRACT.md)
- [구현·검증 상태](project/docs/IMPLEMENTATION_STATUS.md)
- [공식 모델 소스 확인 사항](project/docs/UPSTREAM_STATUS.md)
