# Real-IAD 재학습 프로젝트

Ubuntu / Python 3.10 기준의 모델 6종 **가상환경·CSV 로더·입력 어댑터 뼈대**입니다.
메타데이터 CSV는 다른 팀원이 제공하며, 제공된 행·라벨·분할을 읽어 사용합니다...

```text
relearn/
├── README.md                 # 프로젝트 입구
├── pyproject.toml            # Python 패키지 설정
├── src/relearn/              # 공통 CSV 로더·6모델 어댑터
├── tests/                    # 입력 계약·전처리·배치 검사
├── project/                  # 설정·설치 레시피·실행 스크립트·자료
│   ├── configs/
│   ├── environments/
│   ├── scripts/
│   └── docs/
├── workspace/                # 로컬 CSV 참조·로그·외부 소스 (내용은 Git 제외)
└── .venvs/                   # 모델별 독립 환경 (숨김·Git 제외)
```

모델: **HVQ-Trans / Dinomaly-Small / U-CAT / RT-DETRv2-S / YOLO11s / ECF-YOLOv7-tiny**.
U-CAT은 공식 코드 확인 전 임시 입력 계약입니다. 모델 학습·8GB GPU 검증은 후속 단계입니다.

Ubuntu 프로젝트 루트에서:

```bash
bash project/scripts/setup_ubuntu.sh
bash project/scripts/verify_ubuntu.sh
```

현재 작업 경로는 `/home/user1/relearn`입니다. Ubuntu 24.04의 독립 환경 6개에서 패키지 검사와 입력 검사 19개씩 통과했습니다. GPU 학습 검증은 별도입니다.

- [전체 구조](project/docs/STRUCTURE.md)
- [Ubuntu 실행·기능별 검증](project/docs/USAGE.md)
- [팀 메타데이터 CSV 연결 규격](project/docs/CSV_CONTRACT.md)
- [구현·검증 상태](project/docs/IMPLEMENTATION_STATUS.md)
- [공식 모델 소스 확인 사항](project/docs/UPSTREAM_STATUS.md)

- [10품목·47클래스 공통 입력 준비](project/docs/COHORT_47.md)

## 단일 CUDA 환경

Ubuntu 24.04 / WSL의 Python 3.12와 `uv`를 사용합니다.

```bash
uv venv --python /usr/bin/python3 .venv
uv pip install --python .venv/bin/python --index https://download.pytorch.org/whl/cu124 --index-strategy unsafe-best-match -r requirements.txt -e .
uv pip check --python .venv/bin/python
.venv/bin/python -m pytest -q
```

공통 환경은 PyTorch 2.5.1과 torchvision 0.20.1 CUDA 12.4 wheel을 사용합니다.
모델마다 하나의 Python 프로세스로 실행하고, 공식 모델 소스의 requirements를 이 환경에 다시 설치하기 전에 충돌 여부를 확인합니다.
기존 모델별 레시피는 공식 구버전 의존성 재현이 필요할 때 사용할 수 있습니다.
U-CAT 공식 의존성 및 각 공식 모델의 GPU 학습 스텝은 별도 검증 항목입니다.

선정 30,000장에는 원본 전체 프레임을 사용합니다. 공통 로더는 종횡비를 유지해 448×448로 리사이즈·패딩하고, 검출 박스는 원본 좌표에서 같은 변환을 적용합니다.

이 저장소의 단일 환경에서 패키지 호환성 검사, 입력 테스트 19개, RTX 3070 CUDA 연산,
YOLO11s 448 forward, RT-DETRv2 R18 448 forward(47클래스), HVQ-Trans 모듈 import를 확인했습니다.
