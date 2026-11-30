# 47클래스 공식 비교용 정상 제품 박스 검수

## 판정 기준

- 선정 CSV의 제품·시점 라벨과 Train·Validation·Test 분할을 고정한다. 정상 제품 박스는 시점 상태가 `OK`인 이미지에 품목별 ID 37–46을 사용한다. 여기에는 불량 제품의 정상 시점도 포함된다. `NG` 시점은 기존 결함 박스와 ID 0–36을 유지한다.
- 원본 전체 프레임에서 보이는 제품과 제품에 붙은 돌출 부품을 감싸는 가장 작은 축 정렬 박스 한 개를 승인한다. 그림자, 배경, 지그는 제품 경계를 결정하는 데 쓰지 않는다. 화면 밖이나 가려진 부분을 추정하지 않는다. 좌표는 원본 1024×1024의 `[x0,y0,x1,y1]`이며 오른쪽과 아래쪽은 배타적 경계다.
- 후보가 기준에 맞으면 그대로 승인할 수 있다. 경계가 다르면 원본을 보고 박스를 수정한다. 제품을 특정하기 어렵거나 경계가 불명확하면 사유를 남겨 보류한다. 모든 Validation·Test 정상 시점에 독립적으로 검수한 최종 박스가 필요하다. 승인에는 실제 원본 표시, 검수자 ID, 직접 확인, 유효 좌표와 원본 SHA-256이 기록된다. 학습 ROI, 자동 제안, 종전 `HUMAN_VERIFIED_GT` 출처 표기만으로 독립 평가 승인을 부여하지 않는다.
- Validation·Test에서 모든 모델에 같은 승인 CSV와 클래스 맵을 사용한다. 원본 좌표 COCO bbox mAP@0.50:0.95를 주 비교 지표로 사용하며, 이미지당 점수 상위 100개를 사용한다. 운영 임계값이 필요하면 Validation의 IoU 0.50 micro-F1을 0.01 간격으로 최대화하고 동률이면 높은 임계값을 선택해 Test에 고정한다. 현재 RT-DETRv2-S 실행기는 epoch별 Validation mAP과 체크포인트 선택을 구현했다. 최종 Test 지표 실행은 별도 연결이 필요하다.

## 검수와 반영

프로젝트 루트에서 다음 명령을 실행하고 Windows 브라우저에서 `http://127.0.0.1:8768`을 연다. 시작할 때 이미 승인한 항목을 대기열 뒤로 보내고, 남은 항목은 Validation부터 표시한다.

```bash
cd /path/to/relearn
.venv/bin/python project/scripts/review_detection_boxes.py serve
```

화면에서 원본과 후보 박스를 확인하고 필요하면 드래그로 수정한다. 검수자 ID와 직접 확인을 입력한 뒤 승인한다. 승인 이력은 같은 폴더의 `human_approved_gt.jsonl`에 추가된다. 검수 상태는 다음 명령으로 확인한다.

```bash
.venv/bin/python project/scripts/review_detection_boxes.py status
```

검수 결과를 확정했으면 서버를 종료하고 다음 명령을 실행한다. 모든 승인과 원본 해시가 유효할 때만 승인 CSV와 학습 설정을 생성한다. 기존 선정 CSV, joined CSV, Train 박스와 결함 박스는 유지한다. `prepare`는 검수 후보 CSV를 재생성할 때 사용한다.

```bash
.venv/bin/python project/scripts/review_detection_boxes.py apply &&
.venv/bin/python -m relearn.cli validate-csv \
  --config project/configs/data.47.eval.local.json --check-files
```

위 명령이 성공한 뒤 사용할 학습 명령이다.

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  .venv/bin/python project/scripts/train_rtdetrv2_s.py --train \
  --upstream workspace/third_party/rtdetrv2_s \
  --data-config project/configs/data.47.eval.local.json \
  --batch-size 2 --epochs 100
```

## 자동 후보와 우선순위

`review_detection_boxes.py propose`는 원본 이미지의 헤더와 기존 좌표를 검사한 뒤 화면 전체에 가까운 후보를 대상으로 자동 제안을 만든다. MV의 테두리 배경 추정 RGB·HSV·회색조 후보 중 두 개 이상이 Otsu 윤곽 후보와 IoU 0.8 이상이고 품질 조건을 통과할 때 윤곽 박스를 화면 기본 후보로 제시한다. 일치가 부족하면 기존 후보를 유지한다. 기존 릴리스 박스는 후보 CSV의 `release_bbox`에 남는다.

대기열은 전체 프레임 후보, 프레임 가장자리 또는 품목·시점별 크기·중심 이상치, 그 외 순으로 정렬한다. 같은 우선순위에서는 자동 제안이 없는 항목을 먼저 표시한다. `workspace/normal_box_review/triage_summary.csv`에서 split·품목·시점별 집계를 확인할 수 있다. 후보와 우선순위는 검수 보조 자료이며 공식 승인 이력은 원본과 좌표를 직접 확인한 결과로 작성한다.

## 47클래스 진단 학습

독립 승인 전에도 팀이 진단 실험을 선택한 경우 기존 joined CSV의 MV 정상 박스를 사용해 Train 21,000장과 Validation 4,500장을 그대로 실행할 수 있다. 정상 클래스의 Validation 점수에는 근사 박스가 포함되므로 원본 제품 경계에 대한 공식 정확도로 해석하지 않는다. 진단 결과는 기본적으로 `workspace/rtdetrv2_diagnostic_runs`에 저장한다. 각 Validation 결과에 평가 모드와 미승인 박스 수를 기록하며, 실행 상태는 MV 공식 비교에서 제외되는 `PARTIAL`로 남긴다. Test는 이 명령에서 실행하지 않는다.

```bash
cd /path/to/relearn
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  .venv/bin/python project/scripts/train_rtdetrv2_s.py --train --diagnostic \
  --upstream workspace/third_party/rtdetrv2_s \
  --data-config project/configs/data.47.local.json \
  --batch-size 2 --epochs 100
```

같은 명령에서 `--train`을 `--smoke`로 바꾸면 Train 배치 1개와 미승인 정상·불량 Validation 표본 각 1장의 입력 및 평가 연결만 검증한다.
