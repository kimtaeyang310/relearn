# 10품목 30,000장 공통 입력

선정 CSV의 image_id, 시점 라벨과 분할을 기준으로 사용합니다. 기존 MV CSV에서는 이미지 식별자, 원본 픽셀 좌표와 주석 출처를 가져옵니다. eligibility.csv의 적격성은 기존 분할과 평가 정책을 기준으로 계산돼 있어 이번 분할에 그대로 적용할 수 없습니다.

```bash
python project/scripts/prepare_cohort.py \
  --cohort workspace/input/metadata/realiad_10items_30000_seed42.csv \
  --release outputs \
  --class-map project/configs/class_map_47.json \
  --output workspace/realiad_10items_30000_joined.csv
cp -n project/configs/data.47.example.json project/configs/data.47.local.json
```

로컬 설정의 data_root를 Real-IAD 원본 루트로 바꿉니다. 스크립트에 `--image-root`를 넘기면 검토 대상 ROI 이미지도 workspace 아래에 생성합니다. 모델 입력은 `Manifest.read(load_config(...))`와 `relearn.adapters.registry.build_loader(model, manifest, split, ...)`를 통해 연결합니다.

- 품목 ID는 품목명 순서 0–9입니다. 검출 ID는 품목명·결함 코드 순서의 불량 0–36과 같은 품목명 순서의 정상 37–46입니다. 모델 헤드의 출력 수와 이름을 이 JSON에서 가져오고 RT-DETRv2 COCO 재매핑을 비활성화합니다.
- 여섯 모델은 원본 전체 프레임을 RGB로 읽고 종횡비를 보존해 공통 448 입력을 만듭니다. 원본 마스크와 박스는 같은 비율과 패딩을 적용합니다. 원본 좌표 역변환은 공통 샘플의 geometry를 사용합니다. 공식 모델의 별도 resize, crop, 증강 설정을 확인합니다.
- 기존 crop 좌표와 검토 표시는 참조용 컬럼에만 남깁니다. 제품 정답 박스는 annotations에 원본 XYXY 좌표로 유지합니다. 평가용 정상 박스는 별도로 검증해야 합니다. `diagnostic_unverified_detection_targets`는 미검증 정상 박스에 대한 개발용 입력 확인에만 사용합니다.
- 기본 증강은 끕니다. 검출 Train의 클래스별 이미지·박스 수와 검증 성능을 기록하고 희소 클래스 대응을 팀에서 합의합니다.
- GitHub 공유에는 입력 코드, 설정 예시, 클래스 맵, 연결 스크립트 및 테스트를 포함합니다. 원본 이미지, 로컬 CSV·갤러리와 Windows Zone.Identifier는 로컬에 둡니다.
