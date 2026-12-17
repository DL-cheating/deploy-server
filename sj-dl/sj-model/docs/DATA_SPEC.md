# 데이터 명세서

장수까지 포함한 상세 보고서는 [data_specification.html](../reports/data/data_specification.html), 라벨 기준은 [labeling_guide.md](../sj-data/meta/labeling_guide.md), 기계가 읽는 요약은 [dataset_info.json](../sj-data/meta/dataset_info.json).

## 학습 이미지 (`sj-data/images/`, 3,853장)

| | normal | note | passing | looking_around | phone_use | 합계 |
|---|---|---|---|---|---|---|
| train | 696 | 358 | 467 | 445 | 796 | 2,762 |
| val | 139 | 73 | 94 | 60 | 167 | 533 |
| test | 143 | 74 | 91 | 66 | 184 | 558 |

분할은 폴더가 아니라 CSV 가 정한다: `splits/stage1/splits.csv` (3,260장), `splits/stage2/new_splits.csv` (593장).

## splits/ 의 단계

| 폴더 | 개발 단계 | 내용 |
|---|---|---|
| stage1 | 기본 5종 학습 (실험 s1~s5) | 수집 이미지, 그룹 단위 분할 |
| stage2 | 교실 데이터 추가 (v2) | 교실 영상 프레임, 사람 짝 단위 분할 |
| stage3 | 데이터 확장 (v3 · v4) | 5인 교실(indep), T1(t1~t1v6), 외부(ext · ext2), 연속 프레임(seq) 인덱스 |

실험 이름의 Stage 1~5 (행동을 하나씩 늘린 단계)와는 다른 구분이다.

## 평가 데이터의 독립성

| 데이터 | 상태 |
|---|---|
| 5인 교실 e01~e05 | final_v3 까지는 독립 평가. **final_v4 는 학습에 사용**했으므로 독립이 아님 |
| 2라운드 | 학습 · 선정에 쓰지 않음 |
| 3 · 4라운드 | 학습에는 쓰지 않았으나 **모델 선정에 사용** |
| stage2 test | v3 부터 검증용으로 전환 |

## 공개 범위
영상, 프레임, 크롭, 참가자 이름이 있는 파일은 `.gitignore` 로 제외한다. 얼굴이 식별되므로 따로 전달할 때도 참가자 동의 범위를 확인해야 한다.
