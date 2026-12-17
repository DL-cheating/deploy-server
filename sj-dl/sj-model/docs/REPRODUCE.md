# 재현 가이드

명령은 모두 `sj-model/` 에서 실행한다. 데이터와 최종 모델 외의 가중치는 Git 에 없으므로 따로 받아 같은 위치에 둔다.

```bash
python3 -m venv ../.venv && ../.venv/bin/pip install -r requirements.txt
```

| 목적 | 명령 |
|---|---|
| 저장된 예측값과 비교 | `../.venv/bin/python scripts/reproduce/verify_inference.py` |
| 사진 추론 (final_v4) | `../.venv/bin/python predict.py 사진.jpg` |
| 통합표 · 그래프 다시 만들기 | `../.venv/bin/python src/evaluation/build_summary.py` |
| 최종 모델 전체 재학습 | `bash scripts/reproduce/train_final.sh` |
| 병합용 백엔드 점검 | `../.venv/bin/python src/inference/test_exam_api.py` |

## 확인한 것 (2026-12-16, 폴더 정리 직후)
- 이동한 51,066개 파일의 SHA-256 이 이동 전과 같음
- final_v3 · final_v4 구성 모델 4개: 3 · 4라운드 1,353장의 logit 이 저장된 값과 **완전히 같음**
- 데이터 명세 보고서: 로그의 학습 장수와 대조를 통과하고, 다시 만든 파일이 기존과 같음
- train_v3 는 축소 실행(`--smoke`)으로 동작 확인. **전체 재학습은 하지 않음**

## 한계
- 재학습 수치는 똑같지 않을 수 있다. Mac GPU 연산의 비결정성과 학습 뒤 수정된 코드 때문이다.
- `train_final.sh` 는 인자를 기록에서 옮긴 것으로, 문법만 확인했다.
- `experiments/*/runs/*.sh` 는 당시 기록이라 이전 폴더 구조 기준이다. 그대로 실행되지 않는다.
- `src/preprocessing/frame_labeling/` 은 프로젝트 밖(~/Desktop/sj-data)에서 복사했다. 원본 추출 결과 중 실험에 쓴 크롭 728장과 라벨만 가져왔다.

## 경로
기록 속 경로(`models/v3/...`, `sj-data/new_images/...`)는 정리 이전 이름이다. 코드는 `src/project_paths.py` 의 `R()` 로 현재 위치를 찾는다. 파일별 대응은 [PATH_MAP.csv](PATH_MAP.csv) 에 있다. 이 표의 해시는 이동 시점 기준이라, 이후 경로를 고친 `src/` 코드와 `webcam_test.py` 는 다르다.

## 삭제한 파일 (2026-12-16)
경로표에서 새 위치가 `archive/unused/` 인 파일은 사용자 승인 후 삭제했다. 다른 위치에 해시가 같은 파일이 있는 중복본, macOS 시스템 파일, 라벨 오류로 무효가 된 E09 ViT-S 의 미완성 가중치가 대상이다. `webcam/test.py` 는 `archive/legacy_code/webcam_test_old.py` 로 옮겼다.
